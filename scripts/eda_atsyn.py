"""Exploratory Data Analysis (EDA) for ATSyn-static (`.npy` cache or PNG splits).

Generates quantitative summary (`eda_summary.json`, `eda_curves.csv`) and
publication-ready figures (`fig1..fig5_*.png`) covering:
  1. Train vs Val basic statistics & split sanity (resolutions, brightness, raw PSNR)
  2. Temporal saturation curve (I_mean and I_FRF PSNR/SSIM vs N in {1,4,8,16,24,32,40,50})
  3. Intra-burst Lucky spread (worst vs median vs best raw frame PSNR per sequence)
  4. Correlation between temporal std map (U_var) and GT Sobel edge magnitude
  5. Azimuthally averaged 2D-FFT radial power spectrum (GT vs raw vs I_mean vs I_FRF)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

RESUNET_ROOT = Path(__file__).resolve().parents[1]
if str(RESUNET_ROOT) not in sys.path:
    sys.path.insert(0, str(RESUNET_ROOT))

from src.data.static_burst_dataset import SampleRecord, StaticBurstDataset, _list_images  # noqa: E402
from src.metrics import compute_psnr, compute_ssim  # noqa: E402
from src.preprocessing import FRFAnchorBuilder, LuckyAnchorBuilder, compute_temporal_std  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EDA on ATSyn-static train/val splits.")
    parser.add_argument("--val-root", type=Path, required=True, help="Path to val/test split (.npy or PNG).")
    parser.add_argument("--train-root", type=Path, default=None, help="Optional path to train split.")
    parser.add_argument("--max-val-samples", type=int, default=0, help="Cap val samples (0 = all).")
    parser.add_argument("--max-train-samples", type=int, default=500, help="Cap train samples for split stats (0 = all).")
    parser.add_argument(
        "--n-values",
        type=int,
        nargs="+",
        default=[1, 4, 8, 16, 24, 32, 40, 50],
        help="Frame counts N for temporal saturation curve.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESUNET_ROOT / "eval_vis" / "eda_atsyn",
        help="Output folder for JSON, CSV, and PNG figures.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
    return parser.parse_args()


def _load_sample_tensors(rec: SampleRecord, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(turb [1, T, 3, H, W], gt [1, 3, H, W])` in `[0, 1]` float32."""
    if rec.is_npy:
        turb_np = np.array(np.load(rec.turb_path), dtype=np.uint8, copy=True)
        gt_np = np.array(np.load(rec.gt_path), dtype=np.uint8, copy=True)
        if gt_np.ndim == 4:
            gt_np = gt_np[0]
    else:
        frame_paths = _list_images(rec.turb_path)
        turb_np = np.stack(
            [np.array(Image.open(p).convert("RGB"), dtype=np.uint8, copy=True) for p in frame_paths],
            axis=0,
        )
        gt_file = _list_images(rec.gt_path)[0] if rec.gt_path.is_dir() else rec.gt_path
        gt_np = np.array(Image.open(gt_file).convert("RGB"), dtype=np.uint8, copy=True)

    turb = torch.from_numpy(turb_np).permute(0, 3, 1, 2).contiguous().unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
    gt = torch.from_numpy(gt_np).permute(2, 0, 1).contiguous().unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
    return turb, gt


def _sobel_magnitude(img: torch.Tensor) -> torch.Tensor:
    """Return `[1, 1, H, W]` Sobel gradient magnitude on luminance."""
    luma = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=img.device).view(1, 1, 3, 3)
    ky = kx.transpose(-2, -1)
    gx = F.conv2d(luma, kx, padding=1)
    gy = F.conv2d(luma, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1.0e-12)


def _radial_fft_profile(img: torch.Tensor, num_bins: int = 64) -> np.ndarray:
    """Compute azimuthally averaged log10(power) profile across normalized radius `[0, 1]`."""
    luma = (0.299 * img[0, 0] + 0.587 * img[0, 1] + 0.114 * img[0, 2]).float()
    luma = luma - luma.mean()
    h, w = int(luma.shape[0]), int(luma.shape[1])
    spec = torch.fft.fftshift(torch.fft.fft2(luma, norm="ortho"))
    power = (spec.real ** 2 + spec.imag ** 2).clamp_min(1.0e-12)
    log_power = torch.log10(power)

    yy = torch.linspace(-1.0, 1.0, h, device=img.device).view(h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=img.device).view(1, w)
    rr = torch.sqrt(xx * xx + yy * yy) / np.sqrt(2.0)
    bin_idx = torch.clamp((rr * num_bins).long(), 0, num_bins - 1).view(-1)
    flat_lp = log_power.view(-1)

    sums = torch.zeros(num_bins, device=img.device, dtype=torch.float64)
    counts = torch.zeros(num_bins, device=img.device, dtype=torch.float64)
    sums.scatter_add_(0, bin_idx, flat_lp.double())
    counts.scatter_add_(0, bin_idx, torch.ones_like(flat_lp, dtype=torch.float64))
    prof = (sums / counts.clamp_min(1.0)).cpu().numpy()
    return prof


def _pearson_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    fa = a.reshape(-1).double()
    fb = b.reshape(-1).double()
    fa = fa - fa.mean()
    fb = fb - fb.mean()
    denom = torch.sqrt((fa * fa).sum() * (fb * fb).sum()).clamp_min(1.0e-12)
    return float((fa * fb).sum().item() / denom.item())


def _summarize_array(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "p10": float(np.percentile(arr, 10)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(arr.max()),
    }


def _collect_basic_split_stats(
    records: Sequence[SampleRecord],
    device: torch.device,
    max_samples: int,
    split_name: str,
) -> Dict[str, Any]:
    subset = list(records[:max_samples]) if max_samples > 0 else list(records)
    frame_counts: List[int] = []
    resolutions: Dict[str, int] = {}
    gt_means: List[float] = []
    gt_stds: List[float] = []
    raw_psnrs: List[float] = []

    for idx, rec in enumerate(subset, 1):
        turb, gt = _load_sample_tensors(rec, device)
        _, t, _, h, w = turb.shape
        frame_counts.append(t)
        res_key = f"{h}x{w}"
        resolutions[res_key] = resolutions.get(res_key, 0) + 1
        gt_means.append(float(gt.mean().item()))
        gt_stds.append(float(gt.std().item()))
        raw_psnrs.append(compute_psnr(turb[:, t // 2], gt))
        if idx % 200 == 0 or idx == len(subset):
            print(f"[{split_name}] basic stats: {idx}/{len(subset)}")

    return {
        "total_discovered": len(records),
        "analyzed": len(subset),
        "frames_per_seq": _summarize_array(frame_counts),
        "resolutions": resolutions,
        "gt_mean": _summarize_array(gt_means),
        "gt_std": _summarize_array(gt_stds),
        "raw_center_psnr": _summarize_array(raw_psnrs),
        "raw_center_psnr_values": raw_psnrs,
        "gt_mean_values": gt_means,
    }


def _save_plots(
    out_dir: Path,
    val_basic: Dict[str, Any],
    train_basic: Optional[Dict[str, Any]],
    n_curve: List[Dict[str, Any]],
    lucky_worst: Sequence[float],
    lucky_best: Sequence[float],
    lucky_spreads: Sequence[float],
    fft_profiles: Dict[str, np.ndarray],
    example_vis: Optional[Dict[str, Any]],
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[AVISO] matplotlib nao encontrado; pulando geracao dos graficos PNG.")
        return

    # Fig 1: Split distributions
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=160)
    axes[0].hist(val_basic["raw_center_psnr_values"], bins=30, alpha=0.65, density=True, label="Val/Test")
    if train_basic is not None:
        axes[0].hist(train_basic["raw_center_psnr_values"], bins=30, alpha=0.55, density=True, label="Train")
    axes[0].set_title("Distribuicao de PSNR Bruto (Frame Central vs GT)")
    axes[0].set_xlabel("PSNR (dB)")
    axes[0].set_ylabel("Densidade")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].hist(val_basic["gt_mean_values"], bins=30, alpha=0.65, density=True, label="Val/Test")
    if train_basic is not None:
        axes[1].hist(train_basic["gt_mean_values"], bins=30, alpha=0.55, density=True, label="Train")
    axes[1].set_title("Distribuicao de Luminancia Media (GT)")
    axes[1].set_xlabel("Intensidade Media [0, 1]")
    axes[1].set_ylabel("Densidade")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_split_distributions.png")
    plt.close(fig)

    # Fig 2: Temporal saturation curve
    ns = [r["n"] for r in n_curve]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=160)
    axes[0].plot(ns, [r["mean_psnr"] for r in n_curve], marker="o", label="I_mean(N)")
    axes[0].plot(ns, [r["frf_psnr"] for r in n_curve], marker="s", label="I_FRF(N)")
    if 24 in ns:
        axes[0].axvline(24, color="crimson", linestyle="--", alpha=0.7, label="N=24 (escolhido)")
    axes[0].set_title("Saturacao Temporal: PSNR vs Numero de Frames (N)")
    axes[0].set_xlabel("N frames")
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(ns, [r["mean_ssim"] for r in n_curve], marker="o", label="I_mean(N)")
    axes[1].plot(ns, [r["frf_ssim"] for r in n_curve], marker="s", label="I_FRF(N)")
    if 24 in ns:
        axes[1].axvline(24, color="crimson", linestyle="--", alpha=0.7, label="N=24 (escolhido)")
    axes[1].set_title("Saturacao Temporal: SSIM vs Numero de Frames (N)")
    axes[1].set_xlabel("N frames")
    axes[1].set_ylabel("SSIM")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_temporal_saturation_curve.png")
    plt.close(fig)

    # Fig 3: Intra-burst Lucky spread
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=160)
    axes[0].scatter(lucky_worst, lucky_best, s=10, alpha=0.45)
    lo = min(min(lucky_worst), min(lucky_best))
    hi = max(max(lucky_worst), max(lucky_best))
    axes[0].plot([lo, hi], [lo, hi], "r--", linewidth=1.2, label="y = x (sem variacao)")
    axes[0].set_title("Efeito Lucky Intra-Burst (Pior vs Melhor Frame)")
    axes[0].set_xlabel("Pior Frame PSNR (dB)")
    axes[0].set_ylabel("Melhor Frame PSNR (dB)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].hist(lucky_spreads, bins=30, alpha=0.75, color="teal")
    axes[1].axvline(float(np.mean(lucky_spreads)), color="crimson", linestyle="--", label=f"Media: {np.mean(lucky_spreads):.2f} dB")
    axes[1].set_title("Ganho Potencial Intra-Burst (Melhor - Pior)")
    axes[1].set_xlabel("Delta PSNR (dB)")
    axes[1].set_ylabel("Sequencias")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_intra_burst_lucky_spread.png")
    plt.close(fig)

    # Fig 4: Radial 2D-FFT spectrum
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=160)
    freqs = np.linspace(0.0, 1.0, len(fft_profiles["gt"]))
    for key, label, style in [
        ("gt", "GT (limpo)", "-"),
        ("raw_center", "Frame Bruto", ":"),
        ("i_mean_24", "I_mean (N=24)", "--"),
        ("i_frf_24", "I_FRF (N=24)", "-."),
    ]:
        ax.plot(freqs, fft_profiles[key], linestyle=style, linewidth=1.8, label=label)
    ax.set_title("Espectro de Potencia Radial Medio (2D-FFT)")
    ax.set_xlabel("Frequencia Espacial Normalizada (DC -> Nyquist)")
    ax.set_ylabel("log10(Potencia)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_radial_fft_spectrum.png")
    plt.close(fig)

    # Fig 5: Example U_var vs GT edges
    if example_vis is not None:
        fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), dpi=160)
        axes[0].imshow(example_vis["gt"])
        axes[0].set_title("GT")
        axes[1].imshow(example_vis["raw"])
        axes[1].set_title("Frame Bruto")
        axes[2].imshow(example_vis["uvar"], cmap="inferno")
        axes[2].set_title("Variancia Temporal U_var")
        axes[3].imshow(example_vis["edges"], cmap="inferno")
        axes[3].set_title(f"|Grad(GT)| (r={example_vis['corr']:.3f})")
        for a in axes:
            a.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / "fig5_uvar_vs_edges_example.png")
        plt.close(fig)


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[EDA] Device: {device} | val_root={args.val_root}")

    val_records = StaticBurstDataset._discover_samples(args.val_root)
    if not val_records:
        raise FileNotFoundError(f"No samples found under --val-root: {args.val_root}")

    train_basic: Optional[Dict[str, Any]] = None
    if args.train_root is not None and args.train_root.is_dir():
        train_records = StaticBurstDataset._discover_samples(args.train_root)
        if train_records:
            train_basic = _collect_basic_split_stats(train_records, device, args.max_train_samples, "train")

    val_subset = list(val_records[: args.max_val_samples]) if args.max_val_samples > 0 else list(val_records)
    frf_builder = FRFAnchorBuilder().to(device)
    lucky_builder = LuckyAnchorBuilder().to(device)

    n_values = sorted(set(int(n) for n in args.n_values if int(n) >= 1))
    n_metrics: Dict[int, Dict[str, List[float]]] = {
        n: {"mean_psnr": [], "mean_ssim": [], "frf_psnr": [], "frf_ssim": []} for n in n_values
    }
    lucky24_psnrs: List[float] = []
    lucky24_ssims: List[float] = []

    val_frame_counts: List[int] = []
    val_resolutions: Dict[str, int] = {}
    val_gt_means: List[float] = []
    val_gt_stds: List[float] = []
    val_raw_psnrs: List[float] = []

    lucky_worst: List[float] = []
    lucky_median: List[float] = []
    lucky_best: List[float] = []
    lucky_spreads: List[float] = []
    uvar_edge_corrs: List[float] = []

    fft_accum = {"gt": None, "raw_center": None, "i_mean_24": None, "i_frf_24": None}
    example_vis: Optional[Dict[str, Any]] = None

    for idx, rec in enumerate(val_subset, 1):
        turb, gt = _load_sample_tensors(rec, device)
        _, t, _, h, w = turb.shape

        val_frame_counts.append(t)
        res_key = f"{h}x{w}"
        val_resolutions[res_key] = val_resolutions.get(res_key, 0) + 1
        val_gt_means.append(float(gt.mean().item()))
        val_gt_stds.append(float(gt.std().item()))
        val_raw_psnrs.append(compute_psnr(turb[:, t // 2], gt))

        # Vectorized intra-burst per-frame PSNR
        mse_per_frame = ((turb[0] - gt) ** 2).mean(dim=(1, 2, 3)).clamp_min(1.0e-12)
        psnr_per_frame = (-10.0 * torch.log10(mse_per_frame)).cpu().numpy()
        w_p = float(psnr_per_frame.min())
        m_p = float(np.median(psnr_per_frame))
        b_p = float(psnr_per_frame.max())
        lucky_worst.append(w_p)
        lucky_median.append(m_p)
        lucky_best.append(b_p)
        lucky_spreads.append(b_p - w_p)

        # Temporal saturation curve (uniformly spaced indices up to N)
        for n in n_values:
            use_n = min(n, t)
            sel = np.linspace(0, t - 1, use_n, dtype=int)
            sub = turb[:, sel]
            imean = sub.mean(dim=1)
            ifrf = frf_builder.build(sub) if use_n > 1 else sub[:, 0]
            n_metrics[n]["mean_psnr"].append(compute_psnr(imean, gt))
            n_metrics[n]["mean_ssim"].append(compute_ssim(imean, gt))
            n_metrics[n]["frf_psnr"].append(compute_psnr(ifrf, gt))
            n_metrics[n]["frf_ssim"].append(compute_ssim(ifrf, gt))

        # Lucky24 reference + U_var vs Sobel(GT) correlation + 2D-FFT
        sel24 = np.linspace(0, t - 1, min(24, t), dtype=int)
        sub24 = turb[:, sel24]
        imean24 = sub24.mean(dim=1)
        ifrf24 = frf_builder.build(sub24)
        ilucky24 = lucky_builder.build(sub24)
        lucky24_psnrs.append(compute_psnr(ilucky24, gt))
        lucky24_ssims.append(compute_ssim(ilucky24, gt))

        uvar = compute_temporal_std(sub24)
        edges = _sobel_magnitude(gt)
        corr = _pearson_corr(uvar, edges)
        uvar_edge_corrs.append(corr)

        for key, tensor_img in [
            ("gt", gt),
            ("raw_center", turb[:, t // 2]),
            ("i_mean_24", imean24),
            ("i_frf_24", ifrf24),
        ]:
            prof = _radial_fft_profile(tensor_img)
            fft_accum[key] = prof if fft_accum[key] is None else (fft_accum[key] + prof)

        if example_vis is None:
            u_np = uvar[0, 0].cpu().numpy()
            e_np = edges[0, 0].cpu().numpy()
            u_np = (u_np - u_np.min()) / max(u_np.max() - u_np.min(), 1.0e-8)
            e_np = (e_np - e_np.min()) / max(e_np.max() - e_np.min(), 1.0e-8)
            example_vis = {
                "gt": gt[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy(),
                "raw": turb[0, t // 2].permute(1, 2, 0).clamp(0, 1).cpu().numpy(),
                "uvar": u_np,
                "edges": e_np,
                "corr": corr,
            }

        if idx % 100 == 0 or idx == len(val_subset):
            print(f"[val] EDA progress: {idx}/{len(val_subset)}")

    n_curve: List[Dict[str, Any]] = []
    for n in n_values:
        n_curve.append(
            {
                "n": n,
                "mean_psnr": float(np.mean(n_metrics[n]["mean_psnr"])),
                "mean_ssim": float(np.mean(n_metrics[n]["mean_ssim"])),
                "frf_psnr": float(np.mean(n_metrics[n]["frf_psnr"])),
                "frf_ssim": float(np.mean(n_metrics[n]["frf_ssim"])),
            }
        )

    fft_profiles = {k: v / float(len(val_subset)) for k, v in fft_accum.items() if v is not None}

    val_basic_summary = {
        "total_discovered": len(val_records),
        "analyzed": len(val_subset),
        "frames_per_seq": _summarize_array(val_frame_counts),
        "resolutions": val_resolutions,
        "gt_mean": _summarize_array(val_gt_means),
        "gt_std": _summarize_array(val_gt_stds),
        "raw_center_psnr": _summarize_array(val_raw_psnrs),
        "raw_center_psnr_values": val_raw_psnrs,
        "gt_mean_values": val_gt_means,
    }

    summary = {
        "val_basic": {k: v for k, v in val_basic_summary.items() if not k.endswith("_values")},
        "train_basic": (
            {k: v for k, v in train_basic.items() if not k.endswith("_values")}
            if train_basic is not None
            else None
        ),
        "temporal_saturation_curve": n_curve,
        "a0_lucky_n24": {
            "mean_psnr": float(np.mean(lucky24_psnrs)),
            "mean_ssim": float(np.mean(lucky24_ssims)),
        },
        "intra_burst_lucky": {
            "worst_frame_psnr": _summarize_array(lucky_worst),
            "median_frame_psnr": _summarize_array(lucky_median),
            "best_frame_psnr": _summarize_array(lucky_best),
            "spread_best_minus_worst_db": _summarize_array(lucky_spreads),
        },
        "uvar_vs_gt_edges_pearson_r": _summarize_array(uvar_edge_corrs),
        "radial_fft_profiles": {k: v.tolist() for k, v in fft_profiles.items()},
    }

    json_path = args.output_dir / "eda_summary.json"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    csv_path = args.output_dir / "eda_curves.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["n", "mean_psnr", "mean_ssim", "frf_psnr", "frf_ssim"])
        writer.writeheader()
        writer.writerows(n_curve)

    _save_plots(
        out_dir=args.output_dir,
        val_basic=val_basic_summary,
        train_basic=train_basic,
        n_curve=n_curve,
        lucky_worst=lucky_worst,
        lucky_best=lucky_best,
        lucky_spreads=lucky_spreads,
        fft_profiles=fft_profiles,
        example_vis=example_vis,
    )

    print("\n=== EDA ATSyn-static Concluida ===")
    print(f"Val/Test analisado: {len(val_subset)} sequencias | Raw PSNR medio={summary['val_basic']['raw_center_psnr']['mean']:.2f} dB")
    if summary["train_basic"] is not None:
        print(f"Train analisado:    {summary['train_basic']['analyzed']} sequencias | Raw PSNR medio={summary['train_basic']['raw_center_psnr']['mean']:.2f} dB")
    print(f"Spread Lucky (best-worst): {summary['intra_burst_lucky']['spread_best_minus_worst_db']['mean']:.2f} dB em media")
    print(f"Correlacao U_var vs |Grad(GT)|: r={summary['uvar_vs_gt_edges_pearson_r']['mean']:.4f}")
    print(f"A0-Lucky (N=24): PSNR={summary['a0_lucky_n24']['mean_psnr']:.2f} dB | SSIM={summary['a0_lucky_n24']['mean_ssim']:.4f}")
    print(f"Arquivos salvos em: {args.output_dir}")


if __name__ == "__main__":
    main()
