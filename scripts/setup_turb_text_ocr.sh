#!/usr/bin/env bash
set -euo pipefail

OCR_TOOLS_DIR="${OCR_TOOLS_DIR:-$HOME/ocr_tools}"
REPOS_DIR="$OCR_TOOLS_DIR/repos"
WEIGHTS_DIR="$OCR_TOOLS_DIR/weights"

mkdir -p "$REPOS_DIR" "$WEIGHTS_DIR" "$WEIGHTS_DIR/dan"

# Locate gdown (active env, ~/.local/bin, ResUNet venv, dataset/.venv, or install via pip)
GDOWN_CMD=()
if command -v gdown >/dev/null 2>&1; then
  GDOWN_CMD=("$(command -v gdown)")
elif [ -x "$HOME/.local/bin/gdown" ]; then
  GDOWN_CMD=("$HOME/.local/bin/gdown")
elif [ -x "$HOME/venvs/resunet/bin/gdown" ]; then
  GDOWN_CMD=("$HOME/venvs/resunet/bin/gdown")
elif [ -x "$HOME/venvs/resunet/bin/python" ] && "$HOME/venvs/resunet/bin/python" -c "import gdown" >/dev/null 2>&1; then
  GDOWN_CMD=("$HOME/venvs/resunet/bin/python" -m gdown)
elif python3 -c "import gdown" >/dev/null 2>&1; then
  GDOWN_CMD=(python3 -m gdown)
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  RESUNET_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
  WORKSPACE_ROOT="$(cd "$RESUNET_ROOT/.." && pwd)"
  if [ -x "$RESUNET_ROOT/.venv/bin/gdown" ]; then
    GDOWN_CMD=("$RESUNET_ROOT/.venv/bin/gdown")
  elif [ -x "$WORKSPACE_ROOT/dataset/.venv/bin/gdown" ]; then
    GDOWN_CMD=("$WORKSPACE_ROOT/dataset/.venv/bin/gdown")
  elif [ -x "$HOME/venvs/resunet/bin/python" ]; then
    echo "[setup] gdown nao encontrado; instalando gdown no venv resunet..."
    "$HOME/venvs/resunet/bin/python" -m pip install --quiet gdown
    GDOWN_CMD=("$HOME/venvs/resunet/bin/python" -m gdown)
  elif command -v python3 >/dev/null 2>&1; then
    echo "[setup] gdown nao encontrado; instalando gdown via pip..."
    python3 -m pip install --quiet --user gdown || python3 -m pip install --quiet gdown
    GDOWN_CMD=(python3 -m gdown)
  fi
fi

if [ "${#GDOWN_CMD[@]}" -eq 0 ]; then
  echo "[erro] Nao foi possivel localizar ou instalar 'gdown'." >&2
  exit 1
fi
echo "[setup] Usando gdown: ${GDOWN_CMD[*]}"
echo "[setup] Diretorio destino: $OCR_TOOLS_DIR"

clone_if_missing() {
  local url="$1"
  local dest="$2"
  if [ -d "$dest/.git" ]; then
    echo "[git] Ja existe: $dest"
  else
    echo "[git] Clonando $url -> $dest"
    git clone --depth 1 "$url" "$dest"
  fi
}

# 1. Repositorios oficiais dos 3 avaliadores OCR
clone_if_missing "https://github.com/clovaai/deep-text-recognition-benchmark.git" "$REPOS_DIR/deep-text-recognition-benchmark"
clone_if_missing "https://github.com/Wang-Tianwei/Decoupled-attention-network.git" "$REPOS_DIR/Decoupled-attention-network"
clone_if_missing "https://github.com/ayumiymk/aster.pytorch.git" "$REPOS_DIR/aster.pytorch"

# 2. Peso oficial ASTER (GitHub Release direto)
ASTER_CKPT="$WEIGHTS_DIR/aster_demo.pth.tar"
if [ -s "$ASTER_CKPT" ]; then
  echo "[peso] ASTER ja existe: $ASTER_CKPT"
else
  echo "[peso] Baixando ASTER demo.pth.tar ..."
  curl -fL --retry 3 "https://github.com/ayumiymk/aster.pytorch/releases/download/v1.0/demo.pth.tar" -o "${ASTER_CKPT}.tmp"
  mv "${ASTER_CKPT}.tmp" "$ASTER_CKPT"
fi

# 3. Peso oficial CRNN (None-VGG-BiLSTM-CTC.pth via Google Drive clovaai)
CRNN_CKPT="$WEIGHTS_DIR/None-VGG-BiLSTM-CTC.pth"
if [ -s "$CRNN_CKPT" ]; then
  echo "[peso] CRNN ja existe: $CRNN_CKPT"
else
  echo "[peso] Baixando CRNN None-VGG-BiLSTM-CTC.pth ..."
  "${GDOWN_CMD[@]}" "https://drive.google.com/uc?id=1GGC2IRYEMQviZhqQpbtpeTgHO_IXWetG" -O "${CRNN_CKPT}.tmp"
  mv "${CRNN_CKPT}.tmp" "$CRNN_CKPT"
fi

# 4. Pesos oficiais DAN (pasta Google Drive oficial Decoupled-attention-network)
if find "$WEIGHTS_DIR/dan" -type f -name "*.pth*" | grep -q .; then
  echo "[peso] Pesos DAN ja existem em: $WEIGHTS_DIR/dan"
else
  echo "[peso] Baixando pasta de pesos do DAN ..."
  "${GDOWN_CMD[@]}" --folder "https://drive.google.com/drive/folders/1MK0WUH-ofIPT4ZNTbcb0sburatJyEF1X" -O "$WEIGHTS_DIR/dan"
fi

echo ""
echo "=== Resumo da instalacao em $OCR_TOOLS_DIR ==="
find "$WEIGHTS_DIR" -maxdepth 4 -type f -exec ls -lh {} +
