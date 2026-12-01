#!/usr/bin/env bash
set -euo pipefail

# Run with: sudo ./scripts/setup.sh

if [[ "${EUID}" -ne 0 ]]; then
  echo "Please run with sudo: sudo $0" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TARGET_USER="${SUDO_USER:-root}"

run_as_user() {
  if [[ "${TARGET_USER}" != "root" ]]; then
    sudo -u "${TARGET_USER}" -- "$@"
  else
    "$@"
  fi
}

echo "[1/4] Installing system dependencies (g++, python3, curl, git)..."
apt-get update -qq
apt-get install -y --no-install-recommends g++ python3 python3-venv curl git ca-certificates

echo "[2/4] Ensuring uv is installed..."
if ! run_as_user bash -c 'command -v uv >/dev/null 2>&1'; then
  run_as_user bash -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'
fi
UV_BIN="$(run_as_user bash -c 'command -v uv || echo "$HOME/.local/bin/uv"')"

echo "[3/4] Setting up Python virtual environment and installing hrmagent..."
cd "${PROJECT_ROOT}"
if [[ ! -d ".venv" ]]; then
  run_as_user "${UV_BIN}" venv .venv
fi
run_as_user "${UV_BIN}" pip install -e . --python .venv/bin/python

echo "[4/4] Downloading GGUF models into models/gguf/..."
MODELS_DIR="${PROJECT_ROOT}/models/gguf"
run_as_user mkdir -p "${MODELS_DIR}"

download_model() {
  local url="$1"
  local dest="$2"
  if [[ -f "${dest}" ]]; then
    echo "  [skip] ${dest} already exists"
    return 0
  fi
  echo "  [download] ${dest}"
  run_as_user curl -fL --progress-bar "${url}" -o "${dest}.part"
  run_as_user mv "${dest}.part" "${dest}"
}

download_model \
  "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf" \
  "${MODELS_DIR}/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf"

download_model \
  "https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-0.5b-instruct-q5_k_m.gguf" \
  "${MODELS_DIR}/Qwen2.5-Coder-0.5B-Instruct-Q5_K_M.gguf"

download_model \
  "https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf" \
  "${MODELS_DIR}/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"

echo "Setup complete. Run tests with: .venv/bin/pytest -q"
