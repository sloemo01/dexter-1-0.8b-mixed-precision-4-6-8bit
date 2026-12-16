#!/usr/bin/env bash
set -euo pipefail

REPO="${DEXTER_MIXED_REPO:-sloemo01/dexter-1-0.8b-mixed-precision-4-6-8bit}"
TAG="${DEXTER_MIXED_TAG:-v0.1.0}"
ASSET="dexter-1-0.8b-mixed-4-6-8bit-model.safetensors"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${ROOT}/pretrained_model/model.safetensors"

echo "Downloading ${ASSET} -> ${DEST}"
curl -fL --progress-bar "https://github.com/${REPO}/releases/download/${TAG}/${ASSET}" -o "${DEST}"
