#!/usr/bin/env bash
set -euo pipefail

DEST="${1:-data/mnist}"
BASE_URL="https://storage.googleapis.com/cvdf-datasets/mnist"
FILES=(
  "train-images-idx3-ubyte"
  "train-labels-idx1-ubyte"
  "t10k-images-idx3-ubyte"
  "t10k-labels-idx1-ubyte"
)

mkdir -p "$DEST"

for f in "${FILES[@]}"; do
  if [ -f "$DEST/$f" ]; then
    echo "already exists: $DEST/$f"
    continue
  fi
  echo "downloading $f.gz ..."
  curl -fsSL "$BASE_URL/$f.gz" -o "$DEST/$f.gz"
  gzip -df "$DEST/$f.gz"
done

ls -lh "$DEST"
