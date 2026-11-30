#!/usr/bin/env bash
# Download FreshRetailNet-50K (CC BY 4.0) and check the published SHA-256 hashes.
set -euo pipefail
dir="${1:-../data}"
base="https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data"
mkdir -p "$dir"
for f in train.parquet eval.parquet; do
  [ -f "$dir/$f" ] || curl -fL --retry 3 -o "$dir/$f" "$base/$f"
done
python - "$dir" <<'PY'
import sys
from pathlib import Path
from uz.data import SHA256, verify
for name in SHA256:
    verify(Path(sys.argv[1]) / name)
    print("ok", name)
PY
