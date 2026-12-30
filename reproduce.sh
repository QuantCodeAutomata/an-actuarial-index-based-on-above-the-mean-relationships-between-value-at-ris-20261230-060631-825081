#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -m pytest
for i in 1 2 3 4 5; do
  python -m "exp.exp$i"
done
