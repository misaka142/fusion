#!/usr/bin/env bash
# One explicit test per invocation. No arguments show help.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
if [[ "${1:-}" == localization ]]; then
  export ROS_DOMAIN_ID=42
fi
exec python3 -u -m scripts.sim2real.real_test "$@"
