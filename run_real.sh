#!/usr/bin/env bash
# One explicit test per invocation. No arguments show help.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

_strip_ros_paths() {
  local raw="${1:-}" out="" part=""
  local IFS=':'
  for part in ${raw}; do
    case "${part}" in
      ""|/opt/ros/*|*/fusion_ros2_ws/*) continue ;;
      *) out="${out:+${out}:}${part}" ;;
    esac
  done
  printf '%s' "${out}"
}

_pin_cmd=()
if [[ "${FUSION_CPU_PIN:-1}" != "0" ]] && command -v taskset >/dev/null 2>&1; then
  _ncpu="$(nproc 2>/dev/null || echo 0)"
  if [[ "${_ncpu}" -ge 8 ]]; then
    if [[ "${1:-}" == localization ]]; then
      _pin_cmd=(taskset -c 6-7)
    else
      _pin_cmd=(taskset -c 0-5)
    fi
  fi
fi

if [[ "${1:-}" == localization ]]; then
  export ROS_DOMAIN_ID=42
else
  # Isolate Unitree SDK2 / fusion-venv even if PC2 ~/.bashrc sourced ROS 1 Noetic (menu 2) or ROS 2 Foxy (menu 1).
  unset PYTHONPATH ROS_ROOT ROS_PACKAGE_PATH ROS_MASTER_URI ROS_DISTRO ROS_VERSION \
        ROS_ETC_DIR ROS_LOCALHOST_ONLY AMENT_PREFIX_PATH COLCON_PREFIX_PATH \
        CYCLONEDDS_URI RMW_IMPLEMENTATION
  if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
    export LD_LIBRARY_PATH="$(_strip_ros_paths "${LD_LIBRARY_PATH}")"
  fi
  export ROS_DOMAIN_ID=0 PYTHONNOUSERSITE=1
fi

exec "${_pin_cmd[@]}" python3 -u -m scripts.sim2real.real_test "$@"
