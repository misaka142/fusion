#!/usr/bin/env bash
# One-click isolated Python 3.8 environment setup for Unitree G1 PC2 (Jetson Orin NX, JetPack 5.1.1).
# Does NOT touch system Python, ROS workspaces, ~/.bashrc, or existing miniconda3 environments.
#
# Usage (on G1 PC2 Linux Bash):
#   1) Online install (when PC2 has internet access):
#        bash sim2real/env/setup_orin_env.sh
#   2) Offline install (recommended on air-gapped G1 PC2 using pre-downloaded wheelhouse):
#        bash sim2real/env/setup_orin_env.sh --wheelhouse /path/to/wheelhouse
#   3) Custom venv path:
#        bash sim2real/env/setup_orin_env.sh --venv "$HOME/fusion-venv"
#   4) Existing Fusion venv only, install the pinned Orbbec SDK and verify without USB:
#        bash sim2real/env/setup_orin_env.sh --orbbec-only --wheelhouse /path/to/Orbbec_SDK_py38
#   5) Verify an existing SDK without installing anything:
#        bash sim2real/env/setup_orin_env.sh --verify-orbbec
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REQ_FILE="${SCRIPT_DIR}/requirements_orin_py38.txt"
VENV_DIR="${HOME}/fusion-venv"
WHEELHOUSE=""
SDK_MODE=""
PYTHON_BIN="/usr/bin/python3"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --venv)
      VENV_DIR="$2"
      shift 2
      ;;
    --wheelhouse)
      WHEELHOUSE="$2"
      shift 2
      ;;
    --orbbec-only|--verify-orbbec)
      [[ -z "${SDK_MODE}" ]] || { echo "[ERROR] Choose one SDK mode" >&2; exit 2; }
      SDK_MODE="$1"
      shift
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,16p' "${BASH_SOURCE[0]}"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

echo "Checking Jetson Orin NX host & Python 3.8..."
if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "aarch64" ]]; then
  echo "[ERROR] This script targets Jetson Orin NX (Linux aarch64), detected $(uname -s)/$(uname -m)." >&2
  exit 1
fi
# SDK-only mode deliberately avoids the general requirements resolver.
if [[ -n "${SDK_MODE}" ]]; then
  vpy="${VENV_DIR}/bin/python"
  if [[ ! -x "${vpy}" || ! -f "${VENV_DIR}/pyvenv.cfg" ]]; then
    echo "[ERROR] Prepare the Fusion 3.8 venv first: ${VENV_DIR}" >&2
    exit 1
  fi
  sdk_version="$("${vpy}" -I -B - "${VENV_DIR}" <<'PY'
import sys
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version

if sys.version_info[:2] != (3, 8) or sys.prefix == sys.base_prefix or Path(sys.prefix).resolve() != Path(sys.argv[1]).resolve():
    sys.exit("Expected a dedicated Python 3.8 Fusion venv")
try:
    print(version("pyorbbecsdk2"))
except PackageNotFoundError:
    print("absent")
PY
)"
  if [[ "${sdk_version}" == "absent" && "${SDK_MODE}" == "--orbbec-only" ]]; then
    sdk_source=(--index-url https://pypi.org/simple)
    if [[ -z "${WHEELHOUSE}" && -d "${SCRIPT_DIR}/wheelhouse" ]]; then
      WHEELHOUSE="${SCRIPT_DIR}/wheelhouse"
    fi
    if [[ -n "${WHEELHOUSE}" ]]; then
      [[ -d "${WHEELHOUSE}" ]] || { echo "[ERROR] Missing SDK wheelhouse" >&2; exit 1; }
      sdk_source=(--no-index --find-links "${WHEELHOUSE}")
    fi
    # Official Linux ARM64 CPython 3.8 wheel. Do not replace JetPack cv2 or NumPy.
    "${vpy}" -I -m pip --isolated --disable-pip-version-check install --no-deps --only-binary=:all: \
      "${sdk_source[@]}" --require-hashes -r /dev/stdin <<'REQ'
pyorbbecsdk2==2.1.3 --hash=sha256:2833fe861e12454a9c74af3237c5f68df94deb3ce1a2896e0dd3c93ed0e5bd5a
REQ
  elif [[ "${sdk_version}" != "2.1.3" ]]; then
    echo "[ERROR] Expected pyorbbecsdk2 2.1.3, found ${sdk_version}. No changes made." >&2
    exit 1
  fi
  "${vpy}" -I -B - <<'PY'
from pathlib import Path
from xml.etree import ElementTree
import sys
import cv2
import numpy as np
import pyorbbecsdk as ob

root = Path(ob.__file__).resolve().parent
if Path(sys.prefix).resolve() not in root.parents or ob.__version__ != "2.1.3" or str(ob.get_version()) != "2.10.6":
    sys.exit("Unexpected Orbbec SDK location or version")
xml = ElementTree.parse(root / "OrbbecSDKConfig.xml")
for key in ("LinuxUVCBackend", "LinuxUVCAutoRebootOnFault", "EnumerateNetDevice", "FileLogLevel"):
    if not xml.findall(".//" + key):
        sys.exit("Missing SDK configuration key " + key)
for symbol in ("Context", "Pipeline", "Config", "AlignFilter"):
    getattr(ob, symbol)
intr = ob.OBCameraIntrinsic()
intr.width, intr.height = 848, 480
intr.fx, intr.fy, intr.cx, intr.cy = 460., 460., 426., 240.
transform = ob.OBExtrinsic()
transform.rot = np.eye(3, dtype=np.float32)
transform.transform = np.zeros(3, dtype=np.float32)
p = ob.transformation2dto3d(ob.OBPoint2f(472., 194.), 1000., intr, transform)
np.testing.assert_allclose([p.x, p.y, p.z], [100., -100., 1000.], atol=.001, rtol=0)
print("[OK] pyorbbecsdk2", ob.__version__, "SDK", ob.get_version(), "cv2", cv2.__version__, "numpy", np.__version__)
print("[OK] Offline geometry verified. No camera opened.")
PY
  exit 0
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "[ERROR] Base Python not found: ${PYTHON_BIN}" >&2
  exit 1
fi
PY_VER="$("${PYTHON_BIN}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ "${PY_VER}" != "3.8" ]]; then
  echo "[ERROR] JetPack 5.1.1 TensorRT 8.5.2 requires Python 3.8, found ${PY_VER} (${PYTHON_BIN})." >&2
  exit 1
fi
"${PYTHON_BIN}" -c "import tensorrt as trt; assert str(trt.__version__).startswith('8.5.'), trt.__version__; print('  System TensorRT:', trt.__version__)"

echo "[2/4] Creating isolated venv with --system-site-packages at: ${VENV_DIR}"
if [[ ! -f "${VENV_DIR}/bin/activate" ]]; then
  "${PYTHON_BIN}" -m venv --system-site-packages "${VENV_DIR}"
else
  echo "  Existing venv found, reusing and verifying packages."
fi

# shellcheck disable=SC1090
source "${VENV_DIR}/bin/activate"

# Ensure CUDA 11.4 nvcc is on PATH in case pycuda builds from source.
if [[ -d "/usr/local/cuda/bin" ]]; then
  export PATH="/usr/local/cuda/bin:${PATH}"
fi
if [[ -d "/usr/local/cuda/lib64" ]]; then
  export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
fi

echo "[3/4] Installing required packages from ${REQ_FILE}..."
if [[ -n "${WHEELHOUSE}" ]]; then
  if [[ ! -d "${WHEELHOUSE}" ]]; then
    echo "[ERROR] Wheelhouse directory not found: ${WHEELHOUSE}" >&2
    exit 1
  fi
  echo "  Mode: OFFLINE (--wheelhouse ${WHEELHOUSE})"
  python -m pip install --no-index --find-links "${WHEELHOUSE}" -r "${REQ_FILE}"
elif [[ -d "${SCRIPT_DIR}/wheelhouse" ]]; then
  echo "  Mode: OFFLINE (auto-detected ${SCRIPT_DIR}/wheelhouse)"
  python -m pip install --no-index --find-links "${SCRIPT_DIR}/wheelhouse" -r "${REQ_FILE}"
else
  echo "  Mode: ONLINE (requires internet access on PC2)"
  python -m pip install -r "${REQ_FILE}"
fi

echo "[4/4] Verifying all 10 onboard hardware & inference imports..."
python - <<'PY'
import importlib
import sys

checks = [
    ("numpy", ()),
    ("scipy.spatial", ("cKDTree",)),
    ("yaml", ("safe_load",)),
    ("cv2", ("minAreaRect",)),
    ("onnxruntime", ("InferenceSession",)),
    ("tensorrt", ("Runtime", "nptype")),
    ("pycuda.driver", ("Stream",)),
    ("pyrealsense2", ("pipeline", "align")),
    ("cyclonedds", ()),
    ("unitree_sdk2py.core.channel", ("ChannelFactoryInitialize", "ChannelPublisher", "ChannelSubscriber")),
]

failed = []
for mod_name, attrs in checks:
    try:
        mod = importlib.import_module(mod_name)
        ver = getattr(mod, "__version__", "")
        if mod_name == "tensorrt" and not str(ver).startswith("8.5."):
            raise RuntimeError(f"Expected TensorRT 8.5.x, got {ver}")
        for attr in attrs:
            getattr(mod, attr)
        print(f"  [OK] {mod_name} {ver}")
    except Exception as exc:
        print(f"  [FAIL] {mod_name}: {type(exc).__name__}: {exc}")
        failed.append(mod_name)

if failed:
    sys.exit("Verification failed for: " + ", ".join(failed))
print("\n[SUCCESS] Fusion G1 Orin NX Python 3.8 environment is ready!")
PY

echo ""
echo "Activate before running Fusion tests (do NOT source ROS in this terminal):"
echo "  source \"${VENV_DIR}/bin/activate\""
echo "  export G1_IFACE=eth0"
