"""Build and verify the standalone `fusion-g1-runner.tar.gz` deployment bundle for Unitree G1 PC2."""
from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
import subprocess
import tarfile
import time

FUSION_ROOT = Path(__file__).resolve().parents[2]

DEV_ONLY_SCRIPTS = (
    "build_g1_runner_bundle.py",
    "eval_stage0_onboard_mujoco.py",
    "export_onboard_models.py",
)

TEXT_SUFFIXES = (".md", ".py", ".sh", ".txt", ".yaml", ".json")

REQUIRED_EXPORTS = (
    "sim2real/exports/yoloe-11s-seg.onnx",
    "sim2real/exports/v6.0_onboard/build_trt85_engines.sh",
    "sim2real/exports/v6.0_onboard/generator_denoiser_step.onnx",
    "sim2real/exports/v6.0_onboard/generator_norm_cfg.npz",
    "sim2real/exports/v6.0_onboard/generator_obs_encoder.onnx",
    "sim2real/exports/v6.0_onboard/sim_depth.npz",
    "sim2real/exports/v6.0_onboard/tracker_510d.onnx",
    "sim2real/exports/v6.0_onboard/tracker_meta.json",
)

BUNDLE_TESTS = (
    "tests/test_gemini335.py",
    "tests/test_depth_equivalence.py",
    "tests/test_onboard_faults.py",
    "tests/test_real_entry.py",
    "tests/test_yoloe_pickup.py",
    "tests/test_session_workflow.py",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info(repo_root: Path) -> tuple[str, str]:
    branch = subprocess.check_output(
        ["git", "branch", "--show-current"], cwd=str(repo_root)
    ).decode("utf-8").strip()
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(repo_root)
    ).decode("utf-8").strip()
    return branch or "detached", rev


def normalized_payload(path: Path) -> bytes:
    raw = path.read_bytes()
    if path.suffix in TEXT_SUFFIXES:
        return raw.replace(b"\r\n", b"\n")
    return raw


def build_bundle(out_dir: Path, bundle_name: str = "fusion-g1-runner") -> dict[str, str | int]:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_path = out_dir / f"{bundle_name}.tar.gz"
    sha_path = out_dir / f"{bundle_name}.tar.gz.sha256"

    for rel in REQUIRED_EXPORTS:
        p = FUSION_ROOT / rel
        if not p.is_file() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Missing required onboard export asset: {p}")

    branch, rev = git_info(FUSION_ROOT)
    sim2real_scripts = sorted(
        f"scripts/sim2real/{p.name}"
        for p in (FUSION_ROOT / "scripts" / "sim2real").glob("*.py")
        if p.name not in DEV_ONLY_SCRIPTS
    )
    rel_paths = sorted(
        [
            "docs/G1_REAL_STEPS.md",
            "docs/G1_YOLOE_PICKUP.md",
            "docs/G1_TEST_REPORT_AND_SIM2REAL_ISSUES.md",
            "run_real.sh",
            "scripts/sim2real/depth_native.cpp",
            "sim2real/configs/g1edu_u2_v6_onboard.yaml",
            "sim2real/env/requirements_orin_py38.txt",
            "sim2real/env/setup_orin_env.sh",
            *sim2real_scripts,
            *REQUIRED_EXPORTS,
            *BUNDLE_TESTS,
        ]
    )

    entries: dict[str, bytes] = {}
    built_ts = int(time.time())
    built_iso = time.strftime("%Y-%m-%d %H:%M:%S %z", time.localtime(built_ts))
    entries["REVISION.txt"] = f"{branch}\n{rev}\nbuilt_at: {built_iso}\n".encode("utf-8")
    entries["scripts/__init__.py"] = b""
    for rel in rel_paths:
        src = FUSION_ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing bundle source file: {src}")
        entries[rel] = normalized_payload(src)

    ordered_rels = sorted(entries.keys())
    sha_lines = "".join(f"{sha256_bytes(entries[r])}  {r}\n" for r in ordered_rels)
    entries["SHA256SUMS"] = sha_lines.encode("utf-8")
    all_members = ordered_rels + ["SHA256SUMS"]

    with tarfile.open(str(archive_path), "w:gz", compresslevel=5) as tf:
        for rel in all_members:
            payload = entries[rel]
            info = tarfile.TarInfo(name=f"{bundle_name}/{rel}")
            info.size = len(payload)
            info.mtime = built_ts
            info.mode = 0o755 if rel.endswith(".sh") else 0o644
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            tf.addfile(info, io.BytesIO(payload))

    archive_sha = sha256_file(archive_path)
    sha_path.write_text(f"{archive_sha}  {archive_path.name}\n", encoding="utf-8", newline="\n")

    # Self-verify archive integrity before returning.
    with tarfile.open(str(archive_path), "r:gz") as tf:
        members = tf.getmembers()
        if len(members) != len(all_members):
            raise RuntimeError("Archive member count mismatch")
        for rel in all_members:
            extracted = tf.extractfile(f"{bundle_name}/{rel}")
            if extracted is None or sha256_bytes(extracted.read()) != sha256_bytes(entries[rel]):
                raise RuntimeError(f"Archive verification failed for {rel}")

    return {
        "archive": str(archive_path),
        "sha256_file": str(sha_path),
        "sha256": archive_sha,
        "size_bytes": int(archive_path.stat().st_size),
        "files_count": len(ordered_rels),
        "branch": branch,
        "revision": rev,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_dir", type=Path, required=True, help="Output directory for `fusion-g1-runner.tar.gz`.")
    p.add_argument("--name", type=str, default="fusion-g1-runner")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    report = build_bundle(args.out_dir, bundle_name=args.name)
    for k, v in report.items():
        print(f"{k}: {v}")
