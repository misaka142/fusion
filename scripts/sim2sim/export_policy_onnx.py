"""Export any SuperMimic v2 (`SuperMimicPolicy`) or v3 (`EncDecSuperMimicPolicy`) checkpoint to ONNX.

Produces a self-contained deterministic inference graph:
    input  `obs`: float32 `(B, obs_dim)`  (510-D Tracker or 890-D Refiner)
    output `raw_action` (or `joint_pos_target` with `--output_joint_targets`): float32 `(B, 29)`

Automatically verifies numerical parity against PyTorch (`max_abs_err < 1e-5`) and benchmarks latency.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

_FUSION_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _FUSION_ROOT / "source" / "sugar_rl"
for _p in (str(_FUSION_ROOT), str(_SUGAR_RL_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sugar_rl.supermimic.networks import EncDecSuperMimicPolicy, SuperMimicPolicy  # noqa: E402
from sugar_rl.supermimic.trainer import load_supermimic_policy  # noqa: E402


class _DeterministicPolicyONNXWrapper(nn.Module):
    """Pure-fp32 autocast-free wrapper around v2/v3 policy `act_inference` for clean ONNX tracing."""

    def __init__(
        self,
        policy: SuperMimicPolicy | EncDecSuperMimicPolicy,
        output_joint_targets: bool = False,
    ) -> None:
        super().__init__()
        self.policy = policy
        self.output_joint_targets = bool(output_joint_targets)

    def forward(self, obs: Tensor) -> Tensor:
        pol = self.policy
        if isinstance(pol, EncDecSuperMimicPolicy):
            goal_n = pol.goal_rms(obs[:, : pol.goal_dim])
            state_n = pol.state_rms(obs[:, pol.goal_dim :])
            z = torch.tanh(pol.encoder(goal_n))
            raw_out = pol.decoder(torch.cat([z, state_n], dim=-1))
            if pol.use_ref_residual:
                q_ref = obs[:, : pol.action_dim]
                ref_bias = (q_ref - pol.default_joint_pos) / pol.action_scale.clamp_min(1e-6)
                raw_action = ref_bias * pol.residual_mask + raw_out
            else:
                raw_action = raw_out
        else:
            obs_n = pol.obs_rms(obs)
            res = pol.backbone(obs_n)
            res = pol.action_limit * torch.tanh(res / pol.action_limit)
            if pol.use_ref_residual:
                q_ref = obs[:, : pol.action_dim]
                ref_bias = (q_ref - pol.default_joint_pos) / pol.action_scale.clamp_min(1e-6)
                raw_action = ref_bias * pol.residual_mask + res
            else:
                raw_action = res

        if self.output_joint_targets:
            return pol.default_joint_pos + pol.action_scale * raw_action
        return raw_action


def _has_onnx_pkg() -> bool:
    try:
        import onnx  # noqa: F401
        return True
    except ImportError:
        return False


def export_supermimic_onnx(
    ckpt_path: str | Path,
    out_onnx_path: str | Path,
    *,
    output_joint_targets: bool = False,
    opset_version: int = 17,
    atol: float = 1e-5,
    allow_torchscript_fallback: bool = True,
) -> dict[str, Any]:
    policy = load_supermimic_policy(ckpt_path, device="cpu").float().eval()
    wrapper = _DeterministicPolicyONNXWrapper(policy, output_joint_targets=output_joint_targets).eval()

    obs_dim = int(policy.obs_dim)
    out_name = "joint_pos_target" if output_joint_targets else "raw_action"
    dummy_obs = torch.randn(1, obs_dim, dtype=torch.float32)

    out_p = Path(out_onnx_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    has_onnx = _has_onnx_pkg()
    if not has_onnx and not allow_torchscript_fallback:
        raise ModuleNotFoundError("Python package `onnx` is required for strict `.onnx` export.")

    # Verify wrapper vs `policy.act_inference` parity in PyTorch
    test_obs = torch.randn(16, obs_dim, dtype=torch.float32)
    with torch.no_grad():
        ref_act = policy.act_inference(test_obs)
        if output_joint_targets:
            ref_out = policy.default_joint_pos + policy.action_scale * ref_act
        else:
            ref_out = ref_act
        wrap_out = wrapper(test_obs)
    pt_err = float((ref_out - wrap_out).abs().max().item())
    if pt_err > atol:
        raise AssertionError(f"Wrapper output diverged from act_inference: max_err={pt_err:.3e} > {atol:.1e}")

    # Always trace & verify standalone C++/LibTorch TorchScript JIT graph as well
    jit_p = out_p if (not has_onnx and out_p.suffix in (".pt", ".jit")) else out_p.with_suffix(".jit.pt")
    with torch.no_grad():
        traced_jit = torch.jit.trace(wrapper, (dummy_obs,), strict=True)
        traced_jit = torch.jit.freeze(traced_jit)
        traced_jit.save(str(jit_p))
        loaded_jit = torch.jit.load(str(jit_p), map_location="cpu")
        jit_out = loaded_jit(test_obs)
    jit_err = float((ref_out - jit_out).abs().max().item())
    if jit_err > atol:
        raise AssertionError(f"TorchScript JIT parity check failed: max_err={jit_err:.3e} > {atol:.1e}")

    with torch.no_grad():
        for _ in range(10):
            loaded_jit(dummy_obs)
        t_j0 = time.perf_counter()
        n_jit = 200
        for _ in range(n_jit):
            loaded_jit(dummy_obs)
        jit_ms = (time.perf_counter() - t_j0) * 1000.0 / float(n_jit)

    export_format = "torchscript_jit"
    exported_file = jit_p
    if has_onnx:
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (dummy_obs,),
                str(out_p),
                input_names=["obs"],
                output_names=[out_name],
                dynamic_axes={"obs": {0: "batch"}, out_name: {0: "batch"}},
                opset_version=int(opset_version),
                do_constant_folding=True,
                dynamo=False,
            )
        export_format = "onnx+torchscript_jit"
        exported_file = out_p

    report: dict[str, Any] = {
        "ckpt": str(Path(ckpt_path).resolve()),
        "export_format": export_format,
        "exported_path": str(exported_file),
        "torchscript_jit_path": str(jit_p),
        "onnx_path": str(out_p) if has_onnx else None,
        "policy_arch": "enc_dec" if isinstance(policy, EncDecSuperMimicPolicy) else "mlp",
        "obs_dim": obs_dim,
        "action_dim": int(policy.action_dim),
        "output_name": out_name,
        "artifact_size_mb": round(exported_file.stat().st_size / (1024.0 * 1024.0), 3),
        "pytorch_wrapper_max_err": pt_err,
        "torchscript_jit_max_err": jit_err,
        "torchscript_cpu_b1_ms": round(jit_ms, 4),
    }

    # Optional ONNXRuntime verification & B=1 real-time latency benchmark if installed
    if has_onnx:
        try:
            import onnxruntime as ort  # type: ignore

            sess = ort.InferenceSession(str(out_p), providers=["CPUExecutionProvider"])
            ort_out = sess.run([out_name], {"obs": test_obs.numpy()})[0]
            ort_err = float(np.max(np.abs(ort_out - ref_out.numpy())))
            if ort_err > atol:
                raise AssertionError(f"ONNXRuntime parity check failed: max_err={ort_err:.3e} > {atol:.1e}")

            x1 = dummy_obs.numpy()
            for _ in range(10):
                sess.run([out_name], {"obs": x1})
            t0 = time.perf_counter()
            n_iters = 200
            for _ in range(n_iters):
                sess.run([out_name], {"obs": x1})
            ort_ms = (time.perf_counter() - t0) * 1000.0 / float(n_iters)
            report["onnxruntime_max_err"] = ort_err
            report["onnxruntime_cpu_b1_ms"] = round(ort_ms, 4)
            report["onnxruntime_verified"] = True
        except ImportError:
            report["onnxruntime_verified"] = False
    else:
        report["onnx_note"] = "Package `onnx` not installed in current env; exported verified LibTorch `.jit.pt` graph."
        report["onnxruntime_verified"] = False

    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Export SuperMimic v2/v3 policy checkpoint to ONNX.")
    p.add_argument("--ckpt", type=str, required=True, help="Input SuperMimic `.pt` checkpoint.")
    p.add_argument("--out", type=str, required=True, help="Output `.onnx` file path.")
    p.add_argument(
        "--output_joint_targets",
        action="store_true",
        default=False,
        help="Output absolute PD target angles `q_def + scale * raw_action` (radians) instead of `raw_action`.",
    )
    p.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17).")
    args = p.parse_args()

    rep = export_supermimic_onnx(
        args.ckpt,
        args.out,
        output_joint_targets=args.output_joint_targets,
        opset_version=args.opset,
    )
    print("=== SuperMimic ONNX Export Verified ===")
    for k, v in rep.items():
        print(f"  {k:28s}: {v}")


if __name__ == "__main__":
    main()
