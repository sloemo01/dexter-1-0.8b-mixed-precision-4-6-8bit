"""Quantize SteelmanLabs/Dexter-1-0.8B to mixed-precision MLX affine (4-bit embed, 6-bit language, 8-bit vision)."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx
from safetensors import safe_open

sys.path.insert(0, "/home/ubuntu/repos/dexter/src/server")
from dexter_mlx.config import FP32_SUFFIXES, RENAMED, TORCH_HEAD_PREFIXES, VLM_PREFIX

SRC_DIR = Path("/dev/shm/dexter-src")
OUT_DIR = Path("/home/ubuntu/repos/Dexter-1-0.8B-MLX-Mixed-4-6-8bit")

GROUP_SIZE = 64
MODE = "affine"
DTYPE = mx.bfloat16


def map_key(key: str) -> str | None:
    if key.startswith(TORCH_HEAD_PREFIXES):
        return None
    if key in RENAMED:
        return RENAMED[key]
    if key.startswith(VLM_PREFIX + "language_model."):
        name = "language." + key.removeprefix(VLM_PREFIX + "language_model.")
        return name.replace("linear_attn.conv1d.weight", "linear_attn.conv_weight")
    if key.startswith(VLM_PREFIX + "visual."):
        return "visual." + key.removeprefix(VLM_PREFIX + "visual.")
    raise ValueError(f"Unmapped key: {key}")


def bits_for_tensor(name: str, shape: tuple[int, ...]) -> int | None:
    if len(shape) != 2 or not name.endswith(".weight") or name.endswith(FP32_SUFFIXES):
        return None
    if name == "embed_tokens.weight":
        return 4
    if name.startswith("language.layers."):
        return 6
    if name.startswith("visual.blocks.") or name.startswith("visual.merger."):
        return 8
    return None


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)
    (OUT_DIR / "pretrained_model").mkdir()

    for rel in [
        "LICENSE",
        "config.json",
        "model_settings.json",
        "pretrained_model/config.json",
        "pretrained_model/policy_preprocessor_step_5_normalizer_processor.safetensors",
    ]:
        shutil.copy2(SRC_DIR / rel, OUT_DIR / rel)
    shutil.copytree(SRC_DIR / "processor", OUT_DIR / "processor")

    src_weights = SRC_DIR / "pretrained_model" / "model.safetensors"
    out_tensors: dict[str, mx.array] = {}
    counts_by_bits: dict[int, int] = {4: 0, 6: 0, 8: 0}
    max_err_by_bits: dict[int, tuple[float, str]] = {4: (0.0, ""), 6: (0.0, ""), 8: (0.0, "")}
    per_module_bits: dict[str, int] = {}
    unquant_backbone_count = 0
    heads_count = 0
    omitted_count = 0

    with safe_open(str(src_weights), framework="numpy") as f:
        for k in f.keys():
            if k.startswith("model.vlm_with_expert.vlm.lm_head."):
                omitted_count += 1
                continue

            arr_np = f.get_tensor(k)

            if k.startswith(TORCH_HEAD_PREFIXES):
                out_tensors[k] = mx.array(arr_np, dtype=mx.float32)
                heads_count += 1
                continue

            mapped = map_key(k)
            assert mapped is not None

            bits = bits_for_tensor(mapped, arr_np.shape)
            if bits is not None:
                assert arr_np.shape[-1] % GROUP_SIZE == 0, f"{k} shape {arr_np.shape} not divisible by {GROUP_SIZE}"
                w_bf16 = mx.array(arr_np, dtype=DTYPE)
                q_w, scales, biases = mx.quantize(
                    w_bf16, group_size=GROUP_SIZE, bits=bits, mode=MODE
                )
                deq = mx.dequantize(
                    q_w, scales, biases, group_size=GROUP_SIZE, bits=bits, mode=MODE
                )
                mx.eval(q_w, scales, biases, deq)
                diff_norm = float(mx.linalg.norm((w_bf16 - deq).astype(mx.float32)).item())
                ref_norm = float(mx.linalg.norm(w_bf16.astype(mx.float32)).item()) + 1e-12
                rel = diff_norm / ref_norm
                if rel > max_err_by_bits[bits][0]:
                    max_err_by_bits[bits] = (rel, mapped)

                prefix = k.removesuffix(".weight")
                out_tensors[f"{prefix}.weight"] = q_w
                out_tensors[f"{prefix}.scales"] = scales
                out_tensors[f"{prefix}.biases"] = biases
                counts_by_bits[bits] += 1
                per_module_bits[mapped.removesuffix(".weight")] = bits
            else:
                target_dtype = mx.float32 if mapped.endswith(FP32_SUFFIXES) else DTYPE
                t = mx.array(arr_np, dtype=target_dtype)
                mx.eval(t)
                out_tensors[k] = t
                unquant_backbone_count += 1

    out_weights = OUT_DIR / "pretrained_model" / "model.safetensors"
    metadata = {
        "format": "mlx",
        "quantization_mode": MODE,
        "quantization_group_size": str(GROUP_SIZE),
        "quantization_bits": "mixed(embed=4,language=6,vision=8)",
        "base_model": "SteelmanLabs/Dexter-1-0.8B",
    }
    mx.save_safetensors(str(out_weights), out_tensors, metadata=metadata)

    # Top-level config.json with standard MLX mixed-precision quantization block
    top_cfg = json.loads((OUT_DIR / "config.json").read_text())
    top_cfg["quantization"] = {
        "group_size": GROUP_SIZE,
        "mode": MODE,
        "bits_by_scope": {
            "embed_tokens": 4,
            "language.layers.*": 6,
            "visual.blocks.*": 8,
            "visual.merger.*": 8,
        },
    }
    (OUT_DIR / "config.json").write_text(json.dumps(top_cfg, indent=2) + "\n")

    quant_meta = {
        "mode": MODE,
        "group_size": GROUP_SIZE,
        "dtype": "bfloat16",
        "quantization_backend": "mlx.core.quantize",
        "bits_by_scope": {
            "embed_tokens": 4,
            "language.layers.*": 6,
            "visual.blocks.*": 8,
            "visual.merger.*": 8,
        },
        "full_precision_scope": [
            "pointer_head.*",
            "step_expert.*",
            "task_status_head.*",
            "state_proj.*",
            "head_tokens",
            "visual.patch_embed",
            "visual.pos_embed",
            "norms",
            "biases",
            "conv1d",
            "A_log",
            "dt_bias",
        ],
        "omitted_unused_tensors": [
            "model.vlm_with_expert.vlm.lm_head.weight",
        ],
        "per_module_bits": per_module_bits,
    }
    (OUT_DIR / "quantization_config.json").write_text(
        json.dumps(quant_meta, indent=2) + "\n"
    )

    src_size = src_weights.stat().st_size
    out_size = out_weights.stat().st_size
    print(f"Quantized tensors by bits: {counts_by_bits} (total={sum(counts_by_bits.values())})")
    print(f"Unquantized backbone: {unquant_backbone_count}, Heads (FP32): {heads_count}, Omitted: {omitted_count}")
    print(f"Total output tensors: {len(out_tensors)}")
    print(f"Source size: {src_size / 1e6:.1f} MB -> Output size: {out_size / 1e6:.1f} MB ({src_size / out_size:.2f}x smaller)")
    for b in (4, 6, 8):
        err, key = max_err_by_bits[b]
        print(f"  {b}-bit max relative dequant L2 error: {err:.6f} ({key})")


if __name__ == "__main__":
    main()
