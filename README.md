---
license: apache-2.0
base_model: SteelmanLabs/Dexter-1-0.8B
pipeline_tag: robotics
library_name: mlx
tags:
- mlx
- mixed-precision
- affine
- vla
- gui-agents
- computer-use
- dexter
---

# Dexter-1-0.8B — Mixed Precision 4/6/8-bit

Mixed-precision **4/6/8-bit affine (`group_size=64`, `mode="affine"`)** MLX quantization of [SteelmanLabs/Dexter-1-0.8B](https://huggingface.co/SteelmanLabs/Dexter-1-0.8B) for lower memory usage on Apple Silicon / [`dexter_mlx`](https://github.com/Steelman-Labs/dexter).

## Download Weights

The quantized `model.safetensors` (662.7 MB / 632 MiB) exceeds GitHub's 100 MB git blob limit and is hosted on Release `v0.1.0`:

```bash
./scripts/download_weights.sh
```

This downloads `pretrained_model/model.safetensors` in place so the repo root is a complete Dexter-1 model directory.

## Bundle Summary

| Property | Value |
| --- | --- |
| Base model | `SteelmanLabs/Dexter-1-0.8B` (Apache-2.0) |
| 4-bit scope (1 tensor) | `embed_tokens` (`bits=4`, `group_size=64`, `mode="affine"`) |
| 6-bit scope (186 tensors) | All 24 language layers (`language.layers.*`, `bits=6`, `group_size=64`, `mode="affine"`) |
| 8-bit scope (50 tensors) | All 12 vision blocks and vision patch merger (`visual.blocks.*`, `visual.merger.*`, `bits=8`, `group_size=64`, `mode="affine"`) |
| Full-precision scope | All 10 custom VLA head tensors (`pointer_head.*`, `step_expert.*`, `task_status_head.*` in FP32), `state_proj.*`, `head_tokens`, `visual.patch_embed`, `visual.pos_embed`, norms, biases, `conv1d`, `A_log`, `dt_bias` |
| Omitted unused tensors | `model.vlm_with_expert.vlm.lm_head.weight` (unused by Dexter VLA inference) |
| Weight size | **662.7 MB** (down from 4,433.5 MB FP32 — **6.69x smaller**) |

## Verified Parity vs BF16 MLX Reference (1280x800)

Verified end-to-end on the official `Steelman-Labs/dexter` parity fixtures (`results_mlx.json`):

| Fixture | Task | Pointer Error | Task Status Max Diff | Buttons/Gestures |
| --- | --- | ---: | ---: | --- |
| `fire_0.npz` | Click the blue Submit button | `1.55 px` | `1.19e-6` | Exact |
| `fire_1.npz` | Click the Cancel button | `15.49 px` | `2.74e-6` | Exact |
| `fire_2.npz` | Open the File menu | `2.40 px` | `2.39e-5` | Exact |
| **Mean / Max** | | **`6.48 px` / `15.49 px`** | | |

## Loading in `dexter_mlx`

Use per-layer bit widths from `quantization_config.json` (or infer `bits = (weight.shape[-1] * 32) // (scales.shape[-1] * group_size)`) in `nn.quantize(model, class_predicate=...)`, and use `self.head_tokens.weight.dtype` instead of `self.embed_tokens.weight.dtype` in `MlxBackbone.encode_prefix` / `encode_image`. `load_heads` works unmodified.
