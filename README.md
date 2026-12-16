# Dexter-1-0.8B — Mixed Precision (4/6/8-bit)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Base Model](https://img.shields.io/badge/Base%20Model-SteelmanLabs%2FDexter--1--0.8B-orange)](https://huggingface.co/SteelmanLabs/Dexter-1-0.8B)
[![Format](https://img.shields.io/badge/Format-MLX%20Affine%20(4%2F6%2F8--bit)-green)](quantization_config.json)
[![Weights Size](https://img.shields.io/badge/Weights-662.7%20MB%20(6.69x%20smaller)-brightgreen)](https://github.com/sloemo01/dexter-1-0.8b-mixed-precision-4-6-8bit/releases/tag/v0.1.0)

A memory-efficient **mixed-precision 4/6/8-bit affine MLX quantization** of [SteelmanLabs/Dexter-1-0.8B](https://huggingface.co/SteelmanLabs/Dexter-1-0.8B) built for Apple Silicon and [`Steelman-Labs/dexter`](https://github.com/Steelman-Labs/dexter) (`dexter_mlx`).

It shrinks the original **4,433.5 MB FP32** checkpoint down to **662.7 MB** (**6.69× smaller**) while preserving all custom Vision-Language-Action (VLA) prediction heads, state projections, norms, and biases in full precision.

---

## Table of Contents

- [Overview](#overview)
- [Why Mixed Precision (4/6/8-bit)?](#why-mixed-precision-468-bit)
- [Quantization Breakdown](#quantization-breakdown)
- [Quick Start & Downloading Weights](#quick-start--downloading-weights)
- [Verified Parity Benchmarks](#verified-parity-benchmarks)
- [Integrating with `dexter_mlx`](#integrating-with-dexter_mlx)
- [Repository Layout](#repository-layout)
- [Reproducing the Quantization](#reproducing-the-quantization)
- [License & Attribution](#license--attribution)

---

## Overview

[Dexter-1-0.8B](https://huggingface.co/SteelmanLabs/Dexter-1-0.8B) is Steelman Labs' Vision-Language-Action (VLA) policy for GUI computer use. Built on `Hcompany/Holo-3.1-0.8B` (a `Qwen3_5` hybrid linear/full-attention VLM), each inference step reads:

- A short text instruction (e.g. `Click the "Apply" button`)
- Two desktop frames spaced 200 ms apart
- A zoomed foveal crop around the cursor
- The last 60 cursor history states (2 seconds at 30 Hz)
- 4 learned head tokens

In a single causal forward pass, the backbone feeds three custom VLA heads:
1. **Pointer Head (`pointer_head`)** — predicts the target `(x, y)` cursor coordinate via global-first patch attention.
2. **Gesture / Step Expert (`step_expert`)** — predicts the mouse gesture (`move`, `hold`, `click`, `double_click`, `right_click`, `scroll_up`, `scroll_down`).
3. **Task Status Head (`task_status_head`)** — classifies task status (`in_progress`, `done`, `impossible`).

---

## Why Mixed Precision (4/6/8-bit)?

Different components of a GUI VLA have very different sensitivity to quantization noise:

- **Token Embeddings (`embed_tokens` → 4-bit)**: At `248,320 × 1,024`, the vocabulary table is the single largest tensor in the model. Quantizing it to 4-bit affine (`group_size=64`) saves ~130 MB compared to 8-bit with minimal impact on short GUI instructions.
- **Language Backbone (`language.layers.*` → 6-bit)**: The 24 hybrid GatedDeltaNet + FullAttention decoder layers account for most of the remaining weight footprint. 6-bit affine (`group_size=64`) provides a strong balance between memory reduction and hidden-state fidelity (`max relative L2 dequant error: 0.0278`).
- **Vision Tower & Patch Merger (`visual.blocks.*`, `visual.merger.*` → 8-bit)**: Accurate cursor grounding depends on fine-grained spatial features from the screen and foveal crop, so all 12 vision blocks and the patch merger stay at 8-bit (`max relative L2 dequant error: 0.0109`).
- **VLA Heads & Sensitive Parameters (Full Precision)**: All 10 custom VLA head tensors (`pointer_head.*`, `step_expert.*`, `task_status_head.*`) remain **FP32** so `dexter_server`'s `load_heads` loads them unmodified. `state_proj`, `head_tokens`, `visual.patch_embed`, `visual.pos_embed`, all norms, biases, `conv1d`, `A_log`, and `dt_bias` remain unquantized.
- **Unused LM Head Omitted**: `model.vlm_with_expert.vlm.lm_head.weight` (1.02 GB in FP32) is never used during Dexter VLA inference and is removed.

---

## Quantization Breakdown

| Component | Scope | Format (`group_size=64`, `mode="affine"`) | Tensor Count | Max Rel. Dequant L2 Error |
| --- | --- | --- | ---: | ---: |
| Token Embeddings | `embed_tokens` | **4-bit affine** (`uint32` + `bf16` scales/biases) | 1 (3 arrays) | `0.10057` |
| Language Decoder | `language.layers.*` (24 layers) | **6-bit affine** (`uint32` + `bf16` scales/biases) | 186 (558 arrays) | `0.02780` |
| Vision Encoder & Merger | `visual.blocks.*` (12 blocks), `visual.merger.*` | **8-bit affine** (`uint32` + `bf16` scales/biases) | 50 (150 arrays) | `0.01094` |
| Unquantized Backbone | `state_proj`, `head_tokens`, `patch_embed`, `pos_embed`, norms, biases, `conv1d`, `A_log`, `dt_bias` | **BF16 / FP32** | 239 | — |
| Custom VLA Heads | `pointer_head.*`, `step_expert.*`, `task_status_head.*` | **FP32** | 10 | — |
| Unused LM Head | `model.vlm_with_expert.vlm.lm_head.weight` | *Omitted* | 1 removed | — |
| **Total Saved** | `pretrained_model/model.safetensors` | **662.7 MB (632 MiB)** vs 4,433.5 MB FP32 | **960 arrays** | **6.69× smaller** |

Exact per-module bit assignments are recorded in [`quantization_config.json`](quantization_config.json) and summarized in [`config.json`](config.json).

---

## Quick Start & Downloading Weights

Because `pretrained_model/model.safetensors` (632 MiB) exceeds GitHub's 100 MB git object limit, the weights are hosted on [GitHub Releases (`v0.1.0`)](https://github.com/sloemo01/dexter-1-0.8b-mixed-precision-4-6-8bit/releases/tag/v0.1.0).

### 1. Clone and download the weights

```bash
git clone https://github.com/sloemo01/dexter-1-0.8b-mixed-precision-4-6-8bit.git
cd dexter-1-0.8b-mixed-precision-4-6-8bit
./scripts/download_weights.sh
```

### 2. Or download the safetensors directly with `curl`

```bash
curl -fL \
  https://github.com/sloemo01/dexter-1-0.8b-mixed-precision-4-6-8bit/releases/download/v0.1.0/dexter-1-0.8b-mixed-4-6-8bit-model.safetensors \
  -o pretrained_model/model.safetensors
```

Once downloaded, the repository root is a complete, self-contained Dexter-1 model directory (`pretrained_model/` + `processor/` + `config.json` + `model_settings.json`).

---

## Verified Parity Benchmarks

Verified end-to-end against the official `Steelman-Labs/dexter` BF16 MLX reference outputs (`tests/server/fixtures/parity/results_mlx.json`) on a **1280×800** screen, including native `mlx.nn.quantize` loading + `HeadsOnly` FP32 head loading:

| Fixture | Instruction | Pointer Error (1280×800) | Δx / Δy | Task Status Max Diff | Buttons / Gestures |
| --- | --- | ---: | ---: | ---: | --- |
| `fire_0.npz` | Click the blue Submit button | `1.55 px` | `-0.77 / +1.34 px` | `1.19e-6` | Exact |
| `fire_1.npz` | Click the Cancel button | `15.49 px` | `+15.25 / -2.73 px` | `2.74e-6` | Exact |
| `fire_2.npz` | Open the File menu | `2.40 px` | `-1.03 / -2.17 px` | `2.39e-5` | Exact |
| **Mean / Max** | | **`6.48 px` / `15.49 px`** | | | **100% Exact** |

---

## Integrating with `dexter_mlx`

Upstream [`dexter_mlx/backbone.py`](https://github.com/Steelman-Labs/dexter/blob/main/src/server/dexter_mlx/backbone.py) assumes unquantized weights and checks `self.embed_tokens.weight.dtype` (which becomes `mx.uint32` when `embed_tokens` is a `nn.QuantizedEmbedding`). Two small updates enable loading this mixed-precision checkpoint:

### 1. Read activation dtype from `head_tokens` instead of `embed_tokens`

In `MlxBackbone.encode_prefix` and `MlxBackbone.encode_image`:

```python
dtype = self.head_tokens.weight.dtype  # bfloat16 (embed_tokens.weight is uint32 when quantized)
```

### 2. Quantize matching modules before `model.update(...)`

```python
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from dexter_mlx.backbone import convert_tensor, map_checkpoint_key

def infer_bits(weight_shape, scales_shape, group_size=64):
    in_features = scales_shape[-1] * group_size
    return (weight_shape[-1] * 32) // in_features

def load_quantized_backbone_weights(model, weights_file, dtype=mx.bfloat16, group_size=64, mode="affine"):
    raw = mx.load(str(weights_file))
    loaded, quantized_prefixes = {}, set()
    for key, value in raw.items():
        name = map_checkpoint_key(key)
        if name is None:
            continue
        if name.startswith("language.embed_tokens."):
            name = name.removeprefix("language.")
        if name.endswith(".scales"):
            quantized_prefixes.add(name.removesuffix(".scales"))
            loaded[name] = value.astype(dtype)
        elif name.endswith(".biases"):
            loaded[name] = value.astype(dtype)
        else:
            loaded[name] = value

    for name in list(loaded):
        if name.endswith((".scales", ".biases")):
            continue
        if name.endswith(".weight") and name.removesuffix(".weight") in quantized_prefixes:
            continue
        loaded[name] = convert_tensor(name, loaded[name], dtype)

    vocab_size = loaded["embed_tokens.scales"].shape[0]
    model.embed_tokens = nn.Embedding(vocab_size, model.embed_tokens.weight.shape[1])

    per_prefix_bits = {
        p: infer_bits(loaded[f"{p}.weight"].shape, loaded[f"{p}.scales"].shape, group_size)
        for p in quantized_prefixes
    }
    nn.quantize(
        model,
        class_predicate=lambda path, mod: (
            {"group_size": group_size, "bits": per_prefix_bits[path], "mode": mode}
            if path in per_prefix_bits
            else False
        ),
    )
    model.update(tree_unflatten(list(loaded.items())))
    mx.eval(model.parameters())
```

`load_heads(...)` in `dexter_server/mlx_runner.py` works **unmodified**, since all 10 custom VLA head tensors keep their original checkpoint names and FP32 dtype.

---

## Repository Layout

```text
.
├── README.md
├── LICENSE
├── config.json
├── model_settings.json
├── quantization_config.json
├── pretrained_model/
│   ├── config.json
│   ├── policy_preprocessor_step_5_normalizer_processor.safetensors
│   └── model.safetensors          # downloaded via ./scripts/download_weights.sh
├── processor/
│   ├── chat_template.jinja
│   ├── config.json
│   ├── merges.txt
│   ├── preprocessor_config.json
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   ├── video_preprocessor_config.json
│   └── vocab.json
└── scripts/
    ├── download_weights.sh        # fetches model.safetensors from Release v0.1.0
    ├── quantize_mixed.py          # reproducible mixed-precision quantization script
    └── verify_parity.py           # native MLX load + official fixture parity verifier
```

---

## Reproducing the Quantization

```bash
# Requires mlx, safetensors, huggingface_hub, numpy
python scripts/quantize_mixed.py

# Verify native MLX nn.quantize loading + official dexter parity fixtures
python scripts/verify_parity.py .
```

---

## License & Attribution

- **License**: [Apache-2.0](LICENSE)
- **Original Model**: [SteelmanLabs/Dexter-1-0.8B](https://huggingface.co/SteelmanLabs/Dexter-1-0.8B) by [Steelman Labs](https://steelmanlabs.com)
- **Server / Client**: [Steelman-Labs/dexter](https://github.com/Steelman-Labs/dexter)
