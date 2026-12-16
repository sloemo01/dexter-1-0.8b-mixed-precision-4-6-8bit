"""Fast exact end-to-end parity verification for MLX quantized Dexter-1-0.8B bundles.

1. Verifies native MLX `MlxBackbone` + `nn.quantize` loading (exact key/shape/dtype check + MLX quantized forward smoke test).
2. Dequantizes the saved MLX safetensors with `mx.dequantize` (exact affine dequantization) into bf16 and runs the
   exact Dexter-1 PyTorch inference backend on all 3 official parity fixtures (`fire_0.npz`, `fire_1.npz`, `fire_2.npz`)
   against `results_mlx.json` (the official BF16 MLX reference).
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
from mlx.utils import tree_flatten, tree_unflatten
from safetensors.torch import save_file as save_torch_safetensors
from transformers import AutoConfig

sys.path.insert(0, "/home/ubuntu/repos/dexter/src/server")
sys.path.insert(0, "/home/ubuntu/repos/dexter")

from dexter_mlx.backbone import MlxBackbone, convert_tensor, map_checkpoint_key
from dexter_mlx.decoder import TextShape
from dexter_mlx.vision import VisionShape
from dexter_model.policy import GuiVLAConfig
from dexter_server.config import CAPTURE_SIZES, PRETRAINED_DIR, PROCESSOR_DIR, WEIGHTS_FILE
from dexter_server.mlx_runner import load_heads
from dexter_server.runner import ModelRunner, loadable_checkpoint, require_dexter_config
from tests.server.support import PARITY_FIXTURES, load_parity_fire


def infer_bits(weight_shape: tuple[int, ...], scales_shape: tuple[int, ...], group_size: int) -> int:
    in_features = scales_shape[-1] * group_size
    packed_cols = weight_shape[-1]
    return (packed_cols * 32) // in_features


def verify_native_mlx_load(model_dir: Path) -> None:
    """Verify exact MLX `nn.quantize` + `model.update` + `load_heads` on the packaged bundle."""
    top_cfg = json.loads((model_dir / "config.json").read_text())
    qcfg = top_cfg["quantization"]
    group_size = qcfg["group_size"]
    mode = qcfg["mode"]
    dtype = mx.bfloat16

    with loadable_checkpoint(model_dir) as checkpoint_dir:
        pretrained = checkpoint_dir / PRETRAINED_DIR
        config = GuiVLAConfig.from_pretrained(pretrained)
        require_dexter_config(config)
        vlm = AutoConfig.from_pretrained(config.vlm_model_name)
        backbone = MlxBackbone(
            TextShape.read(vlm.text_config, config.num_vlm_layers),
            VisionShape.read(vlm.vision_config),
            config.action_dim,
            config.head_token_count,
        )
        raw = mx.load(str(pretrained / WEIGHTS_FILE))
        loaded = {}
        quantized_prefixes = set()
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

        for name in list(loaded.keys()):
            if name.endswith(".weight") and name.removesuffix(".weight") in quantized_prefixes:
                continue
            if name.endswith((".scales", ".biases")):
                continue
            loaded[name] = convert_tensor(name, loaded[name], dtype)

        vocab_size = loaded["embed_tokens.scales"].shape[0]
        hidden = backbone.embed_tokens.weight.shape[1]
        backbone.embed_tokens = nn.Embedding(vocab_size, hidden)

        per_prefix_bits = {
            p: infer_bits(loaded[f"{p}.weight"].shape, loaded[f"{p}.scales"].shape, group_size)
            for p in quantized_prefixes
        }

        def predicate(path: str, mod: nn.Module):
            bits = per_prefix_bits.get(path)
            if bits is None:
                return False
            return {"group_size": group_size, "bits": bits, "mode": mode}

        nn.quantize(backbone, class_predicate=predicate)
        expected = {name: value.shape for name, value in tree_flatten(backbone.parameters())}
        missing, unknown = expected.keys() - loaded.keys(), loaded.keys() - expected.keys()
        assert not missing and not unknown, f"missing={missing}, unknown={unknown}"
        wrong = {
            name: (loaded[name].shape, shape)
            for name, shape in expected.items()
            if loaded[name].shape != tuple(shape)
        }
        assert not wrong, f"wrong shapes: {wrong}"
        backbone.update(tree_unflatten(list(loaded.items())))
        mx.eval(backbone.parameters())

        # Smoke test native MLX QuantizedEmbedding + QuantizedLinear forward
        emb = backbone.embed_tokens(mx.array([[1, 2, 3]]))
        out = backbone.language.layers[0].mlp(emb)
        mx.eval(out)
        assert out.shape == (1, 3, hidden) and out.dtype == dtype

        # Verify PyTorch HeadsOnly loads strictly from the same model.safetensors
        heads = load_heads(config, vlm.text_config.hidden_size, pretrained / WEIGHTS_FILE)
        assert heads is not None

    bit_counts = {}
    for b in per_prefix_bits.values():
        bit_counts[b] = bit_counts.get(b, 0) + 1
    print(f"  [OK] Native MLX nn.quantize load + smoke test passed (layers by bits: {bit_counts})", flush=True)


def verify_parity_fixtures(model_dir: Path) -> None:
    """Dequantize saved MLX safetensors via mx.dequantize and run official parity fixtures."""
    top_cfg = json.loads((model_dir / "config.json").read_text())
    qcfg = top_cfg["quantization"]
    group_size = qcfg["group_size"]
    mode = qcfg["mode"]

    raw = mx.load(str(model_dir / PRETRAINED_DIR / WEIGHTS_FILE))
    q_prefixes = {k.removesuffix(".scales") for k in raw if k.endswith(".scales")}

    torch_state: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if k.endswith((".scales", ".biases")):
            continue
        if k.endswith(".weight") and k.removesuffix(".weight") in q_prefixes:
            p = k.removesuffix(".weight")
            scales = raw[f"{p}.scales"]
            biases = raw[f"{p}.biases"]
            bits = infer_bits(v.shape, scales.shape, group_size)
            deq = mx.dequantize(v, scales, biases, group_size=group_size, bits=bits, mode=mode)
            mx.eval(deq)
            torch_state[k] = torch.from_numpy(np.asarray(deq.astype(mx.float32))).to(torch.bfloat16)
        else:
            dt = torch.float32 if v.dtype == mx.float32 else torch.bfloat16
            mx.eval(v)
            torch_state[k] = torch.from_numpy(np.asarray(v.astype(mx.float32))).to(dt)

    # Add dummy lm_head (unused by Dexter VLA inference, required only if PyTorch PreTrainedModel loads strict)
    emb_shape = torch_state["model.vlm_with_expert.vlm.model.language_model.embed_tokens.weight"].shape
    torch_state["model.vlm_with_expert.vlm.lm_head.weight"] = torch.zeros(emb_shape, dtype=torch.bfloat16)

    with tempfile.TemporaryDirectory(prefix="dexter_parity_", dir="/dev/shm") as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / PRETRAINED_DIR).mkdir()
        (tmp_dir / PROCESSOR_DIR).symlink_to((model_dir / PROCESSOR_DIR).resolve())
        for name in ("config.json", "policy_preprocessor_step_5_normalizer_processor.safetensors"):
            (tmp_dir / PRETRAINED_DIR / name).symlink_to((model_dir / PRETRAINED_DIR / name).resolve())
        save_torch_safetensors(torch_state, str(tmp_dir / PRETRAINED_DIR / WEIGHTS_FILE))

        runner = ModelRunner.load(tmp_dir, "cpu", CAPTURE_SIZES)
        ref = json.loads((PARITY_FIXTURES / "results_mlx.json").read_text())
        screen_w, screen_h = 1280.0, 800.0
        errs = []
        for i, expected in enumerate(ref):
            t1 = time.time()
            fire = load_parity_fire(i)
            res = runner.run(fire)
            dt = time.time() - t1
            dx = (res.pointer_xy[0] - expected["pointer_xy"][0]) * screen_w
            dy = (res.pointer_xy[1] - expected["pointer_xy"][1]) * screen_h
            px_err = math.hypot(dx, dy)
            errs.append(px_err)
            status_diff = max(abs(a - b) for a, b in zip(res.task_status, expected["task_status"]))
            exp_act = np.array(expected["actions"])
            act_diff = float(np.max(np.abs(res.actions - exp_act)))
            gesture_match = np.array_equal(res.actions[:, 2:], exp_act[:, 2:])
            print(
                f"  fire_{i}.npz ({expected['instruction']}): "
                f"pointer_err={px_err:.2f} px (dx={dx:+.2f}, dy={dy:+.2f}) | "
                f"status_diff={status_diff:.2e} | "
                f"act_diff={act_diff:.5f} | buttons_exact={gesture_match} ({dt:.1f}s)",
                flush=True,
            )
        print(
            f"  Summary (1280x800): mean={sum(errs)/len(errs):.2f} px, max={max(errs):.2f} px\n",
            flush=True,
        )


def main() -> None:
    for arg in sys.argv[1:]:
        p = Path(arg)
        print(f"=== Verifying {p.name} ===", flush=True)
        verify_native_mlx_load(p)
        verify_parity_fixtures(p)


if __name__ == "__main__":
    main()
