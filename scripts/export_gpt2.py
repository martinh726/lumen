"""Export GPT-2 from Hugging Face into lumen's binary format (see docs/format.md).

Writes two files:
  models/gpt2.bin       every weight of the model
  models/gpt2_ref.bin   the model's intermediate outputs for a fixed input,
                        which the C++ tests compare against (to ~1e-5)

Usage:
  python scripts/export_gpt2.py            # GPT-2 small (124M)
  python scripts/export_gpt2.py gpt2-medium
"""

import struct
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

MAGIC = b"LUMN"
VERSION = 1
OUT_DIR = Path(__file__).resolve().parent.parent / "models"

# The fixed input used for the reference outputs. Its token IDs are saved too,
# so the C++ side never needs a tokenizer to run the tests.
REF_TEXT = "Hello, my name is"


def write_file(path, config, tensors):
    """config: (n_layer, n_head, n_embd, vocab_size, n_ctx); tensors: dict name -> np.ndarray"""
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", VERSION))
        f.write(struct.pack("<5I", *config))
        f.write(struct.pack("<I", len(tensors)))
        for name, arr in tensors.items():
            arr = np.ascontiguousarray(arr, dtype="<f4")
            name_bytes = name.encode("ascii")
            f.write(struct.pack("<I", len(name_bytes)))
            f.write(name_bytes)
            f.write(struct.pack("<I", arr.ndim))
            f.write(struct.pack(f"<{arr.ndim}I", *arr.shape))
            f.write(arr.tobytes())
    size_mb = path.stat().st_size / 1e6
    print(f"wrote {path} ({len(tensors)} tensors, {size_mb:.1f} MB)")


def export_weights(model):
    cfg = model.config
    config = (cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.vocab_size, cfg.n_positions)
    tensors = {}
    for name, t in model.transformer.state_dict().items():
        # Older transformers versions store the causal mask as a buffer; it isn't a weight.
        if name.endswith(".attn.bias") or name.endswith(".attn.masked_bias"):
            continue
        tensors[name] = t.detach().float().numpy()
    # lm_head.weight is the same tensor as wte.weight (weight tying), so it isn't saved twice.
    write_file(OUT_DIR / "gpt2.bin", config, tensors)


def export_reference(model, tokenizer):
    ids = tokenizer(REF_TEXT, return_tensors="pt").input_ids  # shape [1, T]
    captured = {}

    def save(name):
        def hook(_module, _inputs, output):
            out = output[0] if isinstance(output, tuple) else output
            captured[name] = out[0].detach().float().numpy()  # drop the batch dim -> [T, ...]
        return hook

    tr = model.transformer
    hooks = [tr.drop.register_forward_hook(save("embeddings"))]  # wte + wpe (dropout is off in eval)
    for i, block in enumerate(tr.h):
        hooks += [
            block.ln_1.register_forward_hook(save(f"h.{i}.ln_1")),
            block.attn.register_forward_hook(save(f"h.{i}.attn")),
            block.ln_2.register_forward_hook(save(f"h.{i}.ln_2")),
            block.mlp.register_forward_hook(save(f"h.{i}.mlp")),
            block.register_forward_hook(save(f"h.{i}.out")),
        ]
    hooks.append(tr.ln_f.register_forward_hook(save("ln_f")))

    with torch.no_grad():
        logits = model(ids).logits[0]
    for h in hooks:
        h.remove()

    tensors = {"input_ids": ids[0].numpy().astype(np.float32)}  # stored as floats for simplicity
    tensors.update(captured)
    tensors["logits"] = logits.numpy()
    write_file(OUT_DIR / "gpt2_ref.bin", (0, 0, 0, 0, 0), tensors)
    print(f"reference input: {REF_TEXT!r} -> token ids {ids[0].tolist()}")
    print(f"next token (greedy): {tokenizer.decode(logits[-1].argmax())!r}")


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "gpt2"
    OUT_DIR.mkdir(exist_ok=True)
    model = GPT2LMHeadModel.from_pretrained(name).eval()
    tokenizer = GPT2TokenizerFast.from_pretrained(name)
    export_weights(model)
    export_reference(model, tokenizer)


if __name__ == "__main__":
    main()
