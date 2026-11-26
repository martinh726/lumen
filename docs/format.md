# The `.bin` file format

Every file written by `scripts/export_gpt2.py` (the model weights and the test references) uses this layout.
All integers are little-endian `uint32`, all tensor data is little-endian `float32` in row-major order.

```
header
  magic       4 bytes   the ASCII characters "LUMN"
  version     uint32    currently 1
  n_layer     uint32    \
  n_head      uint32     |
  n_embd      uint32     |  model config (all 0 in reference files)
  vocab_size  uint32     |
  n_ctx       uint32    /
  n_tensors   uint32

then n_tensors times:
  name_len    uint32
  name        name_len bytes of ASCII (no trailing \0)
  ndim        uint32
  shape       ndim x uint32
  data        product(shape) x float32
```

## GPT-2 tensor names you will see

| name                         | shape (GPT-2 small) | note |
|------------------------------|---------------------|------|
| `wte.weight`                 | [50257, 768]        | token embeddings, **also used as the output layer** |
| `wpe.weight`                 | [1024, 768]         | position embeddings |
| `h.{i}.ln_1.weight` / `.bias`| [768]               | LayerNorm before attention |
| `h.{i}.attn.c_attn.weight`   | [768, 2304]         | Q, K, V projections packed together |
| `h.{i}.attn.c_attn.bias`     | [2304]              | |
| `h.{i}.attn.c_proj.weight`   | [768, 768]          | attention output projection |
| `h.{i}.ln_2.weight` / `.bias`| [768]               | LayerNorm before the MLP |
| `h.{i}.mlp.c_fc.weight`      | [768, 3072]         | MLP up-projection |
| `h.{i}.mlp.c_proj.weight`    | [3072, 768]         | MLP down-projection |
| `ln_f.weight` / `.bias`      | [768]               | final LayerNorm |

**Watch out:** GPT-2's linear layers are stored as `[in, out]` (Hugging Face calls them `Conv1D`),
so `y = x @ W + b` with no transpose. Most other models (including Llama) store `[out, in]`.
