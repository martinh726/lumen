# lumen

An LLM inference engine written from scratch in C++20. It loads real open-source models (GPT-2, then Llama)
and generates text using no PyTorch or ML libraries, only code in this repo.

> Work in progress. See the roadmap below.

## Quick start

```bash
# 1. Python environment (only used for exporting weights and generating test references)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Export GPT-2 weights and reference outputs into models/
python scripts/export_gpt2.py

# 3. Build and test the engine
cmake -B build
cmake --build build -j
ctest --test-dir build --output-on-failure

# 4. Run
./build/engine models/gpt2.bin
```

## Layout

```
src/        the engine (C++, no dependencies)
tests/      GoogleTest tests, compared against PyTorch reference outputs
scripts/    Python: weight export, references, benchmarks
docs/       file format and design notes
```

## Roadmap

**Phase 1: correctness**
- [x] Project setup, weight export script, file format
- [ ] Weight loader
- [ ] Embeddings, LayerNorm, matmul, attention, GELU/MLP
- [ ] Full forward pass matches PyTorch to 1e-5
- [ ] BPE tokenizer
- [ ] Sampling: temperature, top-k, top-p

**Phase 2: speed** (tokens/sec tracked after each step)
- [ ] KV cache
- [ ] Multithreading
- [ ] AVX2 SIMD kernels
- [ ] int8 quantization

**Phase 3: usability**
- [ ] Python bindings (pybind11)
- [ ] Llama support (TinyLlama / Llama 3.2 1B)
- [ ] Benchmarks against llama.cpp and PyTorch
