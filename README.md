# lumen

An LLM inference engine written from scratch in C++20. It loads real open-source models (GPT-2, then Llama)
and runs them with no PyTorch or ML libraries, every part of the model is implemented here.

PyTorch is only used on the side, to export the weights and to check that lumen's outputs match it layer by layer.

**Status:** early. The weight format and loader are done, the transformer forward pass is next.

## Building

```bash
# python env, only for exporting weights and generating test references
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# export GPT-2 weights + reference outputs into models/
python scripts/export_gpt2.py

# build and test
cmake -B build
cmake --build build -j
ctest --test-dir build --output-on-failure

./build/engine models/gpt2.bin
```

## How it's tested

`scripts/export_gpt2.py` runs GPT-2 in PyTorch on a fixed input and saves the output of every layer.
Each part of lumen's forward pass gets compared against those to within 1e-5, so if something breaks
it's clear exactly which layer it's in.

## Layout

```
src/        the engine, no dependencies
tests/      googletest, checked against pytorch's outputs
scripts/    weight export and reference generation
docs/       file format
```
