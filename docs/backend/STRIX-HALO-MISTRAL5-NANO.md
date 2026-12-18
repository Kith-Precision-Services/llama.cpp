# AMD Strix Halo (`gfx1151`, Vulkan RADV) Guide — Mistral 5 Nano (`NemoChonk` 95B-A7B MXFP4 + MTP)

This community branch (`strix-nemochonk-opt`) optimizes `llama.cpp` Vulkan RADV for **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf`, 52 GiB)** on **AMD Ryzen AI Max+ 395 / Radeon 8060S (Strix Halo, `gfx1151`, 128 GB unified UMA)**.

## What's Included in This Branch

1. **Upstream PR #35025 (by `eauchs` / Théophile Lafargue)** — `NemoChonk` model & recurrent replay support in GDP layers.
2. **Upstream PR #35102 (by `rvben` / Ruben J. Jongejan)** — Vulkan small-`K` `mul_mat` fast path for 3-stream Wide Residual Hyper-Connections (`k=1, k=3`).
3. **Vulkan Dynamic Epilogue Anchor for `GGML_OP_SCALE` (`scale.comp` + `ggml-vulkan-codegen.cpp`)** — Hooks `store_hook.glsl` into `scale.comp` and enables `GGML_OP_SCALE` as a runtime `shaderc` epilogue anchor, fusing all 60 Clamped ReLU² (`SCALE -> TANH -> SCALE -> RELU -> SQR`) chains per pass into a single dispatch (`-22 ms` on `pp512`, eliminating 4.7 GB of redundant DRAM reads/writes per chunk).
4. **Branch-Safe `concat.comp` / `concat_transpose.comp`** — Replaces speculative ternary selects with guarded branches so non-taken buffers are not speculatively loaded, and skips unnecessary 32-bit integer divisions for unit outer dimensions (`ne23 == 1`, `ne22 == 1`).

## Bare-Metal Benchmarks (AMD Strix Halo `gfx1151`, 128 GB LPDDR5X UMA, RADV)

| Benchmark | Stock `llama.cpp` (`cecd421`) | **`llama.cpp-strix` (`strix-nemochonk-opt`)** | Speedup vs Stock |
|---|---:|---:|---:|
| **`pp 512`** (`llama-bench -ngl 99 -fa 1`) | `677.01 tok/s` | **`877.41 tok/s`** | **`+29.6%`** |
| **`pp2048`** (`llama-bench -ngl 99 -fa 1`) | `648.91 tok/s` | **`878.67 tok/s`** | **`+35.4%`** |
| **`tg 128`** plain (`llama-bench -ngl 99 -fa 1`) | `34.02 tok/s` | **`34.52 tok/s`** | `+1.5%` |
| **Coding (`--spec-type draft-mtp --spec-draft-n-max 3`)** | — | **`41.1 – 42.3 tok/s`** (`+23%` vs `34.5` tg128; `+42.9%` vs `29.6` plain coding) | Matched token-for-token |

> All outputs verified character-for-character identical (`--temp 0 --seed 42`) against stock `llama.cpp` and between plain decode and `--spec-type draft-mtp --spec-draft-n-max 3`.

## Build & Run on AMD Strix Halo (Vulkan RADV + `shaderc` Codegen)

```sh
# 1. Build with Vulkan + runtime shaderc epilogue codegen enabled
cmake -S . -B build-vk-opt -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON
cmake --build build-vk-opt --target llama-bench llama-cli llama-server -j

# 2. Benchmark pp512 / pp2048 / tg128
./build-vk-opt/bin/llama-bench \
  -m /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf \
  -p 512,2048 -n 128 -ngl 99 -fa 1

# 3. Serve OpenAI-compatible API with built-in MTP speculative decoding (depth 3)
./build-vk-opt/bin/llama-server \
  -m /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf \
  -ngl 99 -fa on -c 32768 \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --host 127.0.0.1 --port 8080
```
