# Seppia-Ampere v0.2.0-rc1

Experimental community modifications based on [Seppia v0.8.6](https://github.com/sfumato-ai/seppia/tree/v0.8.6).
This source distribution retains the [Business Source License 1.1](../LICENSE) and [third-party notices](../THIRD_PARTY_NOTICES.txt).
Review the Additional Use Grant before production use. Models and drafter weights are separate and subject to their own terms.

## 双卡启动 / Dual GPU quick start

Linux, CUDA SM86, two 16 GiB RTX 3070 Laptop GPUs, dual EPYC 7532 and 256 GiB host RAM were used for development. Follow the upstream build prerequisites, then configure from the repository root.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DSEPPIA_ENABLE_CUDA=ON -DSEPPIA_BUILD_CLI=ON
cmake --build build -j 20  # reduce parallelism on smaller hosts
BIN=$PWD/build/seppia
# Supply the executable, first GGUF shard and matching DFlash2 directory.
CUDA_VISIBLE_DEVICES=1,0 bash ampere/serve.sh iq4 "$BIN" "$IQ4_GGUF" "$DRAFT"
# Stop with Ctrl+C before switching models.
CUDA_VISIBLE_DEVICES=1,0 bash ampere/serve.sh xl "$BIN" "$XL_GGUF" "$DRAFT"
```

Use a patched source build. Upstream binaries may ignore these experimental variables.
The first visible GPU is primary. The second handles selected expert computation in 20 layers. This is a hardware-specific preset.
The foreground server listens only on 127.0.0.1:52155 without authentication. Use a free port and idle GPUs. The standalone launcher does not include the development host's thermal guard.

两个预设均为 Qwen4 35B A3B，单并发、1M 上下文、SEAL4 KV、DFlash2。iq4 使用 Abliterated UD-IQ4_XS，xl 使用 UD-Q4_K_XL。更换显卡时先核对可见顺序和可用显存。此版本只针对上述组合做了短测。

## RC1 smoke results / 短测

| Profile | Chinese decode | Python decode | 10,782 input tokens / TTFT |
|---|---:|---:|---:|
| iq4 | 137.0 | 310.2 | 4090.7 |
| xl | 117.8 | 264.6 | 3235.5 |

Tokens/s, one run each with the same incrementally linked executable and host test harness. Decode uses 383 intervals for 384 output tokens. Input/TTFT includes request overhead. No full-window or long-duration validation of this combined build. Clean build results follow.

## 从零构建复测 / Clean build

Source snapshot c673236, Linux, GCC 15.2, CUDA 13.2, CMake 4.5.2, Ninja 1.13.2.
The test host ran the launcher under a separate thermal guard, one model at a time.
Run CTest before starting the server. Run smoke.py from another terminal after the server is ready.

```bash
ctest --test-dir build -R '^(engine_loop|models_kv_pool|spec_policy|serve_openai_spec|qwen4_deferred_gdn_tree_and_slot_lifecycle)$' --output-on-failure
# With one profile running, choose a new output filename per run.
python3 ampere/smoke.py > results.jsonl
```

Five selected tests passed. GCC emitted warnings in upstream kv_pool.cpp and openai_spec.cpp. Passing tests do not resolve those diagnostics.

| Preset | Chinese tok/s | Python tok/s | 10,782 input tokens / TTFT (tok/s) | TTFT (s) | Correct pairs |
|---|---:|---:|---:|---:|---:|
| iq4 | 137.1 | 310.2 | 4083.1 | 2.6406 | 3/3 |
| xl | 117.7 | 264.7 | 3237.9 | 3.3300 | 2/3 |

One run per profile. All eight streams completed. The script measures throughput and records responses for manual review. It does not grade answers or execute generated code.
Expected pairs are 7,119 / 5,931 / 33,1736. IQ4 returned all three with extra commentary. XL returned 17,119 for the first pair. Both answered 17+26 correctly.
These samples cannot isolate the effects of quantization, speculation, or dual GPU execution.

本轮只确认构建、启动和短请求可复现。1M 是配置容量，实际最长输入 10,782 tokens。两种预设都没有完全满足检索题的格式与内容要求。下一步应固定权重和提示词，分别关闭投机解码与副卡，对照同一道题。
