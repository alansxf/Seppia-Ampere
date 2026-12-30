# Seppia-Ampere

**v0.2.0-rc1 · Unofficial source release · [BUSL-1.1](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.txt)**

Experimental dual-GPU inference for Qwen4 35B A3B on Ampere SM86. The primary GPU runs the main model path. A second GPU handles selected expert computations in 20 layers during decode. The preset opts in through environment variables.

[Build and run](ampere/README.md) · [中文说明](ampere/README.zh.md) · [Validation](ampere/VALIDATION.md) · [Original upstream README](UPSTREAM.md)

## Tested configuration

Two 16 GiB RTX 3070 Laptop GPUs, dual EPYC 7532, 256 GiB RAM, Linux, CUDA 13.2. Single request, SEAL4 KV, DFlash2. Each row is one clean-build run. Rates are tokens/s.

| Qwen4 GGUF | Chinese decode | Python decode | Input / time to first token |
|---|---:|---:|---:|
| Abliterated UD-IQ4_XS | 137.1 | 310.2 | 4083.1 |
| UD-Q4_K_XL | 117.7 | 264.7 | 3237.9 |

The input rate uses 10,782 prompt tokens. The configured window is 1,048,576 tokens. Full-window reliability, speedup over a single GPU and other GPU configurations remain unverified in this release test.

On UD-Q4_K_XL all 30 matched single/dual response pairs had identical text. Both modes made the same retrieval errors. See [validation limits](ampere/VALIDATION.md).

## Before running

Use the patched executable and separately licensed GGUF and DFlash2 weights. The launcher binds to localhost without authentication. It has no thermal watchdog. Check cooling and available memory first.

Based on [sfumato-ai/seppia v0.8.6](https://github.com/sfumato-ai/seppia/tree/v0.8.6). Independent community work, no upstream endorsement. Review the [license and production use conditions](LICENSE) before deployment. Upstream automation is disabled here.
