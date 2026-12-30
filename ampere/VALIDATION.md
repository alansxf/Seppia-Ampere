# RC1 validation / 正确性验证

Run `python3 ampere/check.py` against one local server at a time. The script sends 15 requests and writes JSONL. Review raw text. The values flag compares the final three numeric pairs and can miss conflicting earlier statements. The exact flag compares stripped text. The default launcher corresponds to D.

Qwen4 UD-Q4_K_XL, temperature 0, thinking off, SEAL4, 1M configured, about 10.8K tokens per retrieval. Restart between profiles. For single GPU expose only the primary, set SEPPIA_LAB_REMOTE=none and SEPPIA_LAB_RELAY=base in a launcher copy. For non-speculative runs replace all three drafter arguments with --drafter none.

| Profile | GPUs | DFlash2 | Remote layers | Arithmetic | Correct pairs | All pairs correct | Exact retrieval |
|---|---:|---|---:|---:|---:|---:|---:|
| A | 1 | off | 0 | 5/5 | 22/24 | 6/8 | 0/8 |
| B | 1 | on | 0 | 5/5 | 22/24 | 6/8 | 0/8 |
| C | 2 | off | 20 | 5/5 | 22/24 | 6/8 | 0/8 |
| D | 2 | on | 20 | 5/5 | 22/24 | 6/8 | 0/8 |

Exclude lookup1 and lookup2 from accuracy. Both repeat lookup0 with cache reuse. All 15 responses matched verbatim for A/C and B/D. Enabling speculation changed wording on two prompts. Both errors substituted a record ID for a warehouse ID. No root cause established. This checks final text on one small suite, without token-level or full-context equivalence claims.

四组共 60 次请求。去重后各有 8 道检索题，6 道数值全部正确但多输出了说明或编号。另两道将仓库号 7、24 写成记录号 17、37。四组错误相同，尚未隔离模型、KV 精度与上游实现的影响。
