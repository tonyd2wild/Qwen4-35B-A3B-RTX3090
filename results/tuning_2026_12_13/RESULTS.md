# Qwen4-35B-A3B + DFlash2 3090 Experiment Sweep (2026-12-13)

All runs on GPU 2+3 (`:8018`, NVLink `NV4`, `240 W` power limit unchanged). GPU 0+1 (`qwen4-w4a16` `:8017` / `q27shim` `:8012`) untouched throughout.

## Speed & KV Capacity Summary

| Run | KV Tokens | Prose C1 | Code C1 | Prose C1 Greedy | Code C1 Greedy | Prose C4 | Code C4 | TTFT 9K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `00_baseline` | 735,957 | 185.6 (al=2.387) | 329.07 (al=4.278) | 189.65 (al=2.393) | 338.35 (al=4.282) | 466.8 | 742.1 | 0.94s/0.929s |
| `01a_kv_auto` | 454,508 | 185.2 (al=2.292) | 332.6 (al=4.182) | 202.2 (al=2.463) | 348.1 (al=4.227) | 439.7 | 826.3 | 0.922s/0.9s |
| `01b_ple_warm` | 454,508 | 189.9 (al=2.334) | 341.87 (al=4.227) | 197.2 (al=2.39) | 370.05 (al=4.47) | 419.5 | 733.9 | 0.908s/0.907s |
| `01c_draft_tp1` | 454,508 | 196.63 (al=2.467) | 320.83 (al=4.021) | 140.35 (al=2.379) | 225.8 (al=3.977) | 323.1 | 466.2 | 1.047s/0.912s |
| `02a_dflash_w4a16` | 471,482 | 136.1 (al=2.244) | 231.27 (al=3.87) | 137.3 (al=2.251) | 274.35 (al=4.389) | 372.0 | 639.9 | 0.937s/0.917s |
| `02b_dflash_w8a16` | 466,767 | 179.47 (al=2.217) | 326.07 (al=4.093) | 202.0 (al=2.477) | 344.75 (al=4.247) | 425.7 | 801.8 | 0.932s/1.012s |
| `03a_target_lmhead_w8a16` | 472,424 | 184.87 (al=2.203) | 337.03 (al=4.034) | 215.3 (al=2.506) | 392.6 (al=4.622) | 485.0 | 758.3 | 0.92s/0.912s |
| `03b_target_dense_w8a16` | 520,516 | 199.1 (al=2.242) | 378.9 (al=4.279) | 219.05 (al=2.404) | 429.15 (al=4.79) | 456.4 | 875.0 | 0.973s/0.951s |
| `03b_dense_w8a16_kvfp8` | 843,419 | 200.73 (al=2.322) | 343.47 (al=3.99) | 200.25 (al=2.301) | 348.85 (al=4.008) | 379.6 | 615.2 | 1.004s/1.012s |
| `04_marlin_atomic` | 520,516 | 194.37 (al=2.19) | 358.03 (al=4.077) | 222.7 (al=2.465) | 367.85 (al=4.153) | 478.2 | 876.7 | 0.974s/0.952s |
| `03c_target_attn_w4a16` | 553,519 | 217.97 (al=2.325) | 325.3 (al=3.756) | 209.5 (al=2.395) | 357.75 (al=4.27) | 336.0 | 546.6 | 0.955s/0.95s |

## Quality & Logprob Agreement vs Live `:8017`

- **`03a_target_lmhead_w8a16`**: chat=`True`, image=`True`, tool=`True`, overall `top1_agree=0.9785` (`mean_abs_dlogprob=0.0685`), code `top1_agree=1.0`
- **`03b_target_dense_w8a16`**: chat=`True`, image=`True`, tool=`True`, overall `top1_agree=0.965` (`mean_abs_dlogprob=0.0696`), code `top1_agree=0.9948`
- **`03c_target_attn_w4a16`**: chat=`True`, image=`True`, tool=`True`, overall `top1_agree=0.9299` (`mean_abs_dlogprob=0.16`), code `top1_agree=0.9896`
