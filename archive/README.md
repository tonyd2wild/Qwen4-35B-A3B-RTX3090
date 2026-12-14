# Legacy Archive (Pre–Dec 13, 2026)

This folder preserves historical benchmarks, raw result logs, and older scripts from the initial `W4A16-FP8PLE` + `MTP=1` / early `DFlash2` bring-up so the main repository stays focused on the current recommended **W8A16-Dense + DFlash2** workflow.

## Contents

- [`DETAILS.md`](DETAILS.md) — Full historical Tier 1–5 writeups, 2026-12-05 custom all-reduce & `4096`-token batch budget notes, needle-in-a-haystack memory traces, and base checkpoint rebuild guide.
- [`bench/`](bench/) — Legacy benchmark and verification scripts:
  - [`ab_spec.py`](bench/ab_spec.py) — Earlier prose/code speculative decoding benchmark (replaced by [`bench/bench_3090.py`](../bench/bench_3090.py)).
  - [`needle.py`](bench/needle.py) — Long-context needle-in-a-haystack recall script.
  - [`nll_ref.py`](bench/nll_ref.py) — Per-token NLL reference recorder and comparator.
  - *Note:* If running `ab_spec.py` or `nll_ref.py` from the repo root, pass `PYTHONPATH=bench` so they can import `bench/texts.py`.
- [`quant/`](quant/) — [`check_expert_layout.py`](quant/check_expert_layout.py) (one-time verification script confirming fused `gate_up_proj` split against `Qwen/Qwen4-35B-A3B-FP8`).
- [`results/`](results/) — Historical JSON logs, CSV memory traces, `nvidia-smi dmon` captures, and `kv_pools.md` referenced by [`DETAILS.md`](DETAILS.md).
