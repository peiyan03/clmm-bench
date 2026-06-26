# Experiments

Runnable studies that drive the `clmm_bench` framework. These are *entry points*,
not library code — they import the installed package (`pip install -e .`) and
produce console output / results.

```bash
python experiments/run_skeleton.py      # synthetic end-to-end smoke demo
python experiments/run_historical.py    # full-period historical baseline
```

| Script | What |
|--------|------|
| `run_skeleton.py` | Passive vs reset on a shared synthetic GBM path; smoke test of the whole pipeline. |
| `run_historical.py` | Wide passive vs narrow passive vs reset over the fetched ETH/USDC 0.05% history. Accepts `--start` / `--end` windows; regime classification is planned separately. |

Experiments will eventually be parameterised by the YAML specs under `../configs/`
(reproducible runs) and emit tables/plots via `clmm_bench.reporting`.
