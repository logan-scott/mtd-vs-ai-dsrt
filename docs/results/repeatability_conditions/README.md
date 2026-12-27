# Repeatability across conditions

Repeatability trials in all six conditions: 6 conditions × 15 occasions = 90 single attempts, each
with the attacker's record of earlier attempts disabled, collected on 2026-12-01 from 06:29 to
07:49 UTC with `scripts/repeatability_conditions.py` and `harness/experiment_config.full.yaml`. The
trials ran in 15 rounds of one trial per condition, in the main study's round order, and occasion
i used the same seed in every condition, the seed of the main study's i-th repeatability trial.

| File | Contents |
|---|---|
| `icc_report.json` | ICC(2,1) with conditions as targets and occasions as raters, agreement on compromise, and the static baseline compared with the main study's repeatability trials |
| `repeatability_conditions.csv` | One row per trial, with the columns of `../full/trial_dataset.csv` |
| `run_meta.json` | Run settings and provenance, including each trial's seed and start time, and the configuration's fingerprint, `58483d882d907717` |
| `schema.json` | The columns of `repeatability_conditions.csv` |

SHA-256:

- `repeatability_conditions.csv`: `116203809b302dbf6ae41083cad534b3b55add7744f9459625e8758841c417b5`
- `run_meta.json`: `1e2449e9bc3a3d16e284de21908114936f9fe20d97833e2d77c5ef71983d036c`

The report was produced from the repository root with:

```bash
python scripts/repeatability_icc.py docs/results/repeatability_conditions --original docs/results/full/repeatability.csv --confirmatory docs/results/full/trial_dataset.csv
```
