# Experiments

One entry per real run. Do not add numbers that did not come from a run.

## Template

```
### <run name>
- Date:
- Command:
- Config:
- Checkpoint:
- Data split / seed:
- Hardware:
- Results:
- Notes:
```

## Runs

No full training runs yet. Smoke runs are recorded below once executed.

### smoke: phase-0 pipeline
- Date: 2026-12-08
- Commands: see the Phase 0 report
- Config: smoke overrides of `configs/classifier_cnn.yaml` and
  `configs/diffusion_a.yaml`
- Checkpoints: `outputs/smoke/classifier_cnn.pt`, `outputs/smoke/diffusion_a.pt`
- Purpose: verify the full data/model/checkpoint/sampling pipeline only. Smoke
  losses are not meaningful model results.
