# Medical counterfactual explanations

Diffusion-based counterfactual explanations for skin-lesion classification on
HAM10000. Two independent diffusion models generate counterfactuals for a
fixed, frozen classifier; agreement between them is used to separate
classifier-driven changes from generator bias.

This repository is being built phase by phase. Phase 0 provides the package
skeleton, data pipeline, utilities, baseline models and smoke tests.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Place the HAM10000 data under `data/HAM10000/`:

```
data/HAM10000/raw/HAM10000_metadata.csv
data/HAM10000/raw/images/ISIC_*.jpg
```

The `data/`, `checkpoints/` and `outputs/` directories are gitignored.

## Data splits

Splits are lesion-level (never image-level). The default is class-stratified so
rare classes appear in every split.

```bash
python scripts/split_dataset.py --stratified
```

This writes `train.csv`, `validation.csv` and `test.csv` under
`data/HAM10000/` and prints per-class counts plus lesion-overlap checks.

## Classifiers

```bash
# small CNN
python scripts/train_classifier.py --config configs/classifier_cnn.yaml
python scripts/eval_classifier.py --checkpoint checkpoints/classifier_cnn.pt

# ResNet18 fine-tuned end to end (lower backbone learning rate)
python scripts/train_classifier.py --config configs/classifier_resnet.yaml
python scripts/eval_classifier.py --checkpoint checkpoints/classifier_resnet.pt
```

Class weights are computed from the training split. Checkpoints store the
resolved config, git commit and dirty flag.

## Diffusion model A

```bash
python scripts/train_diffusion.py --config configs/diffusion_a.yaml
python scripts/sample.py --checkpoint checkpoints/diffusion_a.pt --steps 50
```

## Smoke tests (each under two minutes)

```bash
python scripts/split_dataset.py --smoke
python scripts/train_classifier.py --config configs/classifier_cnn.yaml --smoke
python scripts/eval_classifier.py --checkpoint outputs/smoke/classifier_cnn.pt --smoke
python scripts/train_diffusion.py --config configs/diffusion_a.yaml --smoke
python scripts/sample.py --checkpoint outputs/smoke/diffusion_a.pt --smoke
```

Smoke runs write only under `outputs/smoke/`.

## Layout

- `src/medcf/` -- importable package (`data`, `diffusion`, `classifiers`,
  `counterfactuals`, `analysis`, `utils`).
- `scripts/` -- thin command-line entry points.
- `configs/` -- YAML configs with optional `_base_` inheritance.
- `docs/` -- methods, experiment log and design decisions.
