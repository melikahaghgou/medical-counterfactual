# AGENTS.md

Context for future sessions working on this repository. Read this first, then
`docs/decisions.md` and the phase report at the bottom of the conversation.

## Research goal

Generative models are used to explain a diagnostic classifier with
counterfactual explanations: "what minimal change to this image makes the
classifier predict class B instead of A?" The generator has its own biases, so
part of what changes in a counterfactual comes from the generator, not from the
classifier's decision.

For one medical image and one fixed, frozen classifier we generate several
counterfactuals with **two independent generative models** (several seeds each),
then analyse agreement and disagreement between them and validate the image
changes to estimate how trustworthy each explanation is. The goal is to
separate changes that drive the classifier's decision from changes caused by
generator bias, with uncertainty quantification. The focus is diffusion models.

Dataset: HAM10000, 7 classes (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`).

## Hardware

- GPU: NVIDIA GeForce RTX 3050 Laptop, **6 GB VRAM**.
- RAM: 11 GB. CPU cores: 22.
- Everything must fit on this machine. Prefer 64x64 images; 128x128 is an
  option but may require smaller batches. Use mixed precision and gradient
  checkpointing where needed.
- Every training/generation script must support `--smoke`: a few batches and
  steps that exercise the full pipeline end to end in **under 2 minutes**.

## Conventions

- Python 3.12, `src/` layout, package name `medcf`.
- Type hints and docstrings on public functions. Readable code over clever code.
- No work at import time: importing a module must not read data or print.
- All randomness goes through `medcf.utils.seed.seed_everything`.
- Configs are YAML in `configs/`; `_base_` inheritance is supported.
- Checkpoints store the resolved config, git commit and git-dirty flag. Use
  `medcf.utils.checkpoint.save_checkpoint` / `load_checkpoint`.
- Training augmentation is limited to horizontal/vertical flips and 90 degree
  rotations. Never add colour jitter: colour is diagnostic in dermoscopy.
- Splits are **lesion-level** to avoid leakage. Prefer class-stratified splits.
- Images are passed around in diffusion space: `float32`, `[-1, 1]`, square,
  configurable size (default 64). Classifier `forward()` does any resizing and
  ImageNet normalisation internally so guidance can backpropagate.
- Never commit data, checkpoints or outputs. `data/`, `checkpoints/`,
  `outputs/` are gitignored.
- Do not invent results. Every number in `docs/` must come from a real run.
- Ask before adding dependencies beyond: torch, torchvision, diffusers,
  torchmetrics, lpips, scikit-learn, pyyaml, matplotlib, tqdm.
- Work phase by phase: run smoke tests, commit locally (never push), stop and
  report.

## Repository map

```
AGENTS.md                     this file
README.md                     setup and run commands
requirements.txt              pinned direct dependencies
pyproject.toml                packaging (src layout)
configs/
  data.yaml                   shared data section (_base_ for other configs)
  classifier_cnn.yaml         small-CNN classifier run
  classifier_resnet.yaml      ResNet18 classifier run
  diffusion_a.yaml            model A (pixel-space DDPM) run
docs/
  methods.md                  equations + function pointers for every method
  experiments.md              one entry per real run
  decisions.md                design choices made without asking
scripts/
  split_dataset.py            lesion-level (optionally stratified) splits
  train_classifier.py         generic classifier training
  eval_classifier.py          generic classifier evaluation
  train_diffusion.py          DDPM training (step based, resumable)
  sample.py                   DDIM sampling + image grid
  generate_counterfactuals.py phase 3
  analyze.py                  phase 4
src/medcf/
  data.py                     splits, dataset, augmentation, loaders, counts
  paths.py                    repository-root-relative paths
  utils/                      seed, config, git, checkpoint
  diffusion/
    schedules.py              linear/cosine betas, q(x_t|x_0), x0<->eps
    unet.py                   baseline U-Net (phase 0), replaced in phase 2
    model.py                  epsilon-prediction DDPM wrapper
    samplers.py               ancestral DDPM and DDIM sampling
    factory.py                build a diffusion model from config
  classifiers/
    cnn.py                    small CNN
    resnet.py                 ResNet18 with in-forward resize/normalisation
    training.py               class weights, optimizer/param groups
  counterfactuals/            phase 3
  analysis/                   phase 4
outputs/                      generated artifacts (gitignored)
checkpoints/                  model checkpoints (gitignored)
```

## Common commands

```bash
# environment
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps

# data splits (stratified lesion-level by default)
python scripts/split_dataset.py --stratified

# smoke tests (each < 2 minutes)
python scripts/split_dataset.py --smoke
python scripts/train_classifier.py --config configs/classifier_cnn.yaml --smoke
python scripts/eval_classifier.py --checkpoint outputs/smoke/classifier_cnn.pt --smoke
python scripts/train_diffusion.py --config configs/diffusion_a.yaml --smoke
python scripts/sample.py --checkpoint outputs/smoke/diffusion_a.pt --smoke
```
