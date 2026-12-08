# Design decisions

Choices made without asking, with the reasoning. Newest entries at the bottom.

## Phase 0

- **`src/` layout with an importable `medcf` package.** Scripts insert `src`
  on `sys.path` so they run without installation, and `pyproject.toml` allows
  an editable install. This avoids the old import-time side effects and the
  flat-file name clashes.
- **`_base_` config inheritance.** A model config can name another YAML file;
  it is loaded first and deep-merged. `configs/data.yaml` holds the shared data
  section. Paths in configs are resolved relative to the repository root, not
  the current working directory.
- **Lesion-level splits, stratified by default.** HAM10000 contains multiple
  images per lesion; splitting images would leak. Stratifying lesions by their
  majority class keeps `df` and `vasc` represented in every split. The old
  unstratified split is still available with `--no-stratified`.
- **Class order fixed to alphabetical.** `("akiec", "bcc", "bkl", "df", "mel",
  "nv", "vasc")`. This matches the original `sorted(set(...))` and is stored in
  configs so labels are stable across runs.
- **Augmentation is flips + multiples of 90 degrees only.** Implemented with
  `RandomRightAngleRotation`, `RandomHorizontalFlip` and `RandomVerticalFlip`.
  No colour, brightness, contrast or arbitrary-angle changes: colour and lesion
  shape are diagnostic in dermoscopy.
- **Images live in `[-1, 1]` at a configurable square size (default 64).**
  The classifier is responsible for resizing to ImageNet resolution and
  normalising internally so gradients flow back to the diffusion image.
- **Resized-image cache is in-memory and off by default.** Enabling
  `data.cache: true` stores resized images as `uint8` arrays after first access.
  A disk cache was avoided because JPEG decode at 64x64 is cheap and a disk
  cache adds invalidation complexity.
- **Checkpoints store the resolved config, git commit and dirty flag.** This
  lets evaluation rebuild the exact model from a single file. `torch.load` is
  called with `weights_only=False` because the payload intentionally contains
  Python config data.
- **Smoke runs write under `outputs/smoke/` only.** They never overwrite the
  real split CSVs or main checkpoints. Smoke configs shrink the number of
  timesteps, batches and steps to stay well under two minutes.
- **Phase 0 keeps the baseline `SmallUNet`.** The improved DDPM U-Net is the
  main Phase 2 deliverable, so Phase 0 only migrates the existing architecture
  and fixes the import bug. The docs and repo map explicitly label it as
  temporary.
- **DDIM sampling is already implemented in Phase 0.** It is a small,
  self-contained sampler and is needed for fast smoke sampling; Phase 2 will
  add DDIM inversion and the shared model interface on top of it.
- **Classifier class weights are computed from the training split only.** The
  old hard-coded ResNet weights are gone. Inverse-frequency weighting is
  `N / (C * count_c)`; classes absent from the training split get weight 0.
- **Frozen ResNet BatchNorm is forced to eval mode.** `ResNet18Classifier`
  overrides `train()` so that, when the backbone is frozen, its BatchNorm
  layers keep their running statistics fixed. This fixes the silent
  distribution shift in the old training loop.
- **Evaluation is architecture-agnostic.** `eval_classifier.py` rebuilds the
  model from the checkpoint's config, so the same script works for the CNN and
  ResNet18.
- **Dependencies.** Installed and pinned exactly the allowed set:
  torch, torchvision, diffusers, torchmetrics, lpips, scikit-learn, pyyaml,
  matplotlib, tqdm (plus numpy/Pillow). No extra dependencies were added.
