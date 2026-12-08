# Methods

This file explains every implemented method, with the key equations and a
pointer to the function that implements it. It is written to be read as a
tutorial and to be usable when explaining the project to a supervisor.

Status: Phase 0. The forward process, noise schedules, epsilon-prediction
objective, DDPM sampling and DDIM sampling are implemented. Sections marked
**Phase 2** / **Phase 3** are added when those phases are implemented; they are
listed here so the structure is clear and nothing is claimed before it exists.

Notation: `x_0` is a clean image, `x_t` its noisy version at step `t`,
`epsilon` is Gaussian noise, `T` is the number of diffusion steps,
`alpha_t = 1 - beta_t`, and `alpha_bar_t = prod_{s=1..t} alpha_s`.

## 1. Forward diffusion process

The forward process gradually destroys the image by adding Gaussian noise:

```
q(x_t | x_{t-1}) = N(x_t; sqrt(alpha_t) x_{t-1}, beta_t I)
```

Because the composition of Gaussian transitions is Gaussian, we can jump
directly from `x_0` to any `x_t` in closed form:

```
q(x_t | x_0) = N(x_t; sqrt(alpha_bar_t) x_0, (1 - alpha_bar_t) I)
x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) epsilon,   epsilon ~ N(0, I)
```

Implementation: `medcf.diffusion.schedules.DiffusionSchedule.q_sample`
(`src/medcf/diffusion/schedules.py`). It gathers the coefficients at the
requested timesteps and broadcasts them over the image tensor.

## 2. Noise schedules

The schedule fixes the sequence `beta_1 ... beta_T`, and therefore
`alpha_bar_t`.

- **Linear**: `beta_t` is linearly interpolated from `linear_start` (default
  `1e-4`) to `linear_end` (default `0.02`). This is the original DDPM schedule
  (Ho et al., 2020).
- **Cosine**: from Nichol & Dhariwal (2021). With
  `f(t) = cos(((t/T) + s) / (1 + s) * pi/2)^2` and `s = 0.008`, we set
  `alpha_bar_t = f(t) / f(0)` and recover `beta_t = 1 - alpha_bar_t /
  alpha_bar_{t-1}`. The cosine schedule destroys information more gently and
  often trains better at small resolutions.

Implementation: `medcf.diffusion.schedules.make_betas` and
`DiffusionSchedule.build`. All derived quantities (`sqrt(alpha_bar_t)`,
posterior variance, posterior mean coefficients) are pre-computed once in
`DiffusionSchedule.build`.

## 3. Reverse process and the epsilon-prediction loss

The true reverse distribution `q(x_{t-1} | x_t)` is intractable, so we learn a
model `p_theta(x_{t-1} | x_t)` to approximate it. DDPM (Ho et al., 2020)
parameterises the model through the noise it predicts:

```
epsilon_theta(x_t, t) ~ predicted epsilon
mu_theta(x_t, t) = 1/sqrt(alpha_t) * (x_t - beta_t / sqrt(1 - alpha_bar_t) * epsilon_theta(x_t, t))
```

Training minimises a simple, reweighted variational bound which reduces to a
mean-squared error between the true and predicted noise:

```
L = E_{x_0, t, epsilon} [ || epsilon - epsilon_theta(x_t, t) ||^2 ]
```

where `t` is uniform in `{1, ..., T}` and `x_t` is sampled with the closed form
above.

Implementation: `medcf.diffusion.model.DDPM.training_loss`. The model receives
`x_0`, samples `t` and `epsilon`, forms `x_t` with
`DiffusionSchedule.q_sample`, predicts noise with `DDPM.predict_eps`, and
returns the MSE.

## 4. Recovering the clean image from a noise prediction

Given `x_t` and a predicted noise, the implied clean image is

```
x0_hat = (x_t - sqrt(1 - alpha_bar_t) * epsilon_theta(x_t, t)) / sqrt(alpha_bar_t)
```

This is central for counterfactual guidance, because the classifier was trained
on clean images and should be evaluated on `x0_hat`, not on the noisy `x_t`.

Implementation: `DiffusionSchedule.predict_x0_from_eps` and its inverse
`DiffusionSchedule.predict_eps_from_x0`.

## 5. Ancestral DDPM sampling

Starting from `x_T ~ N(0, I)`, we iterate backwards. At each step we predict
`epsilon`, compute `x0_hat`, form the posterior mean

```
mu_tilde_t = c_1(t) * x0_hat + c_2(t) * x_t
c_1(t) = beta_t * sqrt(alpha_bar_{t-1}) / (1 - alpha_bar_t)
c_2(t) = (1 - alpha_bar_{t-1}) * sqrt(alpha_t) / (1 - alpha_bar_t)
```

and add posterior noise with variance

```
sigma_t^2 = beta_t * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)
```

except at `t = 1` where the mean is returned.

Implementation: `medcf.diffusion.samplers.ddpm_sample`;
posterior coefficients in `DiffusionSchedule.build` and
`DiffusionSchedule.posterior_mean`.

## 6. DDIM sampling

DDIM (Song et al., 2021) generalises the reverse process to a non-Markovian
one, allowing far fewer steps. With a subsequence of timesteps `tau_1 > ... >
tau_S`, the update is

```
x0_hat = (x_t - sqrt(1 - alpha_bar_t) * epsilon_theta(x_t, t)) / sqrt(alpha_bar_t)
sigma_t = eta * sqrt((1 - alpha_bar_prev) / (1 - alpha_bar_t) * (1 - alpha_bar_t / alpha_bar_prev))
x_prev = sqrt(alpha_bar_prev) * x0_hat
       + sqrt(1 - alpha_bar_prev - sigma_t^2) * epsilon_theta(x_t, t)
       + sigma_t * epsilon
```

`eta = 0` gives deterministic DDIM; `eta = 1` recovers ancestral sampling.

Implementation: `medcf.diffusion.samplers.ddim_sample`. The timestep
subsequence is built with `torch.linspace(t_start, 0, num_steps)`.

## 7. Model A architecture

**Phase 0** uses `medcf.diffusion.unet.SmallUNet`, a small convolutional U-Net
with a time embedding injected only at the bottleneck. It is intentionally
temporary and only keeps the pipeline runnable.

**Phase 2** replaces it with a DDPM/improved-DDPM U-Net: sinusoidal timestep
embedding with an MLP, residual blocks with GroupNorm and SiLU, timestep and
class embeddings injected into every residual block, self-attention at the
lowest resolutions, dropout, and configurable channel multipliers.

## 8. DDIM inversion (Phase 2)

Inversion maps a real image back to a noisy latent by running the deterministic
DDIM update in the *forward* direction, using the model's predicted noise at
each step. It gives a latent that the counterfactual procedure can denoise
while preserving the original image structure. Will be implemented in
`medcf.diffusion.samplers` and exposed through the shared model interface.

## 9. Classifier-free guidance (Phase 2)

The class-conditional model is trained with label dropout so it can also run
unconditionally. At sampling time the noise prediction is extrapolated away
from the unconditional prediction:

```
epsilon_guided = epsilon_uncond + w * (epsilon_cond - epsilon_uncond)
```

with guidance scale `w`. The baseline counterfactual method in Phase 3 uses
this to steer toward the target class without classifier gradients.

## 10. Classifier guidance on x0_hat / DiME-style counterfactuals (Phase 3)

The main counterfactual method noises the input to an intermediate step `t0`
(forward noising or DDIM inversion), then denoises while guiding the sample
with the gradient of the target-class log-probability computed on the predicted
clean image `x0_hat`, plus a proximity penalty to the original:

```
L = -log p_classifier(y = target | x0_hat) + lambda * || x0_hat - x_original ||_1
```

The gradient of `L` with respect to `x_t` is used to modify the denoising
update. This keeps the classifier in its training regime (clean images) and
keeps the change minimal. Will be implemented in
`medcf.counterfactuals`.

## 11. Agreement and reliability metrics (Phase 4)

Planned metrics: per-pixel mean/variance of difference maps across seeds within
a model; correlation and IoU between the two models' thresholded difference
maps; consensus vs model-specific change regions; region-transplant validation
(how far the classifier moves toward the target when only a region is
transplanted); a model-randomisation sanity check; and a combined reliability
score. Will be implemented in `medcf.analysis`.
