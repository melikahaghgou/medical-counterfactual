
import torch
from torchvision.utils import save_image

from unet import UNet


# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Diffusion settings
T = 1000

beta = torch.linspace(0.0001, 0.02, T, device=device)
alpha = 1.0 - beta
alpha_bar = torch.cumprod(alpha, dim=0)

# Previous alpha_bar
alpha_bar_previous = torch.cat([
    torch.ones(1, device=device),
    alpha_bar[:-1]
])

# Posterior variance
posterior_variance = (
    beta * (1.0 - alpha_bar_previous)
    / (1.0 - alpha_bar)
)


# Load trained model
model = UNet().to(device)

model.load_state_dict(
    torch.load(
        "ddpm_unet.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

print("Trained DDPM model loaded successfully!")


# Generate images
num_samples = 4

with torch.no_grad():

    # Start from random noise
    images = torch.randn(
        num_samples, 3, 64, 64, device=device
    )

    # Reverse diffusion
    for t in reversed(range(T)):

        timesteps = torch.full(
            (num_samples,),
            t,
            device=device,
            dtype=torch.long
        )

        predicted_noise = model(images, timesteps)

        alpha_t = alpha[t]
        beta_t = beta[t]
        alpha_bar_t = alpha_bar[t]

        # Calculate predicted mean
        predicted_mean = (
            1.0 / torch.sqrt(alpha_t)
        ) * (
            images
            - (beta_t / torch.sqrt(1.0 - alpha_bar_t))
            * predicted_noise
        )

        # Add posterior noise
        if t > 0:
            noise = torch.randn_like(images)

            images = (
                predicted_mean
                + torch.sqrt(posterior_variance[t]) * noise
            )
        else:
            images = predicted_mean

        if t % 100 == 0:
            print(f"Reverse diffusion step: {t}")


# Save generated images
save_image(
    images,
    "generated_samples_corrected.png",
    normalize=True,
    value_range=(-1, 1),
    nrow=2
)

print("\nReverse diffusion completed!")
print("Generated images saved successfully!")
