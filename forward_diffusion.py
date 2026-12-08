
import torch
import matplotlib.pyplot as plt

from load_dataset import dataloader


# Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Get a batch of real images
images, labels = next(iter(dataloader))
images = images.to(device)


# Define diffusion parameters
T = 1000

beta = torch.linspace(0.0001, 0.02, T, device=device)
alpha = 1.0 - beta
alpha_bar = torch.cumprod(alpha, dim=0)


# Forward diffusion function
def add_noise(images, timesteps):

    noise = torch.randn_like(images)

    alpha_bar_t = alpha_bar[timesteps]

    alpha_bar_t = alpha_bar_t.view(-1, 1, 1, 1)

    noisy_images = (
        torch.sqrt(alpha_bar_t) * images
        +
        torch.sqrt(1.0 - alpha_bar_t) * noise
    )

    return noisy_images, noise


# Select different timesteps
timesteps = torch.tensor(
    [0, 100, 300, 600, 999, 999, 600, 300],
    device=device
)

# Add noise
noisy_images, noise = add_noise(images, timesteps)


# Display results
print("Original images shape:", images.shape)
print("Noisy images shape:", noisy_images.shape)
print("Noise shape:", noise.shape)

print("Device:", device)
print("Timesteps:", timesteps.tolist())

print("\nForward diffusion completed successfully!")


# Visualize original and noisy images
fig, axes = plt.subplots(2, 4, figsize=(12, 6))

for i in range(8):

    image = noisy_images[i].detach().cpu()
    image = (image.clamp(-1, 1) + 1) / 2

    axes[i // 4, i % 4].imshow(image.permute(1, 2, 0))
    axes[i // 4, i % 4].set_title(f"t = {timesteps[i].item()}")
    axes[i // 4, i % 4].axis("off")

plt.tight_layout()
plt.show()
