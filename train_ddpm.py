
import torch
import torch.nn as nn
import torch.optim as optim

from load_dataset import train_loader, validation_loader
from unet import UNet


# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Diffusion settings
T = 1000

beta = torch.linspace(0.0001, 0.02, T, device=device)
alpha = 1.0 - beta
alpha_bar = torch.cumprod(alpha, dim=0)


# Add noise to images
def add_noise(images, timesteps):
    noise = torch.randn_like(images)

    alpha_bar_t = alpha_bar[timesteps]
    alpha_bar_t = alpha_bar_t.view(-1, 1, 1, 1)

    noisy_images = (
        torch.sqrt(alpha_bar_t) * images
        + torch.sqrt(1.0 - alpha_bar_t) * noise
    )

    return noisy_images, noise


# Model
model = UNet().to(device)

optimizer = optim.Adam(model.parameters(), lr=0.0001)
loss_function = nn.MSELoss()


# Training settings
epochs = 5
best_val_loss = float("inf")


# Training loop
for epoch in range(epochs):

    model.train()
    train_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)

        timesteps = torch.randint(
            0, T, (images.shape[0],), device=device
        )

        noisy_images, noise = add_noise(images, timesteps)

        predicted_noise = model(noisy_images, timesteps)

        loss = loss_function(predicted_noise, noise)

        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)


    # Validation
    model.eval()
    val_loss = 0.0

    with torch.no_grad():

        for images, labels in validation_loader:

            images = images.to(device)

            timesteps = torch.randint(
                0, T, (images.shape[0],), device=device
            )

            noisy_images, noise = add_noise(images, timesteps)

            predicted_noise = model(noisy_images, timesteps)

            loss = loss_function(predicted_noise, noise)

            val_loss += loss.item()

    val_loss /= len(validation_loader)


    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Train Loss: {train_loss:.6f} "
        f"Validation Loss: {val_loss:.6f}"
    )


    # Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            "ddpm_unet.pth"
        )

        print("Best model saved!")


print("\nDDPM training completed!")
print("Best validation loss:", best_val_loss)
