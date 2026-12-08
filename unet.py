
import torch
import torch.nn as nn


class UNet(nn.Module):

    def __init__(self, in_channels=3, time_dim=128):
        super().__init__()

        self.time_embedding = nn.Sequential(
            nn.Linear(1, time_dim),
            nn.ReLU(),
            nn.Linear(time_dim, time_dim)
        )

        self.encoder1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU()
        )

        self.down1 = nn.Conv2d(64, 128, 4, stride=2, padding=1)

        self.encoder2 = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU()
        )

        self.down2 = nn.Conv2d(128, 256, 4, stride=2, padding=1)

        self.bottleneck = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU()
        )

        self.time_projection = nn.Linear(time_dim, 256)

        self.up1 = nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1)

        self.decoder1 = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU()
        )

        self.up2 = nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1)

        self.decoder2 = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU()
        )

        self.output = nn.Conv2d(64, in_channels, 1)

    def forward(self, x, t):

        t = t.float().unsqueeze(1) / 1000
        t = self.time_embedding(t)

        e1 = self.encoder1(x)
        e2 = self.encoder2(self.down1(e1))

        b = self.bottleneck(self.down2(e2))

        time_emb = self.time_projection(t)
        b = b + time_emb[:, :, None, None]

        d1 = self.up1(b)
        d1 = torch.cat([d1, e2], dim=1)
        d1 = self.decoder1(d1)

        d2 = self.up2(d1)
        d2 = torch.cat([d2, e1], dim=1)
        d2 = self.decoder2(d2)

        return self.output(d2)


if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = UNet().to(device)

    sample_images = torch.randn(8, 3, 64, 64).to(device)
    sample_timesteps = torch.randint(0, 1000, (8,)).to(device)

    predicted_noise = model(sample_images, sample_timesteps)

    print("Input shape:", sample_images.shape)
    print("Predicted noise shape:", predicted_noise.shape)
    print("Device:", device)
    print("U-Net is working successfully!")
