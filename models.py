"""Arquitecturas de inferencia para los CVAE V3 (glandular) y V4 (palpebral).

Las jerarquías y nombres de los módulos registrados en state_dict se conservan
respecto a los cuadernos de entrenamiento para poder cargar sus checkpoints.
"""

from __future__ import annotations

import torch
from torch import nn


class PosteriorEncoder(nn.Module):
    """Encoder q(z | X, Mref), compartido por V3 y V4."""

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = int(latent_dim)

        self.conv_blocks = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d((4, 8))
        self.fc = nn.Sequential(
            nn.Linear(256 * 4 * 8, 512),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc_mu = nn.Linear(512, self.latent_dim)
        self.fc_logvar = nn.Linear(512, self.latent_dim)

    def forward(self, X: torch.Tensor, Mref: torch.Tensor):
        if X.ndim != 4 or Mref.ndim != 4:
            raise ValueError("X y Mref deben tener forma [B, 1, H, W].")
        if X.shape != Mref.shape:
            raise ValueError(
                f"Dimensiones incompatibles: X={tuple(X.shape)}, "
                f"Mref={tuple(Mref.shape)}."
            )

        entrada = torch.cat([X, Mref], dim=1)
        caracteristicas = self.conv_blocks(entrada)
        caracteristicas = self.pool(caracteristicas)
        caracteristicas = torch.flatten(caracteristicas, start_dim=1)
        caracteristicas = self.fc(caracteristicas)
        return self.fc_mu(caracteristicas), self.fc_logvar(caracteristicas)


class GlandularPrior(nn.Module):
    """Prior p(z | X) del modelo V3 glandular."""

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = int(latent_dim)

        self.conv_blocks = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d((4, 8))
        self.fc = nn.Sequential(
            nn.Linear(256 * 4 * 8, 512),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc_mu = nn.Linear(512, self.latent_dim)
        self.fc_logvar = nn.Linear(512, self.latent_dim)

    def forward(self, X: torch.Tensor):
        caracteristicas = self.conv_blocks(X)
        caracteristicas = self.pool(caracteristicas)
        caracteristicas = torch.flatten(caracteristicas, start_dim=1)
        caracteristicas = self.fc(caracteristicas)
        return self.fc_mu(caracteristicas), self.fc_logvar(caracteristicas)


class PalpebralPrior(nn.Module):
    """Prior p(z | X) del modelo V4 palpebral."""

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = int(latent_dim)

        # En V4 el prior termina después de las cuatro convoluciones de reducción.
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d((4, 8))
        self.fc = nn.Sequential(
            nn.Linear(256 * 4 * 8, 512),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc_mu = nn.Linear(512, self.latent_dim)
        self.fc_logvar = nn.Linear(512, self.latent_dim)

    def forward(self, X: torch.Tensor):
        caracteristicas = self.conv_blocks(X)
        caracteristicas = self.pool(caracteristicas)
        caracteristicas = torch.flatten(caracteristicas, start_dim=1)
        caracteristicas = self.fc(caracteristicas)
        return self.fc_mu(caracteristicas), self.fc_logvar(caracteristicas)


class ConditionalDecoder(nn.Module):
    """Decoder condicionado compartido por las dos versiones."""

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = int(latent_dim)

        self.condition_encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.latent_projection = nn.Sequential(
            nn.Linear(self.latent_dim, 256),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.refinement = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, X: torch.Tensor, z: torch.Tensor):
        caracteristicas_X = self.condition_encoder(X)

        caracteristicas_z = self.latent_projection(z)
        caracteristicas_z = caracteristicas_z[:, :, None, None]
        caracteristicas_z = caracteristicas_z.expand(
            -1,
            -1,
            caracteristicas_X.shape[2],
            caracteristicas_X.shape[3],
        )

        caracteristicas = torch.cat(
            [caracteristicas_X, caracteristicas_z],
            dim=1,
        )
        caracteristicas = self.fusion(caracteristicas)
        caracteristicas = self.refinement(caracteristicas)
        return self.decoder(caracteristicas)


class GlandularCVAE(nn.Module):
    """CVAE V3, conservando los nombres originales de sus submódulos."""

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.encoder = PosteriorEncoder(latent_dim=self.latent_dim)
        self.prior = GlandularPrior(latent_dim=self.latent_dim)
        self.decoder = ConditionalDecoder(latent_dim=self.latent_dim)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    @torch.no_grad()
    def generate(self, X: torch.Tensor, deterministic: bool = False):
        mu_p, logvar_p = self.prior(X)
        z = mu_p if deterministic else self.reparameterize(mu_p, logvar_p)
        Mgen = self.decoder(X, z)
        # La salida conserva la estructura del cuaderno V3.
        return Mgen, z, mu_p, logvar_p


class PalpebralCVAE(nn.Module):
    """CVAE V4, conservando los nombres originales de sus submódulos."""

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.encoder_posterior = PosteriorEncoder(latent_dim=self.latent_dim)
        self.prior_condicionado = PalpebralPrior(latent_dim=self.latent_dim)
        self.decoder_condicionado = ConditionalDecoder(latent_dim=self.latent_dim)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    @torch.no_grad()
    def generate(self, X: torch.Tensor, deterministic: bool = False):
        mu_p, logvar_p = self.prior_condicionado(X)
        z = mu_p if deterministic else self.reparameterize(mu_p, logvar_p)
        Mgen = self.decoder_condicionado(X, z)
        # La salida conserva la estructura del cuaderno V4.
        return {
            "Mgen": Mgen,
            "z": z,
            "mu_p": mu_p,
            "logvar_p": logvar_p,
        }
