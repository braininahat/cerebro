"""Config-driven probe factory: Linear / MLP / KAN / Fourier-KAN variants.

Probes map a feature vector (TRIBE scalp, TRIBE sources, TRIBE latents, or EEG
features) to predicted per-channel aperiodic exponents. Multi-input variants
accept a dict of features from different TRIBE layers.
"""

from __future__ import annotations

from typing import Union

import torch
import torch.nn as nn


def build_probe(
    input_dim: int,
    output_dim: int,
    probe_type: str = "kan",
    hidden_dim: int = 32,
    n_layers: int = 2,
    kan_grid_size: int = 8,
    dropout: float = 0.0,
    proj_dim: int = 32,
    kan_hidden_dim: int = 16,
) -> nn.Module:
    """Build a probe mapping input features → per-channel exponents.

    Args:
        input_dim: feature dimension (e.g., 128 for TRIBE-scalp, 20484 for sources).
        output_dim: number of EEG channels.
        probe_type: "linear" | "mlp" | "kan" | "kan_linear" | "lkl" |
                    "fourier_kan" | "leadfield_reg".
        hidden_dim: width of hidden layers (ignored for linear).
        n_layers: number of linear/KAN layers total (including output).
        kan_grid_size: RBF/Fourier grid size for KAN variants.
        dropout: dropout prob on hidden layers (ignored for linear).
        proj_dim: compression dim for L-K-L sandwich.
        kan_hidden_dim: KAN bottleneck dim for L-K-L sandwich.
    """
    probe_type = probe_type.lower()

    if probe_type == "linear":
        return LinearProbe(input_dim, output_dim)
    if probe_type == "mlp":
        return MLPProbe(input_dim, output_dim, hidden_dim, n_layers, dropout)
    if probe_type == "kan":
        return KANProbe(input_dim, output_dim, hidden_dim, n_layers, kan_grid_size)
    if probe_type == "kan_linear":
        return KANLinearProbe(input_dim, output_dim, hidden_dim, kan_grid_size)
    if probe_type in ("lkl", "linear_kan_linear"):
        return LinearKANLinearProbe(
            input_dim, output_dim, proj_dim, kan_hidden_dim, kan_grid_size,
        )
    if probe_type == "fourier_kan":
        return FourierKANProbe(input_dim, output_dim, hidden_dim, n_layers, kan_grid_size)
    raise ValueError(f"Unknown probe_type: {probe_type}")


class LinearProbe(nn.Module):
    """Single linear layer baseline."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.norm(x))


class MLPProbe(nn.Module):
    """MLP with GELU + optional dropout."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 32,
        n_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.LayerNorm(input_dim)]
        in_d = input_dim
        for _ in range(max(0, n_layers - 1)):
            layers.extend([nn.Linear(in_d, hidden_dim), nn.GELU()])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_d = hidden_dim
        layers.append(nn.Linear(in_d, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class KANProbe(nn.Module):
    """Multi-layer FastKAN (RBF-parameterized edges from forge)."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 32,
        n_layers: int = 2,
        kan_grid_size: int = 8,
    ) -> None:
        super().__init__()
        from forge.layers.kan import FastKANLayer

        dims = [input_dim] + [hidden_dim] * (n_layers - 1) + [output_dim]
        self.layers = nn.ModuleList([
            FastKANLayer(
                dims[i], dims[i + 1],
                num_grids=kan_grid_size,
                use_layernorm=(dims[i] > 1),
            )
            for i in range(len(dims) - 1)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class KANLinearProbe(nn.Module):
    """KAN hidden + linear output head."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 32,
        kan_grid_size: int = 8,
    ) -> None:
        super().__init__()
        from forge.layers.kan import FastKANLayer

        self.kan = FastKANLayer(
            input_dim, hidden_dim,
            num_grids=kan_grid_size, use_layernorm=True,
        )
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.kan(x))


class LinearKANLinearProbe(nn.Module):
    """L-K-L sandwich: compress linearly, learn nonlinear at low-D, expand linearly.

    Designed for high-D inputs (TRIBE vertices ~20k) where direct KAN is expensive.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        proj_dim: int = 32,
        kan_hidden_dim: int = 16,
        kan_grid_size: int = 8,
    ) -> None:
        super().__init__()
        from forge.layers.kan import FastKANLayer

        self.in_norm = nn.LayerNorm(input_dim)
        self.in_proj = nn.Linear(input_dim, proj_dim)
        self.kan1 = FastKANLayer(
            proj_dim, kan_hidden_dim, num_grids=kan_grid_size, use_layernorm=True,
        )
        self.kan2 = FastKANLayer(
            kan_hidden_dim, kan_hidden_dim,
            num_grids=kan_grid_size, use_layernorm=True,
        )
        self.out_proj = nn.Linear(kan_hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.in_proj(self.in_norm(x))
        z = self.kan1(z)
        z = self.kan2(z)
        return self.out_proj(z)


class FourierKANProbe(nn.Module):
    """Fourier-series KAN using NaiveFourierKANLayer from forge."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 32,
        n_layers: int = 2,
        kan_grid_size: int = 8,
    ) -> None:
        super().__init__()
        from forge.layers.kan.fourierkan import NaiveFourierKANLayer

        self.in_norm = nn.LayerNorm(input_dim)
        dims = [input_dim] + [hidden_dim] * (n_layers - 1) + [output_dim]
        self.layers = nn.ModuleList([
            NaiveFourierKANLayer(dims[i], dims[i + 1], gridsize=kan_grid_size)
            for i in range(len(dims) - 1)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.in_norm(x)
        for layer in self.layers:
            z = layer(z)
        return z


class MultiInputProbe(nn.Module):
    """Accepts a dict of feature tensors, LayerNorms + projects each, concatenates, wraps a base probe.

    Usage:
        probe = MultiInputProbe(
            input_dims={"latent_l2": 768, "latent_l6": 768, "scalp": 128},
            per_input_proj=64,
            output_dim=128,
            base_probe_type="lkl",
        )
        x_dict = {"latent_l2": t1, "latent_l6": t2, "scalp": t3}
        out = probe(x_dict)
    """

    def __init__(
        self,
        input_dims: dict[str, int],
        per_input_proj: int,
        output_dim: int,
        base_probe_type: str = "lkl",
        **base_probe_kwargs,
    ) -> None:
        super().__init__()
        self.input_names = list(input_dims.keys())
        self.projectors = nn.ModuleDict({
            name: nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, per_input_proj))
            for name, dim in input_dims.items()
        })
        concat_dim = per_input_proj * len(input_dims)
        self.base = build_probe(
            input_dim=concat_dim,
            output_dim=output_dim,
            probe_type=base_probe_type,
            **base_probe_kwargs,
        )

    def forward(
        self, x_dict: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        parts = [self.projectors[name](x_dict[name]) for name in self.input_names]
        concat = torch.cat(parts, dim=-1)
        return self.base(concat)


class LeadfieldRegularizedProbe(nn.Module):
    """Uses the leadfield as a frozen first-layer prior, learns a trainable residual.

    Input: TRIBE source activations (n_sources,)
    Output: per-channel predictions (n_channels,)

    Physics says: scalp = L @ sources. Here we compute L @ x as a baseline,
    then add a trainable KAN/MLP residual that captures the nonlinear
    BOLD → E/I → aperiodic-exponent transform.
    """

    def __init__(
        self,
        leadfield: torch.Tensor,  # (n_channels, n_sources)
        residual_type: str = "lkl",
        residual_scale: float = 0.1,
        **residual_kwargs,
    ) -> None:
        super().__init__()
        self.register_buffer("leadfield", leadfield)
        n_channels, n_sources = leadfield.shape
        self.residual = build_probe(
            input_dim=n_sources,
            output_dim=n_channels,
            probe_type=residual_type,
            **residual_kwargs,
        )
        self.residual_scale = nn.Parameter(
            torch.tensor(residual_scale), requires_grad=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, n_sources)
        physics = x @ self.leadfield.T  # (batch, n_channels)
        correction = self.residual(x)
        return physics + self.residual_scale * correction


# Type alias for multi-input or single-tensor probes
ProbeInput = Union[torch.Tensor, dict[str, torch.Tensor]]


if __name__ == "__main__":
    # Smoke test
    torch.manual_seed(0)
    dims = {"scalp": 128, "sources": 20484, "latent": 512}
    print(f"{'probe_type':<20} {'in_dim':>8} {'params':>10}")
    print("-" * 42)

    for ptype in ["linear", "mlp", "kan", "kan_linear", "lkl", "fourier_kan"]:
        for input_name, input_dim in dims.items():
            probe = build_probe(
                input_dim=input_dim, output_dim=128,
                probe_type=ptype, hidden_dim=32, n_layers=2,
                kan_grid_size=8, proj_dim=32, kan_hidden_dim=16,
            )
            x = torch.randn(4, input_dim)
            y = probe(x)
            n_params = sum(p.numel() for p in probe.parameters())
            print(f"{ptype:<20} {input_dim:>8} {n_params:>10}  [{input_name}]")

    # MultiInput test
    multi = MultiInputProbe(
        input_dims={"latent_l2": 768, "latent_l6": 768, "scalp": 128},
        per_input_proj=64, output_dim=128, base_probe_type="lkl",
        proj_dim=32, kan_hidden_dim=16, kan_grid_size=8,
    )
    out = multi({
        "latent_l2": torch.randn(4, 768),
        "latent_l6": torch.randn(4, 768),
        "scalp": torch.randn(4, 128),
    })
    n_params = sum(p.numel() for p in multi.parameters())
    print(f"\nMultiInputProbe(3 feats, lkl base): out={tuple(out.shape)} params={n_params}")

    # LeadfieldReg test
    L = torch.randn(128, 20484) * 0.01
    lrp = LeadfieldRegularizedProbe(
        leadfield=L, residual_type="lkl",
        proj_dim=32, kan_hidden_dim=16, kan_grid_size=8,
    )
    out = lrp(torch.randn(4, 20484))
    n_params = sum(p.numel() for p in lrp.parameters())
    print(f"LeadfieldReg: out={tuple(out.shape)} params={n_params}")
