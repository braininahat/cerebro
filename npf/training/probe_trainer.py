"""LightningModule for training KAN/MLP/Linear probes."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

try:
    import lightning as L
except ImportError:
    import lightning.pytorch as L  # type: ignore

from npf.models.probes import build_probe


class ProbeTrainer(L.LightningModule):
    """Train a probe mapping TRIBE features → per-channel aperiodic exponents."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        probe_type: str = "kan",
        hidden_dim: int = 32,
        n_layers: int = 2,
        kan_grid_size: int = 8,
        dropout: float = 0.0,
        proj_dim: int = 32,
        kan_hidden_dim: int = 16,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        warmup_pct: float = 0.1,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.probe = build_probe(
            input_dim=input_dim,
            output_dim=output_dim,
            probe_type=probe_type,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            kan_grid_size=kan_grid_size,
            dropout=dropout,
            proj_dim=proj_dim,
            kan_hidden_dim=kan_hidden_dim,
        )
        self.loss_fn = nn.MSELoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.probe(x)

    def _step(self, batch: Any, stage: str) -> torch.Tensor:
        x, y = batch
        y_hat = self.probe(x)
        loss = self.loss_fn(y_hat, y)
        with torch.no_grad():
            # Per-channel correlation (approximate via cosine on centered vectors)
            yc = y - y.mean(0, keepdim=True)
            yh = y_hat - y_hat.mean(0, keepdim=True)
            eps = 1e-8
            r_per_channel = (yc * yh).sum(0) / (
                yc.norm(dim=0) * yh.norm(dim=0) + eps
            )
            mean_r = r_per_channel.mean().item()
        bs = x.shape[0]
        self.log(f"{stage}/mse", loss, prog_bar=True, batch_size=bs)
        self.log(f"{stage}/mean_r", mean_r, prog_bar=True, batch_size=bs)
        return loss

    def training_step(self, batch: Any, _: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: Any, _: int) -> None:
        self._step(batch, "val")

    def configure_optimizers(self) -> Any:
        opt = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=self.hparams.lr,
            total_steps=self.trainer.estimated_stepping_batches,
            pct_start=self.hparams.warmup_pct,
            anneal_strategy="cos",
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
