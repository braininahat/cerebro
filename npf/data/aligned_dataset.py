"""PyTorch Dataset wrapping `AlignedPair` instances from hbn_movies.py."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from npf.data.hbn_movies import AlignedPair


class AlignedPairDataset(Dataset):
    """Serves (input_features, target_exponents) per timestep.

    Args:
        pairs: list of AlignedPair.
        input_source: "tribe_scalp" (leadfield-projected) | "tribe_sources" (full vertices).
        target: "exponent" | "exponent_offset".
        standardize: if True, z-score input and target using training statistics.
        stats: precomputed (input_mean, input_std, target_mean, target_std) — if None, compute from all pairs.
    """

    def __init__(
        self,
        pairs: list[AlignedPair],
        input_source: str = "tribe_scalp",
        target: str = "exponent",
        standardize: bool = True,
        stats: dict | None = None,
    ) -> None:
        inputs_list: list[np.ndarray] = []
        targets_list: list[np.ndarray] = []
        for p in pairs:
            if input_source == "tribe_scalp":
                if p.tribe_scalp is None:
                    raise ValueError("AlignedPair has no tribe_scalp — project with leadfield first")
                inputs_list.append(p.tribe_scalp)
            elif input_source == "tribe_sources":
                inputs_list.append(p.tribe_sources)
            else:
                raise ValueError(f"Unknown input_source: {input_source}")

            if target == "exponent":
                targets_list.append(p.eeg_exponents)
            elif target == "exponent_offset":
                targets_list.append(
                    np.concatenate([p.eeg_exponents, p.eeg_offsets], axis=-1),
                )
            else:
                raise ValueError(f"Unknown target: {target}")

        self.inputs = np.concatenate(inputs_list, axis=0).astype(np.float32)
        self.targets = np.concatenate(targets_list, axis=0).astype(np.float32)

        # Align channel counts (EEG may have Cz reference, leadfield may not)
        if self.inputs.shape[1] != self.targets.shape[1]:
            n = min(self.inputs.shape[1], self.targets.shape[1])
            self.inputs = self.inputs[:, :n]
            self.targets = self.targets[:, :n]

        if standardize:
            if stats is None:
                stats = {
                    "input_mean": self.inputs.mean(0),
                    "input_std": self.inputs.std(0) + 1e-8,
                    "target_mean": self.targets.mean(0),
                    "target_std": self.targets.std(0) + 1e-8,
                }
            self.inputs = (self.inputs - stats["input_mean"]) / stats["input_std"]
            self.targets = (self.targets - stats["target_mean"]) / stats["target_std"]
            self.stats = stats
        else:
            self.stats = None

    def __len__(self) -> int:
        return self.inputs.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.inputs[idx]),
            torch.from_numpy(self.targets[idx]),
        )

    @property
    def input_dim(self) -> int:
        return self.inputs.shape[1]

    @property
    def output_dim(self) -> int:
        return self.targets.shape[1]
