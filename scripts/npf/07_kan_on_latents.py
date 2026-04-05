"""Train L-K-L probe on TRIBE intermediate latents → EEG aperiodic exponents.

Compares against: (1) linear baseline on leadfield-projected TRIBE preds, (2) L-K-L on
leadfield-projected preds, (3) L-K-L on each latent layer, (4) multi-input L-K-L.

Runs on sub-NDARAC904DMU × FunwithFractals (pipeline validation on N=1).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.utils.data as D

try:
    import lightning as L
except ImportError:
    import lightning.pytorch as L  # type: ignore

from npf.data.aligned_dataset import AlignedPairDataset
from npf.data.hbn_movies import align_subject_movie
from npf.forward_model.leadfield import build_leadfield
from npf.training.probe_trainer import ProbeTrainer

DATA_ROOT = Path("/home/varun/eegdash_cache/ds005505")
TRIBE_CACHE = Path("/mnt/hdd/repos/personal/cerebro/cache/npf/tribe/FunwithFractals.npz")
LATENT_CACHE = Path("/mnt/hdd/repos/personal/cerebro/cache/npf/tribe/FunwithFractals_with_latents.npz")
LEADFIELD_CACHE = Path("/mnt/hdd/repos/personal/cerebro/cache/npf/leadfield.npz")
OUT_DIR = Path("/mnt/hdd/repos/personal/cerebro/cache/npf/phase3b")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_CFG = dict(lr=3e-3, weight_decay=1e-2, max_epochs=200, batch_size=32, seed=42)


def resample_latent_to_grid(latent: np.ndarray, target_n: int) -> np.ndarray:
    """Linearly resample (T_lat, D) → (target_n, D)."""
    T_lat = latent.shape[0]
    if T_lat == target_n:
        return latent
    src_t = np.linspace(0, 1, T_lat)
    dst_t = np.linspace(0, 1, target_n)
    out = np.empty((target_n, latent.shape[1]), dtype=latent.dtype)
    for d in range(latent.shape[1]):
        out[:, d] = np.interp(dst_t, src_t, latent[:, d])
    return out


def temporal_split_pair(pair, n_train: int):
    return (
        type(pair)(
            subject=pair.subject, movie=pair.movie,
            times_sec=pair.times_sec[:n_train],
            eeg_exponents=pair.eeg_exponents[:n_train],
            eeg_offsets=pair.eeg_offsets[:n_train],
            tribe_sources=pair.tribe_sources[:n_train],
            tribe_scalp=pair.tribe_scalp[:n_train] if pair.tribe_scalp is not None else None,
            channel_names=pair.channel_names,
        ),
        type(pair)(
            subject=pair.subject, movie=pair.movie,
            times_sec=pair.times_sec[n_train:],
            eeg_exponents=pair.eeg_exponents[n_train:],
            eeg_offsets=pair.eeg_offsets[n_train:],
            tribe_sources=pair.tribe_sources[n_train:],
            tribe_scalp=pair.tribe_scalp[n_train:] if pair.tribe_scalp is not None else None,
            channel_names=pair.channel_names,
        ),
    )


def build_feature_arrays(pair, latents: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return dict of feature arrays aligned to pair.times_sec (shape (T, D))."""
    T = pair.times_sec.shape[0]
    out = {"tribe_scalp": pair.tribe_scalp}
    for name, lat in latents.items():
        out[name] = resample_latent_to_grid(lat, T)
    return out


def train_and_eval(
    x_train: np.ndarray, y_train: np.ndarray,
    x_val: np.ndarray, y_val: np.ndarray,
    probe_type: str, **probe_kwargs,
) -> dict:
    """Train one probe and return val metrics."""
    # z-score using train stats
    x_mean, x_std = x_train.mean(0), x_train.std(0) + 1e-8
    y_mean, y_std = y_train.mean(0), y_train.std(0) + 1e-8
    x_train_z = (x_train - x_mean) / x_std
    y_train_z = (y_train - y_mean) / y_std
    x_val_z = (x_val - x_mean) / x_std
    y_val_z = (y_val - y_mean) / y_std

    train_ds = D.TensorDataset(torch.from_numpy(x_train_z.astype(np.float32)),
                                torch.from_numpy(y_train_z.astype(np.float32)))
    val_ds = D.TensorDataset(torch.from_numpy(x_val_z.astype(np.float32)),
                              torch.from_numpy(y_val_z.astype(np.float32)))
    train_loader = D.DataLoader(train_ds, batch_size=TRAIN_CFG["batch_size"], shuffle=True)
    val_loader = D.DataLoader(val_ds, batch_size=TRAIN_CFG["batch_size"])

    model = ProbeTrainer(
        input_dim=x_train.shape[1], output_dim=y_train.shape[1],
        probe_type=probe_type, lr=TRAIN_CFG["lr"],
        weight_decay=TRAIN_CFG["weight_decay"],
        **probe_kwargs,
    )

    trainer = L.Trainer(
        max_epochs=TRAIN_CFG["max_epochs"], accelerator="auto", devices=1,
        enable_progress_bar=False, logger=False, enable_checkpointing=False,
        log_every_n_steps=50,
    )
    trainer.fit(model, train_loader, val_loader)

    model.eval()
    with torch.no_grad():
        all_y, all_yhat = [], []
        for xb, yb in val_loader:
            yh = model.probe(xb)
            all_y.append(yb.numpy())
            all_yhat.append(yh.numpy())
        y = np.concatenate(all_y, 0)
        yh = np.concatenate(all_yhat, 0)

    mse = float(((y - yh) ** 2).mean())
    yc = y - y.mean(0); yhc = yh - yh.mean(0)
    r_per_channel = (yc * yhc).sum(0) / (yc.std(0) * yhc.std(0) * y.shape[0] + 1e-8)
    return {
        "val_mse": mse,
        "mean_r": float(np.nanmean(r_per_channel)),
        "mean_abs_r": float(np.nanmean(np.abs(r_per_channel))),
        "n_params": sum(p.numel() for p in model.probe.parameters()),
    }


def main() -> None:
    L.seed_everything(TRAIN_CFG["seed"])

    # Leadfield
    print("Loading leadfield...")
    leadfield, _, _, _ = build_leadfield(
        montage_name="GSN-HydroCel-129", n_channels=128, spacing="ico5",
        cache_path=LEADFIELD_CACHE,
    )

    # Align subject
    subject = "sub-NDARAC904DMU"
    bdf_path = DATA_ROOT / subject / "eeg" / f"{subject}_task-FunwithFractals_eeg.set"
    events_tsv = DATA_ROOT / subject / "eeg" / f"{subject}_task-FunwithFractals_events.tsv"
    print(f"Aligning {subject}...")
    pair = align_subject_movie(
        subject=subject, movie="FunwithFractals",
        bdf_path=bdf_path, events_tsv_path=events_tsv,
        tribe_cache_path=TRIBE_CACHE, leadfield=leadfield,
    )
    n = pair.times_sec.shape[0]
    print(f"  T={n} timepoints, {pair.eeg_exponents.shape[1]} channels")

    # Load latents and resample
    print("Loading latents...")
    ld = np.load(LATENT_CACHE, allow_pickle=True)
    latents = {f"latent_{k}": ld[f"latent_{k}"] for k in ld["layer_indices"]}
    features = build_feature_arrays(pair, latents)
    print(f"  tribe_scalp: {features['tribe_scalp'].shape}")
    for k in latents:
        print(f"  {k}: {features[k].shape}")

    # Targets: EEG exponents
    y = pair.eeg_exponents
    n_ch_eeg = y.shape[1]
    n_ch_scalp = features["tribe_scalp"].shape[1]
    n_ch = min(n_ch_eeg, n_ch_scalp)
    y = y[:, :n_ch]
    features["tribe_scalp"] = features["tribe_scalp"][:, :n_ch]

    # 80/20 temporal split
    n_train = int(n * 0.8)

    # Run probes
    experiments = [
        # (name, feature_key, probe_type, kwargs)
        ("linear_scalp",       "tribe_scalp", "linear", {}),
        ("lkl_scalp",          "tribe_scalp", "lkl",
         {"proj_dim": 32, "kan_hidden_dim": 16, "kan_grid_size": 8}),
        ("linear_latent3",     "latent_3", "linear", {}),
        ("lkl_latent3",        "latent_3", "lkl",
         {"proj_dim": 64, "kan_hidden_dim": 32, "kan_grid_size": 8}),
        ("linear_latent7",     "latent_7", "linear", {}),
        ("lkl_latent7",        "latent_7", "lkl",
         {"proj_dim": 64, "kan_hidden_dim": 32, "kan_grid_size": 8}),
        ("linear_latent11",    "latent_11", "linear", {}),
        ("lkl_latent11",       "latent_11", "lkl",
         {"proj_dim": 64, "kan_hidden_dim": 32, "kan_grid_size": 8}),
        ("linear_latent15",    "latent_15", "linear", {}),
        ("lkl_latent15",       "latent_15", "lkl",
         {"proj_dim": 64, "kan_hidden_dim": 32, "kan_grid_size": 8}),
    ]

    results = []
    for name, feat_key, ptype, kwargs in experiments:
        x = features[feat_key]
        r = train_and_eval(
            x[:n_train], y[:n_train], x[n_train:], y[n_train:],
            probe_type=ptype, **kwargs,
        )
        print(f"  {name:<22} params={r['n_params']:>8}  mse={r['val_mse']:.3f}  "
              f"r={r['mean_r']:+.3f}  |r|={r['mean_abs_r']:.3f}")
        results.append({"name": name, **r})

    # Summary
    print("\n" + "=" * 75)
    print(f"{'probe':<22} {'params':>8} {'val_mse':>10} {'mean_r':>8} {'mean|r|':>10}")
    print("-" * 75)
    for r in sorted(results, key=lambda x: x["mean_abs_r"], reverse=True):
        print(f"{r['name']:<22} {r['n_params']:>8} {r['val_mse']:>10.3f} "
              f"{r['mean_r']:>+8.3f} {r['mean_abs_r']:>10.3f}")


if __name__ == "__main__":
    main()
