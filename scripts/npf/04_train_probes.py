"""Train Linear/MLP/KAN probes on aligned TRIBE ↔ EEG data.

Runs a mini grid on sub-NDARAC904DMU × FunwithFractals. With only 160 timepoints
from 1 subject, this is a pipeline validation — expect heavy overfitting and
noisy validation metrics. Real grid search needs multi-subject data.

80/20 temporal split: first 80% for train, last 20% for val.
Compares Linear, MLP, KAN, KAN-Linear probes at matched parameter counts.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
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
LEADFIELD_CACHE = Path("/mnt/hdd/repos/personal/cerebro/cache/npf/leadfield.npz")
OUT_DIR = Path("/mnt/hdd/repos/personal/cerebro/cache/npf/phase3")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROBE_CONFIGS = [
    # name, type, hidden, layers, grid
    ("Linear",      "linear",     0,  1, 0),
    ("MLP-h32-L2",  "mlp",        32, 2, 0),
    ("MLP-h64-L3",  "mlp",        64, 3, 0),
    ("KAN-h16-L2",  "kan",        16, 2, 8),
    ("KAN-h32-L2",  "kan",        32, 2, 8),
    ("KANLin-h32",  "kan_linear", 32, 0, 8),
]

TRAIN_CFG = dict(
    lr=3e-3,
    weight_decay=1e-2,
    max_epochs=200,
    batch_size=32,
    seed=42,
)


def main() -> None:
    L.seed_everything(TRAIN_CFG["seed"])

    # 1. Build leadfield (cached)
    print("Loading leadfield...")
    leadfield, src, _, _ = build_leadfield(
        montage_name="GSN-HydroCel-129", n_channels=128,
        spacing="ico5", cache_path=LEADFIELD_CACHE,
    )
    print(f"  leadfield: {leadfield.shape}")

    # 2. Align sub-NDARAC904DMU × FunwithFractals
    subject = "sub-NDARAC904DMU"
    bdf_path = DATA_ROOT / subject / "eeg" / f"{subject}_task-FunwithFractals_eeg.set"
    events_tsv = DATA_ROOT / subject / "eeg" / f"{subject}_task-FunwithFractals_events.tsv"
    print(f"Aligning {subject} × FunwithFractals...")
    pair = align_subject_movie(
        subject=subject, movie="FunwithFractals",
        bdf_path=bdf_path, events_tsv_path=events_tsv,
        tribe_cache_path=TRIBE_CACHE, leadfield=leadfield,
    )
    n = pair.times_sec.shape[0]
    print(f"  aligned {n} timepoints")

    # 3. Temporal 80/20 split
    n_train = int(n * 0.8)
    train_pair = type(pair)(
        subject=pair.subject, movie=pair.movie,
        times_sec=pair.times_sec[:n_train],
        eeg_exponents=pair.eeg_exponents[:n_train],
        eeg_offsets=pair.eeg_offsets[:n_train],
        tribe_sources=pair.tribe_sources[:n_train],
        tribe_scalp=pair.tribe_scalp[:n_train],
        channel_names=pair.channel_names,
    )
    val_pair = type(pair)(
        subject=pair.subject, movie=pair.movie,
        times_sec=pair.times_sec[n_train:],
        eeg_exponents=pair.eeg_exponents[n_train:],
        eeg_offsets=pair.eeg_offsets[n_train:],
        tribe_sources=pair.tribe_sources[n_train:],
        tribe_scalp=pair.tribe_scalp[n_train:],
        channel_names=pair.channel_names,
    )

    train_ds = AlignedPairDataset([train_pair], input_source="tribe_scalp", target="exponent")
    val_ds = AlignedPairDataset(
        [val_pair], input_source="tribe_scalp", target="exponent",
        stats=train_ds.stats,  # apply train standardization
    )
    print(f"  train: {len(train_ds)} samples, val: {len(val_ds)} samples")
    print(f"  input_dim={train_ds.input_dim}, output_dim={train_ds.output_dim}")

    # 4. Train each probe
    results: dict[str, dict] = {}
    for name, ptype, hidden, layers, grid in PROBE_CONFIGS:
        print(f"\n=== {name} ===")
        trainer_model = ProbeTrainer(
            input_dim=train_ds.input_dim,
            output_dim=train_ds.output_dim,
            probe_type=ptype,
            hidden_dim=hidden,
            n_layers=layers,
            kan_grid_size=grid,
            lr=TRAIN_CFG["lr"],
            weight_decay=TRAIN_CFG["weight_decay"],
        )
        n_params = sum(p.numel() for p in trainer_model.probe.parameters())
        print(f"  params: {n_params}")

        train_loader = D.DataLoader(
            train_ds, batch_size=TRAIN_CFG["batch_size"], shuffle=True,
        )
        val_loader = D.DataLoader(val_ds, batch_size=TRAIN_CFG["batch_size"])

        trainer = L.Trainer(
            max_epochs=TRAIN_CFG["max_epochs"],
            accelerator="auto",
            devices=1,
            enable_progress_bar=False,
            logger=False,
            enable_checkpointing=False,
            log_every_n_steps=5,
        )
        trainer.fit(trainer_model, train_loader, val_loader)

        # Final val metrics
        trainer_model.eval()
        with torch.no_grad():
            all_y, all_yhat = [], []
            for xb, yb in val_loader:
                y_hat = trainer_model.probe(xb)
                all_y.append(yb.numpy())
                all_yhat.append(y_hat.numpy())
            y = np.concatenate(all_y, 0)
            yhat = np.concatenate(all_yhat, 0)

        val_mse = float(((y - yhat) ** 2).mean())
        # Channel-wise Pearson r
        yc = y - y.mean(0)
        yhc = yhat - yhat.mean(0)
        r_per_channel = (yc * yhc).sum(0) / (yc.std(0) * yhc.std(0) * y.shape[0] + 1e-8)
        val_r_mean = float(np.nanmean(r_per_channel))
        val_r_absmean = float(np.nanmean(np.abs(r_per_channel)))

        print(f"  val MSE={val_mse:.4f}, mean r={val_r_mean:+.3f}, mean |r|={val_r_absmean:.3f}")
        results[name] = {
            "n_params": n_params,
            "val_mse": val_mse,
            "val_r_mean": val_r_mean,
            "val_r_absmean": val_r_absmean,
            "r_per_channel": r_per_channel,
        }

    # 5. Summary
    print("\n" + "=" * 60)
    print(f"{'Probe':<15} {'params':>8} {'val_mse':>10} {'mean_r':>8} {'mean|r|':>8}")
    print("-" * 60)
    for name, r in results.items():
        print(f"{name:<15} {r['n_params']:>8} {r['val_mse']:>10.4f} "
              f"{r['val_r_mean']:>+8.3f} {r['val_r_absmean']:>8.3f}")

    # 6. Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    names = list(results.keys())
    mses = [results[n]["val_mse"] for n in names]
    r_abs = [results[n]["val_r_absmean"] for n in names]

    axes[0].barh(names, mses, color="steelblue")
    axes[0].set_xlabel("Validation MSE (z-scored)")
    axes[0].set_title("Probe MSE comparison")
    axes[0].invert_yaxis()

    axes[1].barh(names, r_abs, color="coral")
    axes[1].set_xlabel("Mean |r| (per channel)")
    axes[1].set_title("Channel correlation")
    axes[1].invert_yaxis()

    plt.tight_layout()
    plot_path = OUT_DIR / "probe_comparison.png"
    plt.savefig(plot_path, dpi=120)
    print(f"\nSaved plot: {plot_path}")

    np.savez(
        OUT_DIR / "probe_results.npz",
        **{f"{k}_r_per_channel": v["r_per_channel"] for k, v in results.items()},
    )


if __name__ == "__main__":
    main()
