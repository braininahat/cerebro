"""Train probes on TRIBE latents across many subjects, subject-level train/val split.

Uses FunwithFractals (only movie with cached TRIBE predictions + latents). Aligns
each available subject, splits at subject level (no time leakage), trains the
best-performing probe from N=1 analysis (lkl_latent7) across subjects.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.utils.data as D

try:
    import lightning as L
except ImportError:
    import lightning.pytorch as L  # type: ignore

from npf.data.hbn_movies import align_subject_movie
from npf.forward_model.leadfield import build_leadfield
from npf.training.probe_trainer import ProbeTrainer

DATA_ROOT = Path("/mnt/hdd/datasets/eegdash_cache")
TRIBE_CACHE = Path("/mnt/hdd/repos/personal/cerebro/cache/npf/tribe/FunwithFractals.npz")
LATENT_CACHE = Path("/mnt/hdd/repos/personal/cerebro/cache/npf/tribe/FunwithFractals_with_latents.npz")
LEADFIELD_CACHE = Path("/mnt/hdd/repos/personal/cerebro/cache/npf/leadfield.npz")
MOVIE = "FunwithFractals"


def resample_latent(latent: np.ndarray, T: int) -> np.ndarray:
    src = np.linspace(0, 1, latent.shape[0])
    dst = np.linspace(0, 1, T)
    out = np.empty((T, latent.shape[1]), dtype=latent.dtype)
    for d in range(latent.shape[1]):
        out[:, d] = np.interp(dst, src, latent[:, d])
    return out


def find_subjects() -> list[tuple[str, Path, Path]]:
    results = []
    for ext in ("set", "bdf"):
        for f in sorted(DATA_ROOT.glob(f"**/*task-{MOVIE}_eeg.{ext}")):
            if "bdf-mini" in str(f):
                continue
            subj = f.parent.parent.name
            events = f.parent / f"{subj}_task-{MOVIE}_events.tsv"
            if events.exists():
                results.append((subj, f, events))
    return results


def load_subject_ages() -> dict[str, float]:
    """Load age for every subject from all release participants.tsv files."""
    ages: dict[str, float] = {}
    for tsv in DATA_ROOT.glob("ds*/participants.tsv"):
        try:
            df = pd.read_csv(tsv, sep="\t")
            for _, row in df.iterrows():
                subj = row.get("participant_id", "")
                age = row.get("age", np.nan)
                if subj and not np.isnan(age):
                    ages[subj] = float(age)
        except Exception:
            continue
    return ages


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-subjects", type=int, default=1500)
    parser.add_argument("--latent-layer", type=int, default=6)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-age", type=float, default=0.0, help="0 = no filter")
    parser.add_argument("--max-age", type=float, default=0.0, help="0 = no filter")
    parser.add_argument("--n-seeds", type=int, default=1, help="Ensemble across N seeds")
    parser.add_argument("--target", choices=["exp", "residual"], default="exp",
                        help="'exp' = raw exponent, 'residual' = after AR(1) subtraction")
    parser.add_argument("--output-metric", choices=["mean_abs_r", "mean_r"], default=None,
                        help="If set, print ONLY the best probe's metric (for autoresearch verify).")
    parser.add_argument("--time-shift", type=int, default=0,
                        help="Shift TRIBE latents forward by N timesteps (compensate HRF lag).")
    args = parser.parse_args()

    L.seed_everything(args.seed)

    # Leadfield
    print("Loading leadfield...")
    leadfield, _, _, _ = build_leadfield(
        montage_name="GSN-HydroCel-129", n_channels=128, spacing="ico5",
        cache_path=LEADFIELD_CACHE,
    )

    # Latents
    print("Loading latents...")
    ld = np.load(LATENT_CACHE, allow_pickle=True)
    latent_raw = ld[f"latent_{args.latent_layer}"]  # (T_lat, 1152)
    if args.time_shift > 0:
        print(f"TRIBE time-shift: {args.time_shift} steps forward (HRF lag compensation)")
        latent_raw = latent_raw[args.time_shift:]

    # Enumerate subjects
    subjects = find_subjects()[:args.max_subjects]
    print(f"Found {len(subjects)} subjects with {MOVIE}")
    # Load ages for filtering
    ages_dict = load_subject_ages()
    print(f"Loaded ages for {len(ages_dict)} subjects")

    # Align each
    t0 = time.time()
    all_latent = []  # per-subject (T, 1152)
    all_scalp = []   # per-subject (T, 128)
    all_exp = []     # per-subject (T, 128)
    all_sources_list = []  # per-subject (T, 20484)
    subject_names = []

    for i, (subj, eeg_path, events_path) in enumerate(subjects):
        try:
            pair = align_subject_movie(
                subject=subj, movie=MOVIE,
                bdf_path=eeg_path, events_tsv_path=events_path,
                tribe_cache_path=TRIBE_CACHE, leadfield=leadfield,
            )
        except Exception as exc:
            print(f"  [{i+1}/{len(subjects)}] {subj}: skip ({exc.__class__.__name__})")
            continue

        T = pair.times_sec.shape[0]
        if T < 50:
            continue
        # Age filter (if set): skip subjects outside [min_age, max_age]
        subj_age = ages_dict.get(subj, np.nan)
        if args.min_age > 0 and (np.isnan(subj_age) or subj_age < args.min_age):
            continue
        if args.max_age > 0 and (np.isnan(subj_age) or subj_age > args.max_age):
            continue
        lat = resample_latent(latent_raw, T).astype(np.float32)
        scalp = pair.tribe_scalp[:, :128].astype(np.float32)
        exp = pair.eeg_exponents[:, :128].astype(np.float32)
        # Skip subjects with insufficient channels
        if exp.shape[1] != 128 or scalp.shape[1] != 128:
            continue
        # Raw TRIBE sources (20484 fsaverage5 vertices)
        sources = pair.tribe_sources.astype(np.float32)
        all_sources_list.append(sources)
        # Per-subject z-score of BOTH features and targets
        def _zs(x):
            return (x - x.mean(0, keepdims=True)) / (x.std(0, keepdims=True) + 1e-8)
        exp = _zs(exp)
        scalp = _zs(scalp)
        lat = _zs(lat)
        all_latent.append(lat)
        all_scalp.append(scalp)
        all_exp.append(exp)
        subject_names.append(subj)
        if (i + 1) % 20 == 0:
            dt = time.time() - t0
            print(f"  [{i+1}/{len(subjects)}] aligned in {dt:.1f}s, kept={len(subject_names)}")

    print(f"\nAligned {len(subject_names)} subjects in {time.time() - t0:.1f}s")
    if len(subject_names) < 5:
        print("Too few subjects. Aborting.")
        return

    # Subject-level train/val split
    rng = np.random.default_rng(args.seed)
    idx = np.arange(len(subject_names))
    rng.shuffle(idx)
    n_val = max(1, int(len(idx) * args.val_frac))
    val_idx = set(idx[:n_val].tolist())
    train_idx = set(idx[n_val:].tolist())

    def assemble(indices: set[int], feats: list[np.ndarray]) -> np.ndarray:
        return np.concatenate([feats[i] for i in indices], axis=0)

    # AR(3) features: concat exp[t-1], exp[t-2], exp[t-3]
    def _shift(e, k):
        return np.concatenate([np.repeat(e[:1], k, axis=0), e[:-k]], axis=0) if k > 0 else e

    def _shift_fwd(e, k):
        """Forward shift: e[t+k]. Pad end with last value."""
        return np.concatenate([e[k:], np.repeat(e[-1:], k, axis=0)], axis=0)

    all_prev_exp_ar1 = [_shift(e, 1) for e in all_exp]  # (T, 128) for residuals
    all_prev_exp = [
        np.concatenate([_shift(e, 1), _shift(e, 2), _shift(e, 3)], axis=1)
        for e in all_exp
    ]
    # AR(1) residuals: exp[t] - exp[t-1]. If TRIBE predicts residuals, it has real info.
    all_residuals = [e - p for e, p in zip(all_exp, all_prev_exp_ar1)]
    # Joint features
    all_joint = [
        np.concatenate([p, s, l], axis=1)
        for p, s, l in zip(all_prev_exp, all_scalp, all_latent)
    ]
    # History-augmented: include prev_scalp and prev_latent too (full temporal context)
    all_joint_history = [
        np.concatenate([p, s, _shift(s, 1), l, _shift(l, 1)], axis=1)
        for p, s, l in zip(all_prev_exp, all_scalp, all_latent)
    ]
    # Temporal-context latent: concat latent[t-1], latent[t], latent[t+1]
    all_latent_ctx3 = [
        np.concatenate([_shift(l, 1), l, _shift_fwd(l, 1)], axis=1)
        for l in all_latent
    ]
    all_joint_ctx3 = [
        np.concatenate([p, s, lc], axis=1)
        for p, s, lc in zip(all_prev_exp, all_scalp, all_latent_ctx3)
    ]

    # ISC feature: group-averaged exponent (leverage shared stimulus)
    # Must compute WITHIN the training split later; store all exponents for later LOO avg
    all_ar_scalp = [
        np.concatenate([p, s], axis=1)
        for p, s in zip(all_prev_exp, all_scalp)
    ]
    all_ar_latent = [
        np.concatenate([p, l], axis=1)
        for p, l in zip(all_prev_exp, all_latent)
    ]

    # Closed-form ridge regression for baselines (no SGD noise)
    from sklearn.linear_model import Ridge
    def fit_ridge(x_train, y_train, x_val, y_val, alpha=1.0):
        m = Ridge(alpha=alpha).fit(x_train, y_train)
        yh = m.predict(x_val)
        yc = y_val - y_val.mean(0); yhc = yh - yh.mean(0)
        eps = 1e-8
        r = (yc * yhc).sum(0) / (yc.std(0) * yhc.std(0) * y_val.shape[0] + eps)
        mse = float(((y_val - yh) ** 2).mean())
        return mse, r

    # Train and evaluate each feature
    experiments = [
        # (name, feats_list, probe_type, kwargs)
        ("linear_scalp",     all_scalp,  "linear", {}),
        ("kan_scalp",        all_scalp,  "kan",
         {"hidden_dim": 32, "n_layers": 2, "kan_grid_size": 8}),
        ("lkl_scalp",        all_scalp,  "lkl",
         {"proj_dim": 32, "kan_hidden_dim": 16, "kan_grid_size": 8}),
        ("linear_latent",    all_latent, "linear", {}),
        ("kan_latent",       all_latent, "kan",
         {"hidden_dim": 32, "n_layers": 2, "kan_grid_size": 8}),
        ("lkl_latent",       all_latent, "lkl",
         {"proj_dim": 64, "kan_hidden_dim": 32, "kan_grid_size": 8}),
        # Sanity: can prior exponent predict current exponent? (AR(1) baseline)
        ("linear_prev_exp",  all_prev_exp, "linear", {}),
        # Joint: AR + TRIBE features together
        ("lkl_joint",        all_joint,   "lkl",
         {"proj_dim": 96, "kan_hidden_dim": 48, "kan_grid_size": 8}),
        ("linear_joint",     all_joint,   "linear", {}),
        ("linear_ar_scalp",  all_ar_scalp, "linear", {}),
        ("linear_ar_latent", all_ar_latent, "linear", {}),
        ("linear_joint_hist", all_joint_history, "linear", {}),
        ("linear_joint_ctx3", all_joint_ctx3, "linear", {}),
        # Source-dim experiments removed: OOM at N=1500 (20484-D features)
        # lkl_sources, linear_ar_sources, lkl_ar_sources all confirmed
        # ceiling ~0.349 at iter 31 — no gain over scalp-projected features
    ]
    # Replace targets with AR(1) residuals (what's left after temporal persistence)
    all_exp_residual = all_residuals

    # Compute group-averaged exponent over training subjects, match to each subject's T
    # Truncate to shortest T AND smallest channel count
    min_T = min(e.shape[0] for e in all_exp)
    min_C = min(e.shape[1] for e in all_exp)
    train_exp_stack = np.stack([all_exp[i][:min_T, :min_C] for i in train_idx])
    group_mean_exp = train_exp_stack.mean(axis=0)  # (min_T, min_C)

    # Build ISC-augmented joint features (pad to each subject's T with last group value)
    def _pad_group(T):
        if T <= min_T:
            return group_mean_exp[:T]
        return np.concatenate([group_mean_exp, np.tile(group_mean_exp[-1:], (T - min_T, 1))], axis=0)

    # Pad also to match each subject's C (pad with zeros if subject has more channels)
    def _match_c(arr, C):
        if arr.shape[1] == C:
            return arr
        if arr.shape[1] < C:
            return np.concatenate([arr, np.zeros((arr.shape[0], C - arr.shape[1]), dtype=arr.dtype)], axis=1)
        return arr[:, :C]

    all_joint_isc = [
        np.concatenate([p, s, l, _match_c(_pad_group(p.shape[0]), s.shape[1])], axis=1)
        for p, s, l in zip(all_prev_exp, all_scalp, all_latent)
    ]

    # Inject as an experiment
    experiments.append(("linear_joint_isc", all_joint_isc, "linear", {}))

    print(f"\nTrain: {len(train_idx)} subjects, Val: {len(val_idx)} subjects")

    # Ridge closed-form on joint features (sanity check without SGD)
    x_tr = assemble(train_idx, all_joint_isc)
    y_tr = assemble(train_idx, all_exp)
    x_va = assemble(val_idx, all_joint_isc)
    y_va = assemble(val_idx, all_exp)
    # Z-score using train stats
    x_mean, x_std = x_tr.mean(0), x_tr.std(0) + 1e-8
    y_mean, y_std = y_tr.mean(0), y_tr.std(0) + 1e-8
    x_tr_z = (x_tr - x_mean) / x_std
    y_tr_z = (y_tr - y_mean) / y_std
    x_va_z = (x_va - x_mean) / x_std
    y_va_z = (y_va - y_mean) / y_std
    for alpha in [0.1, 1.0, 10.0, 100.0, 1000.0]:
        mse_r, r_ch = fit_ridge(x_tr_z, y_tr_z, x_va_z, y_va_z, alpha=alpha)
        print(f"  ridge(alpha={alpha:>6}): mse={mse_r:.3f}, |r|={np.nanmean(np.abs(r_ch)):.3f}")

    results = []
    for name, feats, ptype, kwargs in experiments:
        x_train = assemble(train_idx, feats)
        y_train = assemble(train_idx, all_exp if args.target == "exp" else all_exp_residual)
        x_val = assemble(val_idx, feats)
        y_val = assemble(val_idx, all_exp if args.target == "exp" else all_exp_residual)

        # z-score using train stats
        x_mean, x_std = x_train.mean(0), x_train.std(0) + 1e-8
        y_mean, y_std = y_train.mean(0), y_train.std(0) + 1e-8
        x_train_z = (x_train - x_mean) / x_std
        y_train_z = (y_train - y_mean) / y_std
        x_val_z = (x_val - x_mean) / x_std
        y_val_z = (y_val - y_mean) / y_std

        train_ds = D.TensorDataset(torch.from_numpy(x_train_z), torch.from_numpy(y_train_z))
        val_ds = D.TensorDataset(torch.from_numpy(x_val_z), torch.from_numpy(y_val_z))
        train_loader = D.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = D.DataLoader(val_ds, batch_size=args.batch_size)

        # Ensemble: train n_seeds models, average predictions
        yh_ensemble = None
        y = None
        for seed in range(args.n_seeds):
            L.seed_everything(args.seed + seed, verbose=False)
            model = ProbeTrainer(
                input_dim=x_train.shape[1], output_dim=y_train.shape[1],
                probe_type=ptype, lr=args.lr, weight_decay=0.1,
                **kwargs,
            )
            trainer = L.Trainer(
                max_epochs=args.max_epochs, accelerator="auto", devices=1,
                enable_progress_bar=False, logger=False, enable_checkpointing=False,
                log_every_n_steps=50,
            )
            trainer.fit(model, train_loader, val_loader)
            model.eval()
            with torch.no_grad():
                all_y, all_yhat = [], []
                for xb, yb in val_loader:
                    preds = model.probe(xb)
                    all_y.append(yb.numpy())
                    all_yhat.append(preds.numpy())
                y = np.concatenate(all_y, 0)
                seed_yh = np.concatenate(all_yhat, 0)
                yh_ensemble = seed_yh if yh_ensemble is None else yh_ensemble + seed_yh
        yh = yh_ensemble / args.n_seeds

        mse = float(((y - yh) ** 2).mean())
        yc = y - y.mean(0); yhc = yh - yh.mean(0)
        r_per_channel = (yc * yhc).sum(0) / (yc.std(0) * yhc.std(0) * y.shape[0] + 1e-8)
        n_params = sum(p.numel() for p in model.probe.parameters())
        # Posterior channels (visual cortex) indices (from montage Y-axis sort)
        posterior_idx = [74, 81, 73, 82, 69, 80, 70, 75, 87, 72, 68, 88, 71, 65, 83, 89, 64, 93, 67, 66]
        posterior_idx = [i for i in posterior_idx if i < r_per_channel.shape[0]]
        post_abs_r = float(np.nanmean(np.abs(r_per_channel[posterior_idx])))
        print(f"  {name:<20} params={n_params:>8} mse={mse:.3f} r={np.nanmean(r_per_channel):+.3f} |r|={np.nanmean(np.abs(r_per_channel)):.3f} post|r|={post_abs_r:.3f}")
        results.append({
            "name": name, "n_params": n_params, "val_mse": mse,
            "mean_r": float(np.nanmean(r_per_channel)),
            "mean_abs_r": float(np.nanmean(np.abs(r_per_channel))),
            "posterior_abs_r": post_abs_r,
        })

    print("\n" + "=" * 75)
    print(f"N={len(subject_names)} subjects (train={len(train_idx)}, val={len(val_idx)}) | layer={args.latent_layer}")
    print(f"{'probe':<20} {'params':>8} {'val_mse':>10} {'mean_r':>8} {'mean|r|':>10}")
    print("-" * 75)
    sorted_results = sorted(results, key=lambda x: x["mean_abs_r"], reverse=True)
    for r in sorted_results:
        print(f"{r['name']:<20} {r['n_params']:>8} {r['val_mse']:>10.3f} {r['mean_r']:>+8.3f} {r['mean_abs_r']:>10.3f}")

    if args.output_metric is not None:
        # Best TRIBE-based probe (exclude AR baselines from the METRIC autoresearch tracks)
        tribe_probes = [r for r in results if "prev_exp" not in r["name"]]
        best = max(tribe_probes, key=lambda x: x[args.output_metric])
        print(f"METRIC={best[args.output_metric]:.4f}")


if __name__ == "__main__":
    main()
