#!/usr/bin/env python3
"""Experiment E1: U-Net (ResNet-34) fine-tuning comparison (scratch vs ImageNet vs sim-then-real).

Supports:
- --data-mode mendeley (CC BY 4.0 carotid PNG pairs in data/raw/mendeley_carotid)
- --data-mode segthy (2D transverse US slices in data/raw/segthy)
- --data-mode kaggle_nerve (ONLY scratch vs ImageNet; nerve != vessel)
- --data-mode synthetic_smoke (runs cleanly on SIMULATED images to verify pipeline end-to-end)
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from phantom.acoustics import simulate_bmode
from phantom.data_prep import (
    load_segthy_2d_slices,
    pair_image_mask_files,
    read_grayscale_resized,
    subject_wise_split,
)
from phantom.metrics import bootstrap_ci, dice_score, hd95_mm
from phantom.segmentation import eval_dice, make_unet


class SegDataset(Dataset):
    def __init__(self, images: np.ndarray, masks: np.ndarray, train: bool) -> None:
        self.images = images
        self.masks = masks
        self.train = train

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.images[idx]
        y = self.masks[idx].astype(np.float32)
        if self.train and np.random.rand() < 0.5:
            x = x[:, ::-1]
            y = y[:, ::-1]
        if self.train:
            x = np.clip(x * np.random.uniform(0.85, 1.15) + np.random.uniform(-0.05, 0.05), 0.0, 1.0)
        return (
            torch.from_numpy(np.ascontiguousarray(x))[None],
            torch.from_numpy(np.ascontiguousarray(y))[None],
        )


def train_model(
    model: nn.Module,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    epochs: int,
    lr_dec: float,
    enc_ratio: float = 0.2,
    batch_size: int = 16,
    device: str = "cpu",
) -> None:
    dl = DataLoader(
        SegDataset(x_tr, y_tr, train=True),
        batch_size=min(batch_size, max(1, len(x_tr))),
        shuffle=True,
        drop_last=False,
    )
    bce = nn.BCEWithLogitsLoss()
    dice_loss = smp.losses.DiceLoss("binary")
    opt = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": lr_dec * enc_ratio},
            {"params": list(model.decoder.parameters()) + list(model.segmentation_head.parameters()), "lr": lr_dec},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=[lr_dec * enc_ratio, lr_dec],
        total_steps=max(1, epochs * len(dl)),
    )
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    for _ in range(epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(xb)
                loss = 0.5 * bce(logits, yb) + 0.5 * dice_loss(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()


@torch.no_grad()
def eval_metrics(model: nn.Module, x_data: np.ndarray, y_data: np.ndarray, device: str = "cpu", bs: int = 32) -> tuple[float, float]:
    model.eval()
    preds = []
    for k in range(0, len(x_data), bs):
        xb = torch.from_numpy(x_data[k : k + bs, None]).to(device)
        preds.append((torch.sigmoid(model(xb))[:, 0] > 0.5).cpu().numpy().astype(np.uint8))
    p_all = np.concatenate(preds, axis=0)
    dice = dice_score(p_all, y_data)
    hd95_vals = [hd95_mm(p_all[i], y_data[i]) for i in range(len(y_data))]
    return dice, float(np.mean(hd95_vals))


def load_real_dataset(data_mode: str, data_dir: Path, max_images: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if data_mode == "synthetic_smoke":
        rng = np.random.default_rng(seed + 100)
        imgs, msks, groups = [], [], []
        for s in range(8):
            for _ in range(4):
                im, mk = simulate_bmode(rng, view="short")
                imgs.append(im)
                msks.append(mk)
                groups.append(f"SIM_SUBJ_{s:02d}")
        return np.stack(imgs), np.stack(msks), np.array(groups)

    if data_mode == "npz":
        with np.load(data_dir, allow_pickle=False) as d:
            raw_x = d["X"]
            x = (raw_x.astype(np.float32) / 255.0) if raw_x.dtype == np.uint8 else raw_x.astype(np.float32)
            y = (d["Y"] > 0).astype(np.uint8)
            groups = d["groups"]
        if max_images > 0 and len(x) > max_images:
            idx = np.random.default_rng(seed).choice(len(x), size=max_images, replace=False)
            x, y, groups = x[idx], y[idx], groups[idx]
        return x, y, groups

    if data_mode == "segthy":
        return load_segthy_2d_slices(data_dir)

    pairs = pair_image_mask_files(data_dir)
    if not pairs:
        raise FileNotFoundError(f"No image/mask pairs found in {data_dir}")

    if data_mode == "mendeley":
        # Mendeley Carotid has 11 chronological blocks of 100 images per subject (38 clip prefixes).
        groups_all = [f"mendeley_subj_{i // 100:02d}" for i in range(len(pairs))]
        paired_with_g = list(zip(pairs, groups_all))
        rs = random.Random(seed)
        if len(paired_with_g) > max_images:
            paired_with_g = rs.sample(paired_with_g, max_images)
        imgs = np.stack([read_grayscale_resized(p_img, (256, 192), is_mask=False) for (_, p_img, _), _ in paired_with_g])
        msks = np.stack([read_grayscale_resized(p_msk, (256, 192), is_mask=True) for (_, _, p_msk), _ in paired_with_g])
        return imgs, msks, np.array([g for _, g in paired_with_g])

    rs = random.Random(seed)
    if len(pairs) > max_images:
        pairs = rs.sample(pairs, max_images)
    imgs = np.stack([read_grayscale_resized(p_img, (256, 192), is_mask=False) for _, p_img, _ in pairs])
    msks = np.stack([read_grayscale_resized(p_msk, (256, 192), is_mask=True) for _, _, p_msk in pairs])
    groups = [stem.split("_")[0].split("-")[0] for stem, _, _ in pairs]
    return imgs, msks, np.array(groups)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-mode",
        choices=["synthetic_smoke", "mendeley", "segthy", "kaggle_nerve", "npz"],
        default="synthetic_smoke",
    )
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--domain-label", type=str, default=None)
    ap.add_argument("--no-sim-arm", action="store_true", help="Run scratch vs imagenet only (e.g. nerve data)")
    ap.add_argument("--view", choices=["short", "long"], default="short")
    ap.add_argument("--epochs-real", type=int, default=8)
    ap.add_argument("--epochs-sim", type=int, default=4)
    ap.add_argument("--n-sim", type=int, default=2000)
    ap.add_argument("--max-images", type=int, default=3000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.1, 0.25, 1.0])
    ap.add_argument("--out-dir", type=Path, default=Path("reports/e1"))
    ap.add_argument("--save-ckpt-dir", type=Path, default=Path("runs/checkpoints"))
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        args.data_mode = "synthetic_smoke"
        args.epochs_real = 1
        args.epochs_sim = 1
        args.n_sim = 24
        args.seeds = [0]
        args.fracs = [0.5, 1.0]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[E1] mode={args.data_mode} device={device}")

    x_all, y_all, groups = load_real_dataset(args.data_mode, args.data_dir, args.max_images, seed=0)
    tr_mask, te_mask = subject_wise_split(groups, test_fraction=0.2, seed=0)
    x_tr, y_tr = x_all[tr_mask], y_all[tr_mask]
    x_te, y_te = x_all[te_mask], y_all[te_mask]

    sim_rng = np.random.default_rng(3)
    sim_pairs = [simulate_bmode(sim_rng, view=args.view) for _ in range(args.n_sim)]
    x_sim = np.stack([a for a, _ in sim_pairs])
    y_sim = np.stack([b for _, b in sim_pairs])
    n_sim_te = max(4, min(200, len(x_sim) // 10))
    x_sim_tr, y_sim_tr = x_sim[:-n_sim_te], y_sim[:-n_sim_te]
    x_sim_te, y_sim_te = x_sim[-n_sim_te:], y_sim[-n_sim_te:]

    arms = (
        ["scratch", "imagenet"]
        if (args.data_mode == "kaggle_nerve" or args.no_sim_arm)
        else ["scratch", "imagenet", "sim"]
    )
    rows = []
    domain_tag = args.domain_label or (
        "SIMULATED_SMOKE" if args.data_mode == "synthetic_smoke" else f"REAL_{args.data_mode.upper()}"
    )

    for frac in args.fracs:
        for seed in args.seeds:
            torch.manual_seed(seed)
            rng_s = np.random.default_rng(seed)
            n_sub = max(4, round(frac * len(x_tr)))
            idx = rng_s.permutation(len(x_tr))[:n_sub]
            for arm in arms:
                # For local offline smoke-test avoid downloading ImageNet weights if offline
                pretrain_imagenet = (arm != "scratch") and (not args.smoke_test)
                model = make_unet(pretrain_imagenet, device)
                if arm == "sim":
                    train_model(model, x_sim_tr, y_sim_tr, args.epochs_sim, 1e-3, enc_ratio=1.0, device=device)
                train_model(model, x_tr[idx], y_tr[idx], args.epochs_real, 5e-4, device=device)
                if not args.smoke_test and frac == max(args.fracs) and seed == args.seeds[0]:
                    args.save_ckpt_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(model.state_dict(), args.save_ckpt_dir / f"e1_{domain_tag}_{arm}_seed{seed}.pt")
                d_real, h_real = eval_metrics(model, x_te, y_te, device=device)
                d_sim = eval_dice(model, x_sim_te, y_sim_te, device=device)
                rows.append(
                    {
                        "data_domain": domain_tag,
                        "frac": frac,
                        "seed": seed,
                        "arm": arm,
                        "dice_target_test": d_real,
                        "hd95_target_mm": h_real,
                        "dice_SIMULATED_test": d_sim,
                    }
                )
                print(rows[-1])

    df = pd.DataFrame(rows)
    suffix = "_SIMULATED_SMOKE" if args.smoke_test else f"_{domain_tag}"
    csv_path = args.out_dir / f"e1_results{suffix}.csv"
    df.to_csv(csv_path, index=False)
    sum_rows = []
    for (frac, arm), sub in df.groupby(["frac", "arm"]):
        ci = bootstrap_ci(sub["dice_target_test"].tolist())
        sum_rows.append({"frac": frac, "arm": arm, **ci, "hd95_mean_mm": round(float(sub["hd95_target_mm"].mean()), 3)})
    pd.DataFrame(sum_rows).to_csv(args.out_dir / f"e1_summary{suffix}.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for k, col in enumerate(("dice_target_test", "dice_SIMULATED_test")):
        for arm in arms:
            sub = df[df["arm"] == arm].groupby("frac")[col].agg(["mean", "std"]).fillna(0.0)
            axes[k].errorbar(sub.index * 100, sub["mean"], yerr=sub["std"], marker="o", capsize=3, label=arm)
        axes[k].set_xlabel("% of training data")
        axes[k].set_ylabel("Dice")
        axes[k].set_title(f"{col} ({domain_tag})")
        axes[k].legend()
    fig.tight_layout()
    fig_path = args.out_dir / f"e1_finetune{suffix}.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved {csv_path} and {fig_path}")


if __name__ == "__main__":
    main()
