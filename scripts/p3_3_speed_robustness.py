"""Step 3-3. Fast / slow motion: speed test and speed augmentation

Problem: the model sees fixed-length windows. If a test video is performed faster than the
training videos, one repetition takes fewer frames and the window looks different.

Test:   every test video is resampled in time to 0.5x, 0.75x, 1x, 1.5x and 2x speed
        (2x = the same motion in half the frames) and classified again.
Change: speed augmentation - every TRAINING video is also added at 0.67x and 1.5x speed,
        so the model learns each action at several speeds. Validation / test are not augmented.

Settings compared:
  A  MLP, raw + angle features                               (= E4)
  B  A + occlusion fix
  C  B + speed augmentation                                  -> checkpoints/best_E6_final.pth
  D  MLP, left/right-independent features, 60-frame window statistics, standardized (= E7)
  E  D + speed augmentation                                  -> checkpoints/best_E9_symstats_speedaug.pth

Run:  python scripts/p3_3_speed_robustness.py                 (occlusion fix = smooth)
      python scripts/p3_3_speed_robustness.py --occlusion mirror
Output: results/speed_test.csv, results/speed_test.png,
        results/confusion_matrix_<tag>.png, results/report_<tag>.txt for the two saved models
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from p2_create_dataset import SEED, STRIDE, create_sequences, split_video_paths
from p3_train_mlp import BATCH_SIZE, EPOCHS, LEARNING_RATE, build_model
from utils.features import apply_occlusion_fix, load_keypoints, make_input

TRAIN_DIR = ROOT / "data" / "raw_keypoints"
TEST_DIR = ROOT / "data" / "test_keypoints"
RESULTS = ROOT / "results"
MODEL_DIR = ROOT / "checkpoints"

MODEL = "mlp"
TRAIN_SPEEDS = [0.67, 1.0, 1.5]            # speed augmentation
TEST_SPEEDS = [0.5, 0.75, 1.0, 1.5, 2.0]   # 0.5 and 2.0 are outside the augmented range
SEEDS = [0, 1, 2]


def resample_speed(motion, speed):
    """Play the motion `speed` times faster: (T, 33, 3) -> (T / speed, 33, 3), linear interpolation in time."""
    if speed == 1.0:
        return motion
    T = len(motion)
    new_T = max(2, int(round(T / speed)))
    pos = np.linspace(0, T - 1, new_T)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (pos - lo)[:, None, None]
    return (motion[lo] * (1 - w) + motion[hi] * w).astype(np.float32)


def load_split(occlusion):
    """Same video-level train / val split as p2 (same seed, same order)."""
    class_dirs = sorted(p for p in TRAIN_DIR.iterdir() if p.is_dir() and any(p.glob("*.npz")))
    class_names = [d.name for d in class_dirs]
    rng = np.random.default_rng(SEED)
    split = {"train": [], "val": [], "test": []}
    for ci, d in enumerate(class_dirs):
        train_paths, val_paths = split_video_paths(sorted(d.glob("*.npz")), rng)
        for name, paths in (("train", train_paths), ("val", val_paths),
                            ("test", sorted((TEST_DIR / d.name).glob("*.npz")))):
            for p in paths:
                motion, vis = load_keypoints(p)
                motion, _ = apply_occlusion_fix(motion, vis, occlusion)
                split[name].append((ci, motion))
    return class_names, split


def make_xy(videos, speeds, cfg):
    X, y = [], []
    for ci, motion in videos:
        for s in speeds:
            seqs = create_sequences(make_input(resample_speed(motion, s), cfg["features"]),
                                    cfg["seq_length"], cfg["aggregate"])
            X += seqs
            y += [ci] * len(seqs)
    return torch.tensor(np.asarray(X, dtype=np.float32)), torch.tensor(np.asarray(y, dtype=np.int64))


def train(Xtr, ytr, Xva, yva, num_classes, seed, standardize):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(MODEL, Xtr.shape[1], Xtr.shape[2], num_classes)
    if standardize:
        model.norm.fit(Xtr)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    best_val, best_state = -1.0, None
    for _ in range(EPOCHS):
        model.train()
        for X, y in loader:
            optimizer.zero_grad()
            criterion(model(X), y).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_acc = (model(Xva).argmax(1) == yva).float().mean().item()
        if val_acc > best_val:
            best_val, best_state = val_acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, best_val


def save_model(tag, run, class_names, test_1x, cfg, feature_size, model_seq_length):
    val_acc, seed, model = run
    Xte, yte = test_1x
    torch.save({"state_dict": model.state_dict(), "model": MODEL, "class_names": class_names,
                "seq_length": cfg["seq_length"], "stride": STRIDE, "aggregate": cfg["aggregate"],
                "standardize": cfg["standardize"], "model_seq_length": int(model_seq_length),
                "feature_size": int(feature_size), "features": cfg["features"], "occlusion": cfg["occlusion"],
                "train_speeds": cfg["train_speeds"]}, MODEL_DIR / f"best_{tag}.pth")
    with torch.no_grad():
        pred = model(Xte).argmax(1).numpy()
    y_true = yte.numpy()
    ids = list(range(len(class_names)))
    cm = confusion_matrix(y_true, pred, labels=ids)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap="Blues", colorbar=False,
                                                                xticks_rotation=30)
    ax.set_title(f"{tag} (seed {seed}, test acc {(pred == y_true).mean():.2f})")
    fig.tight_layout()
    fig.savefig(RESULTS / f"confusion_matrix_{tag}.png", dpi=150)
    plt.close(fig)
    report = classification_report(y_true, pred, labels=ids, target_names=class_names, zero_division=0)
    (RESULTS / f"report_{tag}.txt").write_text(report, encoding="utf-8")
    print(f"\n{tag} at 1.0x speed (seed {seed}):")
    print(report)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--occlusion", choices=["mirror", "smooth"], default="smooth")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    both = {"features": "both", "seq_length": 30, "aggregate": "none", "standardize": False}
    symstats = {"features": "sym", "seq_length": 60, "aggregate": "stats", "standardize": True}
    settings = [
        {"label": "A: raw+angle", **both, "occlusion": "none", "train_speeds": [1.0]},
        {"label": f"B: A + {args.occlusion} fix", **both, "occlusion": args.occlusion, "train_speeds": [1.0]},
        {"label": "C: B + speed aug", **both, "occlusion": args.occlusion, "train_speeds": TRAIN_SPEEDS,
         "save": "E6_final"},
        {"label": "D: sym stats60", **symstats, "occlusion": "none", "train_speeds": [1.0]},
        {"label": "E: D + speed aug", **symstats, "occlusion": "none", "train_speeds": TRAIN_SPEEDS,
         "save": "E9_symstats_speedaug"},
    ]
    rows, curves, to_save = [], {}, []
    for cfg in settings:
        class_names, split = load_split(cfg["occlusion"])
        Xtr, ytr = make_xy(split["train"], cfg["train_speeds"], cfg)
        Xva, yva = make_xy(split["val"], [1.0], cfg)
        tests = {s: make_xy(split["test"], [s], cfg) for s in TEST_SPEEDS}
        accs = {s: [] for s in TEST_SPEEDS}
        vals, runs = [], []
        for seed in SEEDS:
            model, val_acc = train(Xtr, ytr, Xva, yva, len(class_names), seed, cfg["standardize"])
            vals.append(val_acc)
            with torch.no_grad():
                for s, (Xte, yte) in tests.items():
                    accs[s].append((model(Xte).argmax(1) == yte).float().mean().item())
            runs.append((val_acc, seed, model))
        label = cfg["label"]
        row = {"setting": label, "train_sequences": len(Xtr), "val_acc": round(float(np.mean(vals)), 3)}
        for s in TEST_SPEEDS:
            row[f"test_{s}x"] = round(float(np.mean(accs[s])), 3)
            row[f"std_{s}x"] = round(float(np.std(accs[s])), 3)
        rows.append(row)
        curves[label] = ([np.mean(accs[s]) for s in TEST_SPEEDS], [np.std(accs[s]) for s in TEST_SPEEDS])
        print(f"{label:22s} train seq {len(Xtr):5d} | val {row['val_acc']:.3f} | "
              + " | ".join(f"{s}x {row[f'test_{s}x']:.3f}" for s in TEST_SPEEDS))
        if "save" in cfg:
            to_save.append((cfg["save"], max(runs, key=lambda r: r[0]), class_names, tests[1.0], cfg,
                            Xtr.shape[2], Xtr.shape[1]))

    pd.DataFrame(rows).to_csv(RESULTS / "speed_test.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for label, (mean, std) in curves.items():
        ax.errorbar(TEST_SPEEDS, mean, yerr=std, marker="o", capsize=3, label=label)
    ax.set_xlabel("test video speed (x)")
    ax.set_ylabel("test accuracy")
    ax.set_xticks(TEST_SPEEDS)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Accuracy when the test videos are faster / slower")
    fig.tight_layout()
    fig.savefig(RESULTS / "speed_test.png", dpi=150)
    plt.close(fig)

    for item in to_save:
        save_model(*item)
    print("saved -> results/speed_test.csv, results/speed_test.png, "
          + ", ".join(f"checkpoints/best_{t[0]}.pth" for t in to_save))


if __name__ == "__main__":
    main()
