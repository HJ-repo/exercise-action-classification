"""Step 3-2. Video-level k-fold cross-validation (a more reliable model comparison)

Why: with one validation video per class the validation accuracy changes a lot with the
seed, so it cannot rank the models. Here every training video is used for validation exactly
once: the videos of each class are divided into k folds, the model is trained on k-1 folds
and evaluated on the remaining one. Test videos are NOT used here.

Run:  python scripts/p3_2_cross_validate.py
Output: results/cross_validation.csv           (mean and std over the folds, per model)
        results/cv_confusion_matrix_<name>.png (predictions of all folds added together)
        results/cv_per_video.csv               (accuracy of every training video when it was held out)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from p2_create_dataset import SEED, create_sequences
from p3_train_mlp import BATCH_SIZE, EPOCHS, LEARNING_RATE, build_model
from utils.features import apply_occlusion_fix, load_keypoints, make_input

TRAIN_DIR = ROOT / "data" / "raw_keypoints"
RESULTS = ROOT / "results"

BASE = {"model": "mlp", "features": "raw", "seq_length": 30, "aggregate": "none",
        "standardize": False, "occlusion": "none"}
CONFIGS = [
    {"name": "mlp_raw"},                                            # baseline (E0)
    {"name": "mlp_angle", "features": "angle"},                     # E1
    {"name": "mlp_both", "features": "both"},                       # E4
    {"name": "lstm_raw", "model": "lstm"},                          # E5
    {"name": "lstm_angle", "model": "lstm", "features": "angle"},   # E3
    {"name": "mlp_sym_std", "features": "sym", "standardize": True},
    {"name": "mlp_sym_stats30", "features": "sym", "aggregate": "stats", "standardize": True},
    {"name": "mlp_sym_stats60", "features": "sym", "aggregate": "stats", "seq_length": 60, "standardize": True},  # E7
    {"name": "mlp_sym_stats60_smooth", "features": "sym", "aggregate": "stats", "seq_length": 60,
     "standardize": True, "occlusion": "smooth"},                   # E8
]


def load_videos():
    """returns class names, k and a list of (class index, fold index, motion, visibility, name)"""
    class_dirs = sorted(p for p in TRAIN_DIR.iterdir() if p.is_dir() and any(p.glob("*.npz")))
    k = min(len(list(d.glob("*.npz"))) for d in class_dirs)
    rng = np.random.default_rng(SEED)
    videos = []
    for ci, d in enumerate(class_dirs):
        paths = sorted(d.glob("*.npz"))
        order = rng.permutation(len(paths))
        for rank, j in enumerate(order):
            motion, vis = load_keypoints(paths[j])
            videos.append((ci, rank % k, motion, vis, f"{d.name}/{paths[j].stem}"))
    return [d.name for d in class_dirs], k, videos


def make_xy(videos, cfg):
    X, y = [], []
    for ci, _, motion, vis, _ in videos:
        motion, _ = apply_occlusion_fix(motion, vis, cfg["occlusion"])
        seqs = create_sequences(make_input(motion, cfg["features"]), cfg["seq_length"], cfg["aggregate"])
        X += seqs
        y += [ci] * len(seqs)
    return torch.tensor(np.asarray(X, dtype=np.float32)), torch.tensor(np.asarray(y, dtype=np.int64))


def train_and_predict(cfg, Xtr, ytr, Xva, num_classes, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(cfg["model"], Xtr.shape[1], Xtr.shape[2], num_classes)
    if cfg["standardize"]:
        model.norm.fit(Xtr)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    for _ in range(EPOCHS):          # fixed number of epochs: the validation fold is never used for selection
        model.train()
        for X, y in loader:
            optimizer.zero_grad()
            criterion(model(X), y).backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return model(Xva).argmax(1).numpy()


def main():
    class_names, k, videos = load_videos()
    ids = list(range(len(class_names)))
    print(f"{k}-fold cross-validation over {len(videos)} training videos, classes: {class_names}")
    RESULTS.mkdir(exist_ok=True)
    rows, video_rows = [], {}
    for overrides in CONFIGS:
        cfg = {**BASE, **overrides}
        name = cfg["name"]
        accs, f1s = [], []
        cm_total = np.zeros((len(ids), len(ids)), dtype=int)
        for fold in range(k):
            Xtr, ytr = make_xy([v for v in videos if v[1] != fold], cfg)
            held_out = [v for v in videos if v[1] == fold]
            preds, trues = [], []
            for v in held_out:               # predict each held-out video separately
                Xva, yva = make_xy([v], cfg)
                if len(Xva) == 0:
                    continue
                preds.append((v[4], Xva, yva))
            Xva_all = torch.cat([p[1] for p in preds])
            pred_all = train_and_predict(cfg, Xtr, ytr, Xva_all, len(ids), seed=fold)
            start = 0
            for vname, Xva, yva in preds:
                p = pred_all[start:start + len(Xva)]
                start += len(Xva)
                video_rows.setdefault(vname, {})[name] = round(float((p == yva.numpy()).mean()), 2)
                trues.append(yva.numpy())
            y_true = np.concatenate(trues)
            accs.append(float((pred_all == y_true).mean()))
            f1s.append(float(f1_score(y_true, pred_all, average="macro", zero_division=0)))
            cm_total += confusion_matrix(y_true, pred_all, labels=ids)
        recall = cm_total.diagonal() / cm_total.sum(1).clip(min=1)
        off = cm_total.copy()
        np.fill_diagonal(off, 0)
        i, j = np.unravel_index(off.argmax(), off.shape)
        row = {"name": name, "model": cfg["model"], "features": cfg["features"],
               "window": f"{cfg['seq_length']}" + (" (stats)" if cfg["aggregate"] == "stats" else ""),
               "standardize": cfg["standardize"], "occlusion": cfg["occlusion"], "folds": k,
               "acc_mean": round(float(np.mean(accs)), 3), "acc_std": round(float(np.std(accs)), 3),
               "macro_f1_mean": round(float(np.mean(f1s)), 3),
               "acc_per_fold": " ".join(f"{a:.2f}" for a in accs),
               **{f"recall_{c}": round(float(r), 2) for c, r in zip(class_names, recall)},
               "most_confused": f"{class_names[i]} -> {class_names[j]} ({off[i, j]})"}
        rows.append(row)
        print(f"{name:23s} acc {row['acc_mean']:.3f} +- {row['acc_std']:.3f} | macro-F1 {row['macro_f1_mean']:.3f} "
              f"| folds {row['acc_per_fold']} | {row['most_confused']}")

        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay(cm_total, display_labels=class_names).plot(ax=ax, cmap="Blues", colorbar=False,
                                                                          xticks_rotation=30)
        ax.set_title(f"{name}: {k}-fold CV (acc {row['acc_mean']:.2f})")
        fig.tight_layout()
        fig.savefig(RESULTS / f"cv_confusion_matrix_{name}.png", dpi=150)
        plt.close(fig)

    pd.DataFrame(rows).to_csv(RESULTS / "cross_validation.csv", index=False)
    per_video = pd.DataFrame(video_rows).T.sort_index()
    per_video.index.name = "video"
    per_video.to_csv(RESULTS / "cv_per_video.csv")
    print("\nrecall per class:")
    print(pd.DataFrame(rows).set_index("name")[[f"recall_{c}" for c in class_names]].to_string())
    print("saved -> results/cross_validation.csv, results/cv_per_video.csv, results/cv_confusion_matrix_*.png")


if __name__ == "__main__":
    main()
