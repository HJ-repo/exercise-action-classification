"""Step 3. Train a classifier and evaluate it on the test videos

  --model mlp   : the provided baseline ActionMLP (Flatten -> 128 -> 64 -> num_classes)
  --model lstm  : ActionLSTM, reads the 30 frames in order
  --dataset     : folder name made by p2 (raw_none, angle_none, angle_mirror, angle_smooth, ...)

Run:  python scripts/p3_train_mlp.py --dataset raw_none   --model mlp  --tag E0_baseline
      python scripts/p3_train_mlp.py --dataset angle_none --model mlp  --tag E1_angle
      python scripts/p3_train_mlp.py --dataset angle_none --model lstm --tag E3_lstm
      python scripts/p3_train_mlp.py --dataset sym_none_stats60 --model mlp --standardize --tag E7_symstats
Output: checkpoints/best_<tag>.pth
        results/confusion_matrix_<tag>.png, results/report_<tag>.txt, results/curve_<tag>.png,
        results/test_videos_<tag>.csv, results/metrics_<tag>.json
        results/experiments.csv (one row per tag, for the experiment table)
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "checkpoints"
RESULTS = ROOT / "results"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


class Standardize(nn.Module):
    """Input scaling: (x - mean) / std per feature. mean / std come from the TRAINING data only and are
    stored inside the model. Without --standardize it does nothing (mean 0, std 1)."""

    def __init__(self, feature_size):
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, 1, feature_size))
        self.register_buffer("std", torch.ones(1, 1, feature_size))

    def fit(self, X):
        self.mean.copy_(X.mean(dim=(0, 1), keepdim=True))
        self.std.copy_(X.std(dim=(0, 1), keepdim=True) + 1e-6)

    def forward(self, x):
        return (x - self.mean) / self.std


class ActionMLP(nn.Module):
    """Provided baseline. Input (batch, 30, D) is flattened, so frame order is not modeled."""

    def __init__(self, input_size=30 * 99, num_classes=5, feature_size=99):
        super().__init__()
        self.norm = Standardize(feature_size)
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(self.norm(x))


class ActionLSTM(nn.Module):
    """Reads the frames one by one; the last hidden state summarizes the whole window."""

    def __init__(self, feature_size=99, hidden_size=64, num_classes=5):
        super().__init__()
        self.norm = Standardize(feature_size)
        self.lstm = nn.LSTM(feature_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):               # x: (batch, 30, D)
        out, _ = self.lstm(self.norm(x))  # (batch, 30, hidden)
        return self.fc(out[:, -1])      # last time step -> class scores


def build_model(name, seq_length, feature_size, num_classes):
    if name == "mlp":
        return ActionMLP(input_size=seq_length * feature_size, num_classes=num_classes, feature_size=feature_size)
    if name == "lstm":
        return ActionLSTM(feature_size=feature_size, num_classes=num_classes)
    raise ValueError(name)


def accuracy(model, X, y):
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


def train_one(seed, args, d, num_classes):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(args.model, d["X_train"].shape[1], d["X_train"].shape[2], num_classes)
    if args.standardize:
        model.norm.fit(d["X_train"])
    loader = DataLoader(TensorDataset(d["X_train"], d["y_train"]), batch_size=BATCH_SIZE, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {"train_loss": [], "train_acc": [], "val_acc": []}
    best_val, best_state = -1.0, None
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for X, y in loader:
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        model.eval()
        train_acc = accuracy(model, d["X_train"], d["y_train"])
        val_acc = accuracy(model, d["X_val"], d["y_val"])
        history["train_loss"].append(total / len(d["X_train"]))
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        if val_acc > best_val:      # keep the weights with the best validation accuracy
            best_val = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(d["X_test"]), dim=1).numpy()
    pred = prob.argmax(1)
    y_true = d["y_test"].numpy()
    return {"seed": seed, "train_acc": history["train_acc"][-1], "val_acc": best_val,
            "test_acc": float((pred == y_true).mean()),
            "test_macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
            "prob": prob, "pred": pred, "state": best_state, "history": history}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="raw_none")
    ap.add_argument("--model", choices=["mlp", "lstm"], default="mlp")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--standardize", action="store_true", help="scale every input feature with the training mean / std")
    args = ap.parse_args()
    tag = args.tag or f"{args.model}_{args.dataset}"

    data_dir = ROOT / "data" / "dataset" / args.dataset
    if not data_dir.exists():
        sys.exit(f"{data_dir} not found. Run p2_create_dataset.py first.")
    labels = json.load(open(data_dir / "labels.json", encoding="utf-8"))
    summary = json.load(open(data_dir / "summary.json", encoding="utf-8"))
    class_names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    d = {f"{a}_{s}": torch.tensor(np.load(data_dir / f"{a}_{s}.npy"))
         for a in ("X", "y") for s in ("train", "val", "test")}
    videos = np.load(data_dir / "video_test.npy")
    print(f"[{tag}] model={args.model} dataset={args.dataset} input={tuple(d['X_train'].shape[1:])} "
          f"train={len(d['X_train'])} val={len(d['X_val'])} test={len(d['X_test'])}")

    runs = [train_one(s, args, d, len(class_names)) for s in args.seeds]
    for r in runs:
        print(f"  seed {r['seed']}: train {r['train_acc']:.3f} | val {r['val_acc']:.3f} | "
              f"test {r['test_acc']:.3f} | macro-F1 {r['test_macro_f1']:.3f}")
    mean = lambda k: float(np.mean([r[k] for r in runs]))
    std = lambda k: float(np.std([r[k] for r in runs]))
    print(f"  test acc {mean('test_acc'):.3f} +- {std('test_acc'):.3f} | val acc {mean('val_acc'):.3f}")

    best = max(runs, key=lambda r: r["val_acc"])   # chosen by validation, not by test
    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    torch.save({"state_dict": best["state"], "model": args.model, "class_names": class_names,
                "seq_length": summary["seq_length"], "stride": summary["stride"],
                "aggregate": summary.get("aggregate", "none"), "standardize": args.standardize,
                "model_seq_length": int(d["X_train"].shape[1]), "feature_size": int(d["X_train"].shape[2]),
                "features": summary["features"], "occlusion": summary["occlusion"]},
               MODEL_DIR / f"best_{tag}.pth")

    # confusion matrix (rows = true, columns = predicted)
    y_true = d["y_test"].numpy()
    ids = list(range(len(class_names)))
    cm = confusion_matrix(y_true, best["pred"], labels=ids)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap="Blues", colorbar=False,
                                                                xticks_rotation=30)
    ax.set_title(f"{tag} (seed {best['seed']}, test acc {best['test_acc']:.2f})")
    fig.tight_layout()
    fig.savefig(RESULTS / f"confusion_matrix_{tag}.png", dpi=150)
    plt.close(fig)

    report = classification_report(y_true, best["pred"], labels=ids, target_names=class_names, zero_division=0)
    (RESULTS / f"report_{tag}.txt").write_text(report, encoding="utf-8")
    print(report)

    # most confused pair
    off = cm.copy()
    np.fill_diagonal(off, 0)
    i, j = np.unravel_index(off.argmax(), off.shape)
    confused = f"{class_names[i]} -> {class_names[j]} ({off[i, j]})" if off.max() > 0 else "none"
    print("  most confused:", confused)

    # per test video: which windows were wrong (for re-watching the wrong clips)
    rows = []
    for v in sorted(set(videos)):
        m = videos == v
        avg = best["prob"][m].mean(0)
        wrong = np.where(best["pred"][m] != y_true[m])[0]
        rows.append({"video": v, "true": class_names[int(y_true[m][0])], "pred": class_names[int(avg.argmax())],
                     "confidence": round(float(avg.max()), 3), "wrong_windows": f"{len(wrong)}/{int(m.sum())}",
                     "wrong_window_start_frames": " ".join(str(int(w) * summary["stride"]) for w in wrong)})
    pd.DataFrame(rows).to_csv(RESULTS / f"test_videos_{tag}.csv", index=False)
    print(pd.DataFrame(rows).drop(columns=["wrong_window_start_frames"]).to_string(index=False))

    # learning curves
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    axes[0].plot(best["history"]["train_loss"]); axes[0].set_title("train loss"); axes[0].set_xlabel("epoch")
    axes[1].plot(best["history"]["train_acc"], label="train"); axes[1].plot(best["history"]["val_acc"], label="val")
    axes[1].set_title("accuracy"); axes[1].set_xlabel("epoch"); axes[1].legend()
    fig.suptitle(tag); fig.tight_layout()
    fig.savefig(RESULTS / f"curve_{tag}.png", dpi=150)
    plt.close(fig)

    json.dump({"tag": tag, "model": args.model, "dataset": args.dataset,
               "input_shape": list(d["X_train"].shape[1:]), "epochs": args.epochs, "standardize": args.standardize,
               "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
               "per_seed": [{k: r[k] for k in ("seed", "train_acc", "val_acc", "test_acc", "test_macro_f1")} for r in runs],
               "saved_seed": best["seed"], "class_names": class_names, "confusion_matrix": cm.tolist(),
               "most_confused": confused},
              open(RESULTS / f"metrics_{tag}.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    # experiment table (one row per tag; re-running a tag replaces its row)
    table_path = RESULTS / "experiments.csv"
    row = {"tag": tag, "model": args.model, "features": summary["features"], "occlusion": summary["occlusion"],
           "window": f"{summary['seq_length']}" + (" (stats)" if summary.get("aggregate", "none") == "stats" else ""),
           "standardize": args.standardize,
           "train_acc": round(mean("train_acc"), 3), "val_acc": round(mean("val_acc"), 3),
           "test_acc_mean": round(mean("test_acc"), 3), "test_acc_std": round(std("test_acc"), 3),
           "test_macro_f1": round(mean("test_macro_f1"), 3), "most_confused": confused}
    table = pd.read_csv(table_path) if table_path.exists() else pd.DataFrame()
    if len(table):
        table = table[table["tag"] != tag]
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    table.to_csv(table_path, index=False)
    print(f"saved -> checkpoints/best_{tag}.pth, results/*_{tag}.*, results/experiments.csv")


if __name__ == "__main__":
    main()
