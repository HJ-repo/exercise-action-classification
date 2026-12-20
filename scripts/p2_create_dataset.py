"""Step 2. Keypoints -> train / val / test sequences

- classes = folder names in data/raw_keypoints
- 30-frame windows, stride 15
- train / val are split BY VIDEO (never by frame or window)
- test = data/test_keypoints only (videos used for neither training nor validation)

  --features raw    : x, y, z of 33 joints, 99 values per frame (baseline)
  --features angle  : 23 joint-angle / foot features per frame (utils/features.py)
  --features both   : raw + angle together, 122 values per frame
  --features sym    : angle features made independent of left / right (which leg leads)
  --aggregate stats : each window becomes mean / std / min / max of every feature (4 x 23 = 92 values)
  --seq-length 60   : window length in frames (default 30)
  --occlusion none | mirror | smooth : which keypoints to read
                      (mirror / smooth need p1_2_post_processing.py to be run first)

Run:  python scripts/p2_create_dataset.py --features raw   --occlusion none
      python scripts/p2_create_dataset.py --features angle --occlusion none
Output: data/dataset/<features>_<occlusion>/  X_*.npy, y_*.npy, labels.json, summary.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.features import FEATURE_NAMES, load_keypoints, make_input, make_windows

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42
MIN_VIDEOS = 5   # final guide: at least 5 distinct videos per class


def source_dirs(occlusion):
    if occlusion == "none":
        return ROOT / "data" / "raw_keypoints", ROOT / "data" / "test_keypoints", "*.npz"
    base = ROOT / "data" / f"processed_{occlusion}"
    return base / "train", base / "test", "*.npy"


def create_sequences(frames, seq_length=SEQ_LENGTH, aggregate="none"):
    """frames (T, D) -> list of windows (see utils.features.make_windows)"""
    if not np.isfinite(frames).all():
        raise ValueError("Input contains NaN or Inf")
    return make_windows(frames, seq_length, STRIDE, aggregate)


def split_video_paths(paths, rng):
    """Split by video, not by individual sequence."""
    paths = list(paths)
    rng.shuffle(paths)
    if len(paths) < 2:
        raise ValueError("Each class needs at least two videos for train/validation splitting.")
    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)
    return paths[n_val:], paths[:n_val]


def build_dataset():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=["raw", "angle", "both", "sym"], default="raw")
    ap.add_argument("--occlusion", choices=["none", "mirror", "smooth"], default="none")
    ap.add_argument("--aggregate", choices=["none", "stats"], default="none")
    ap.add_argument("--seq-length", type=int, default=SEQ_LENGTH)
    args = ap.parse_args()

    train_dir, test_dir, pattern = source_dirs(args.occlusion)
    if not train_dir.exists():
        sys.exit(f"{train_dir} not found. Run p1_2_post_processing.py --method {args.occlusion} first.")
    name = f"{args.features}_{args.occlusion}"
    if args.aggregate != "none" or args.seq_length != SEQ_LENGTH:
        name += f"_{args.aggregate}{args.seq_length}"
    out_dir = ROOT / "data" / "dataset" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    # only classes that actually have keypoint files
    class_dirs = sorted(p for p in train_dir.iterdir() if p.is_dir() and any(p.glob(pattern)))
    if len(class_dirs) < 3:
        raise RuntimeError(f"Need at least 3 classes with keypoints in {train_dir}")
    labels = {d.name: i for i, d in enumerate(class_dirs)}

    rng = np.random.default_rng(SEED)   # same seed -> same split for every feature / occlusion setting
    data = {s: {"X": [], "y": [], "video": []} for s in ("train", "val", "test")}
    summary = {}

    for class_dir in class_dirs:
        cls, label = class_dir.name, labels[class_dir.name]
        train_paths, val_paths = split_video_paths(sorted(class_dir.glob(pattern)), rng)
        test_paths = sorted((test_dir / cls).glob(pattern))
        total = len(train_paths) + len(val_paths) + len(test_paths)
        if total < MIN_VIDEOS:
            print(f"[warning] {cls}: {total} videos (the final guide requires at least {MIN_VIDEOS})")
        if not test_paths:
            print(f"[warning] {cls}: no test video in {test_dir / cls}")
        summary[cls] = {}
        for split, paths in (("train", train_paths), ("val", val_paths), ("test", test_paths)):
            count = 0
            for path in paths:
                motion, _ = load_keypoints(path)
                seqs = create_sequences(make_input(motion, args.features), args.seq_length, args.aggregate)
                if not seqs:
                    print(f"  skipped (shorter than {args.seq_length} frames): {path.name}")
                    continue
                data[split]["X"] += seqs
                data[split]["y"] += [label] * len(seqs)
                data[split]["video"] += [f"{cls}/{path.stem}"] * len(seqs)
                count += len(seqs)
            summary[cls][split] = {"videos": [p.stem for p in paths], "sequences": count}
            print(f"{cls:13s} {split:5s} videos {len(paths):2d}  sequences {count}")

    for split, d in data.items():
        if not d["X"]:
            raise RuntimeError(f"No {split} sequences were created.")
        np.save(out_dir / f"X_{split}.npy", np.asarray(d["X"], dtype=np.float32))
        np.save(out_dir / f"y_{split}.npy", np.asarray(d["y"], dtype=np.int64))
    np.save(out_dir / "video_test.npy", np.asarray(data["test"]["video"]))

    json.dump(labels, open(out_dir / "labels.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    json.dump({"features": args.features, "occlusion": args.occlusion, "seq_length": args.seq_length,
               "stride": STRIDE, "aggregate": args.aggregate,
               "input_shape": list(np.asarray(data["train"]["X"]).shape[1:]),
               "feature_names": {"raw": "x,y,z of 33 joints", "angle": FEATURE_NAMES, "sym": FEATURE_NAMES,
                                 "both": ["x,y,z of 33 joints"] + FEATURE_NAMES}[args.features],
               "split": summary},
              open(out_dir / "summary.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    print(f"\nX_train {np.asarray(data['train']['X']).shape}  X_val {np.asarray(data['val']['X']).shape}"
          f"  X_test {np.asarray(data['test']['X']).shape}")
    print("Labels:", labels)
    print("saved ->", out_dir)


if __name__ == "__main__":
    build_dataset()
