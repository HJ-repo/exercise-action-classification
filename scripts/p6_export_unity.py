"""Step 6 (optional). Export keypoints as CSV files for the Unity project (BlazePose scene)

Each keypoint file becomes one CSV in the format the Unity loader reads:
    frame,landmark,x,y,z,visibility      (33 rows per frame, frames numbered 0, 1, 2, ...)
The model's prediction is written into the file name, like the starter code did:
    <true class>__<video>__pred-<predicted class>-<confidence>.csv

Run:  python scripts/p6_export_unity.py --checkpoint checkpoints/best_E7_symstats.pth
      python scripts/p6_export_unity.py --checkpoint checkpoints/best_E7_symstats.pth --split all
Output: data/output/unity/*.csv   (in Unity: "CSV Loader: Load CSV File Directory" -> choose this folder)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import p4_predict
from utils.features import load_keypoints

SOURCES = {"test": ROOT / "data" / "test_keypoints", "train": ROOT / "data" / "raw_keypoints"}
OUT_DIR = ROOT / "data" / "output" / "unity"
LEFT_FOOT, RIGHT_FOOT = 31, 32


def put_feet_on_ground(motion):
    """Same idea as the starter's height correction: in every frame the lower foot is moved to height 0,
    so the character stands on the floor instead of hanging from the hip (the keypoints are hip-centered)."""
    seq = motion.copy()
    ground = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    seq[:, :, 1] -= ground[:, None]
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq


def write_csv(motion, vis, path):
    T = len(motion)
    lines = ["frame,landmark,x,y,z,visibility"]
    for t in range(T):                      # frames are renumbered 0..T-1 (Unity needs them without gaps)
        for j in range(33):
            x, y, z = motion[t, j]
            lines.append(f"{t},{j},{x:.6f},{y:.6f},{z:.6f},{vis[t, j]:.3f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", choices=["test", "train", "all"], default="test")
    ap.add_argument("--no-ground", action="store_true", help="keep the hip-centered heights")
    args = ap.parse_args()

    model, ckpt = p4_predict.load_checkpoint(args.checkpoint)
    class_names = ckpt["class_names"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.csv"):
        old.unlink()

    splits = ["test", "train"] if args.split == "all" else [args.split]
    n = 0
    for split in splits:
        for path in sorted(SOURCES[split].glob("*/*.npz")):
            true = path.parent.name
            motion, vis = load_keypoints(path)
            try:
                prob = p4_predict.predict_windows(model, ckpt, motion, vis).mean(0)
                pred, conf = class_names[int(prob.argmax())], float(prob.max())
            except ValueError:
                pred, conf = "too_short", 0.0
            out_motion = motion if args.no_ground else put_feet_on_ground(motion)
            name = f"{true}__{path.stem}__pred-{pred}-{conf:.2f}.csv"
            write_csv(out_motion, vis, OUT_DIR / name)
            mark = "o" if pred == true else "x"
            print(f"[{mark}] {name}  ({len(motion)} frames)")
            n += 1
    print(f"\n{n} files -> {OUT_DIR}")


if __name__ == "__main__":
    main()
