"""Step 1-2. Occlusion post-processing of the raw keypoints

Problem: in a side view the far-side knee and foot are hidden behind the body.
MediaPipe still outputs them, with low visibility, and they jump around.

  --method mirror : rebuild the hidden leg by mirroring the visible leg (both feet on the ground)
  --method smooth : keep the hidden leg, interpolate + median-filter its low-visibility frames

Run:  python scripts/p1_2_post_processing.py --method mirror
      python scripts/p1_2_post_processing.py --method smooth
Output: data/processed_<method>/{train,test}/<class>/<video>.npy   shape (T, 33, 4) = x, y, z, visibility
        results/occlusion_log_<method>.csv  (hidden frames and jitter before / after, per video)
Optional: --view <npz file>  shows raw vs processed skeletons side by side (needs viser)
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.features import (L_ANKLE, L_KNEE, R_ANKLE, R_KNEE, apply_occlusion_fix,
                            hidden_leg_frames, load_keypoints)

SOURCES = {"train": ROOT / "data" / "raw_keypoints", "test": ROOT / "data" / "test_keypoints"}
RESULTS = ROOT / "results"


def leg_jitter(motion):
    """Mean frame-to-frame movement of knees and ankles (meters per frame)."""
    legs = motion[:, [L_KNEE, R_KNEE, L_ANKLE, R_ANKLE]]
    if len(legs) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(legs, axis=0), axis=2).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["mirror", "smooth"], default="smooth")
    ap.add_argument("--view", default=None, help="raw .npz file to visualize before / after")
    args = ap.parse_args()

    if args.view:
        from utils.viser_test import PoseViser
        motion, vis = load_keypoints(args.view)
        fixed, _ = apply_occlusion_fix(motion, vis, args.method)
        PoseViser(fps=30).play_two_sequences(motion, fixed)
        return

    # start from an empty folder so that files of videos that were moved or removed do not remain
    out_root = ROOT / "data" / f"processed_{args.method}"
    if out_root.exists():
        shutil.rmtree(out_root)

    rows = []
    for split, src in SOURCES.items():
        for path in sorted(src.glob("*/*.npz")):
            motion, vis = load_keypoints(path)
            fixed, n_fixed = apply_occlusion_fix(motion, vis, args.method)
            left_hidden, right_hidden = hidden_leg_frames(vis)
            out = out_root / split / path.parent.name / f"{path.stem}.npy"
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(out, np.concatenate([fixed, vis[:, :, None]], axis=2).astype(np.float32))
            rows.append({"split": split, "class": path.parent.name, "video": path.stem, "frames": len(motion),
                         "one_leg_hidden_ratio": round(float((left_hidden | right_hidden).mean()), 3),
                         "corrected": n_fixed,
                         "leg_jitter_before": round(leg_jitter(motion), 4),
                         "leg_jitter_after": round(leg_jitter(fixed), 4)})
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / f"occlusion_log_{args.method}.csv", index=False)
    print(df.to_string(index=False))
    print(f"\nsaved -> data/processed_{args.method}/, results/occlusion_log_{args.method}.csv")


if __name__ == "__main__":
    main()
