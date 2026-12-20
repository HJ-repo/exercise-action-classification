"""Runs every experiment in order (after p1). Each line is one row of the experiment table.

Run:  python scripts/run_experiments.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEPS = [
    ["p1_2_post_processing.py", "--method", "mirror"],
    ["p1_2_post_processing.py", "--method", "smooth"],
    ["p2_create_dataset.py", "--features", "raw", "--occlusion", "none"],
    ["p2_create_dataset.py", "--features", "angle", "--occlusion", "none"],
    ["p2_create_dataset.py", "--features", "angle", "--occlusion", "mirror"],
    ["p2_create_dataset.py", "--features", "angle", "--occlusion", "smooth"],
    ["p2_create_dataset.py", "--features", "both", "--occlusion", "none"],
    ["p2_create_dataset.py", "--features", "sym", "--occlusion", "none", "--aggregate", "stats", "--seq-length", "60"],
    ["p2_create_dataset.py", "--features", "sym", "--occlusion", "smooth", "--aggregate", "stats", "--seq-length", "60"],
    # E0: provided baseline MLP on raw coordinates
    ["p3_train_mlp.py", "--dataset", "raw_none", "--model", "mlp", "--tag", "E0_baseline"],
    # E1: same MLP, input changed to joint-angle / foot features
    ["p3_train_mlp.py", "--dataset", "angle_none", "--model", "mlp", "--tag", "E1_angle"],
    # E2a / E2b: E1 + occlusion post-processing (mirror vs smooth)
    ["p3_train_mlp.py", "--dataset", "angle_mirror", "--model", "mlp", "--tag", "E2a_mirror"],
    ["p3_train_mlp.py", "--dataset", "angle_smooth", "--model", "mlp", "--tag", "E2b_smooth"],
    # E3: E1 input, model changed to LSTM
    ["p3_train_mlp.py", "--dataset", "angle_none", "--model", "lstm", "--tag", "E3_lstm"],
    # E4: raw coordinates + the 23 features together (MLP)
    ["p3_train_mlp.py", "--dataset", "both_none", "--model", "mlp", "--tag", "E4_both"],
    # E5: LSTM on raw coordinates
    ["p3_train_mlp.py", "--dataset", "raw_none", "--model", "lstm", "--tag", "E5_lstm_raw"],
    # E7: left/right-independent features, statistics over a 60-frame window, standardized input (MLP)
    ["p3_train_mlp.py", "--dataset", "sym_none_stats60", "--model", "mlp", "--standardize", "--tag", "E7_symstats"],
    # E8: E7 + occlusion post-processing (smooth)
    ["p3_train_mlp.py", "--dataset", "sym_smooth_stats60", "--model", "mlp", "--standardize", "--tag", "E8_symstats_smooth"],
]
for step in STEPS:
    print("\n>>>", " ".join(step))
    subprocess.run([sys.executable, str(ROOT / "scripts" / step[0]), *step[1:]], check=True)
print("\nAll done. See results/experiments.csv")
