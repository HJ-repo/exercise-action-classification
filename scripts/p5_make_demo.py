"""Step 5. Demo video: runs p4 on every test video and joins the results into one MP4.

The true class is taken from the folder name (data/test_videos/<class>/...), so the label is
green when the prediction is correct and red when it is wrong.

Run:  python scripts/p5_make_demo.py --checkpoint checkpoints/best_E4_both.pth
Output: output/demo.mp4   (submit on E-class; do not upload it to GitHub)
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import p4_predict

W, H, FPS = 720, 1280, 30
VIDEO_EXT = {".mp4", ".mov", ".avi", ".m4v", ".mkv"}


def fit(frame):
    """Resize with the aspect ratio kept and pad with black to W x H."""
    h, w = frame.shape[:2]
    s = min(W / w, H / h)
    resized = cv2.resize(frame, (int(w * s), int(h * s)))
    canvas = np.zeros((H, W, 3), np.uint8)
    y, x = (H - resized.shape[0]) // 2, (W - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


def title_card(class_names):
    card = np.zeros((H, W, 3), np.uint8)
    cv2.putText(card, "Exercise action classification", (40, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    for i, c in enumerate(class_names):
        cv2.putText(card, f"- {c}", (80, 420 + 80 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 220, 120), 3)
    cv2.putText(card, "green = correct, red = wrong", (40, H - 200), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
    return card


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--max-seconds", type=float, default=30.0, help="longest part taken from one video")
    args = ap.parse_args()

    model, ckpt = p4_predict.load_checkpoint(args.checkpoint)
    videos = sorted(p for p in (ROOT / "data" / "test_videos").glob("*/*") if p.suffix.lower() in VIDEO_EXT)
    if not videos:
        sys.exit("No videos in data/test_videos/<class>/")

    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    writer = cv2.VideoWriter(str(out_dir / "demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    card = title_card(ckpt["class_names"])
    for _ in range(FPS * 3):
        writer.write(card)

    total = FPS * 3
    for video in videos:
        true = video.parent.name
        if true not in ckpt["class_names"]:
            continue
        p4_predict.run_video(argparse.Namespace(video=str(video), true=true), model, ckpt)
        cap = cv2.VideoCapture(str(out_dir / f"{video.stem}_pred.mp4"))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
        limit, n = int(args.max_seconds * src_fps), 0
        while n < limit:
            ret, frame = cap.read()
            if not ret:
                break
            writer.write(fit(frame))
            n += 1
        cap.release()
        total += n
    writer.release()
    print(f"\nsaved -> output/demo.mp4  (about {total / FPS:.0f} seconds; the demo must be 1 to 3 minutes)")


if __name__ == "__main__":
    main()
