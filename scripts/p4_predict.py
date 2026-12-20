"""Step 4. Predict on an unseen input and make the demo video

A) From a video (demo): draws the skeleton, the predicted action and its confidence on every frame.
   With --true, the label is green when correct and red when wrong.
     python scripts/p4_predict.py --checkpoint checkpoints/best_E1_angle.pth --video data/test_videos/lunge/my_lunge.mp4 --true lunge
   Output: output/<video>_pred.mp4

B) From a keypoint file (no video needed, works from the repository alone):
     python scripts/p4_predict.py --checkpoint checkpoints/best_E1_angle.pth --keypoints data/test_keypoints/lunge/znEIXTGPCV0.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from p3_train_mlp import build_model
from utils.features import apply_occlusion_fix, load_keypoints, make_input, make_windows

POSE_CONNECTIONS = [(11, 12), (12, 14), (14, 16), (11, 13), (13, 15), (11, 23), (12, 24), (23, 24),
                    (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32)]


def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["model"], ckpt.get("model_seq_length", ckpt["seq_length"]), ckpt["feature_size"],
                        len(ckpt["class_names"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def predict_windows(model, ckpt, motion, vis):
    """motion (T, 33, 3) -> probabilities (N windows, classes). Same preprocessing as training."""
    motion, _ = apply_occlusion_fix(motion, vis, ckpt["occlusion"])
    frames = make_input(motion, ckpt["features"])
    L, S = ckpt["seq_length"], ckpt["stride"]
    windows = make_windows(frames, L, S, ckpt.get("aggregate", "none"))
    if not windows:
        raise ValueError(f"Fewer than {L} frames with a detected person.")
    X = torch.tensor(np.stack(windows), dtype=torch.float32)
    with torch.no_grad():
        return torch.softmax(model(X), dim=1).numpy()


def print_summary(name, prob, class_names):
    avg = prob.mean(0)
    print(f"\nInput: {name}   windows: {len(prob)}")
    for c, p in zip(class_names, avg):
        print(f"  {c}: {p:.4f}")
    print(f"Predicted action: {class_names[int(avg.argmax())]} (confidence {avg.max():.2f})")


def run_keypoints(args, model, ckpt):
    motion, vis = load_keypoints(args.keypoints)
    prob = predict_windows(model, ckpt, motion, vis)
    print_summary(Path(args.keypoints).name, prob, ckpt["class_names"])


def run_video(args, model, ckpt):
    import cv2
    from utils.pose import PoseExtractor, detect_rotation, open_video, rotate_frame

    class_names = ckpt["class_names"]
    rotation = detect_rotation(args.video)     # same orientation fix as in p1
    cap = open_video(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = h = None

    # pass 1: keypoints of every frame
    pose = PoseExtractor()
    world, image, frame_idx = [], {}, 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = rotate_frame(frame, rotation)
        h, w = frame.shape[:2]
        wl, im = pose.process(frame, frame_idx * 1000.0 / fps)
        if wl is not None:
            image[frame_idx] = (im, len(world))   # 2D points, index among detected frames
            world.append(wl)
        frame_idx += 1
    pose.close()
    cap.release()
    if not world:
        sys.exit("No person detected in the video.")
    world = np.stack(world)
    prob = predict_windows(model, ckpt, world[:, :, :3], world[:, :, 3])
    print_summary(Path(args.video).name, prob, class_names)

    # pass 2: draw
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"{Path(args.video).stem}_pred.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    cap = open_video(args.video)
    scale = max(w, h) / 1000.0
    S = ckpt["stride"]
    label, conf, frame_idx, wrong_frames = "...", 0.0, 0, 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = rotate_frame(frame, rotation)
        if frame_idx in image:
            im, k = image[frame_idx]
            pts = [(int(x * w), int(y * h)) for x, y in im]
            for a, b in POSE_CONNECTIONS:
                cv2.line(frame, pts[a], pts[b], (255, 200, 50), max(2, int(3 * scale)))
            win = int(np.clip(k // S - 1, 0, len(prob) - 1))   # a window that contains this frame
            label, conf = class_names[int(prob[win].argmax())], float(prob[win].max())
        color = (255, 255, 255)
        if args.true and label != "...":
            correct = label == args.true
            color = (0, 200, 0) if correct else (0, 0, 255)
            wrong_frames += 0 if correct else 1
        bar = int(80 * scale)
        cv2.rectangle(frame, (0, 0), (w, bar), (0, 0, 0), -1)
        cv2.putText(frame, f"Pred: {label}  {conf:.0%}", (int(15 * scale), int(52 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3 * scale, color, max(2, int(3 * scale)))
        if args.true:
            cv2.rectangle(frame, (0, bar), (w, int(bar * 1.6)), (0, 0, 0), -1)
            cv2.putText(frame, f"True: {args.true}", (int(15 * scale), int(bar * 1.45)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale, (255, 255, 255), max(1, int(2 * scale)))
        # confidence bar
        cv2.rectangle(frame, (0, h - int(14 * scale)), (int(w * conf), h), color, -1)
        writer.write(frame)
        frame_idx += 1
    cap.release()
    writer.release()
    if args.true:
        print(f"frames shown as wrong: {wrong_frames}/{frame_idx}")
    print("saved ->", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--video", default=None)
    ap.add_argument("--keypoints", default=None)
    ap.add_argument("--true", default=None, help="true class name (optional)")
    args = ap.parse_args()
    model, ckpt = load_checkpoint(args.checkpoint)
    if args.true and args.true not in ckpt["class_names"]:
        sys.exit(f"--true must be one of {ckpt['class_names']}")
    if args.video:
        run_video(args, model, ckpt)
    elif args.keypoints:
        run_keypoints(args, model, ckpt)
    else:
        sys.exit("Give --video or --keypoints.")


if __name__ == "__main__":
    main()
