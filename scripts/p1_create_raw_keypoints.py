"""Step 1. Videos -> MediaPipe 3D keypoints (.npz)

Two ways to add videos (both can be used together):
  A) Put your own video files in
       data/raw_videos/<class>/    (training / validation)
       data/test_videos/<class>/   (test: filmed by you, never used for training)
  B) List YouTube links in data/urls.json; they are downloaded into the same folders.

Classes = folder names: side_step, step_up, lunge, squat, jumping_jack

Run:  python scripts/p1_create_raw_keypoints.py
Output: data/raw_keypoints/<class>/<video>.npz, data/test_keypoints/<class>/<video>.npz
        rows of (frame, landmark, x, y, z, visibility), same format as the starter code
        results/extraction_log.json (frames and detection ratio per video)
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.pose import PoseExtractor, detect_rotation, open_video, rotate_frame

VIDEO_DIRS = {"train": ROOT / "data" / "raw_videos", "test": ROOT / "data" / "test_videos"}
KEYPOINT_DIRS = {"train": ROOT / "data" / "raw_keypoints", "test": ROOT / "data" / "test_keypoints"}
URLS_PATH = ROOT / "data" / "urls.json"
RESULTS = ROOT / "results"
VIDEO_EXT = {".mp4", ".mov", ".avi", ".m4v", ".mkv"}


def download_youtube(url, out_dir):
    from pytubefix import YouTube
    yt = YouTube(url)
    out_path = out_dir / f"{yt.video_id}.mp4"
    if out_path.exists():
        return out_path
    out_dir.mkdir(parents=True, exist_ok=True)
    # video-only H.264 stream, 720p or lower (audio is not needed, OpenCV reads H.264 reliably)
    streams = yt.streams.filter(file_extension="mp4", only_video=True)
    good = [s for s in streams if s.video_codec and s.video_codec.startswith("avc1")
            and s.resolution and int(s.resolution[:-1]) <= 720]
    good.sort(key=lambda s: int(s.resolution[:-1]), reverse=True)
    stream = good[0] if good else yt.streams.filter(file_extension="mp4").first()
    if stream is None:
        raise RuntimeError("no mp4 stream available")
    stream.download(output_path=str(out_dir), filename=out_path.name)
    return out_path


def extract_3d_keypoints(video_path, out_path):
    rotation = detect_rotation(video_path)     # phone videos can be read lying on the side
    cap = open_video(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pose = PoseExtractor()
    rows, frame_idx, detected = [], 0, 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        world, _ = pose.process(rotate_frame(frame, rotation), frame_idx * 1000.0 / fps)
        if world is not None:
            detected += 1
            for i, (x, y, z, v) in enumerate(world):
                rows.append([frame_idx, i, x, y, z, v])
        frame_idx += 1
    cap.release()
    pose.close()
    if detected == 0:
        raise RuntimeError("no person detected")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, data=np.asarray(rows, dtype=np.float64))
    return {"frames": frame_idx, "detected": detected, "fps": round(float(fps), 2), "rotation": rotation}


def main():
    log_path = RESULTS / "extraction_log.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}

    # B) download the links in data/urls.json
    if URLS_PATH.exists():
        urls = json.loads(URLS_PATH.read_text(encoding="utf-8"))
        for cls, splits in urls.items():
            for split in ("train", "test"):
                for url in splits.get(split, []):
                    try:
                        path = download_youtube(url, VIDEO_DIRS[split] / cls)
                        log.setdefault(f"{split}/{cls}/{path.stem}", {})["source"] = url
                    except Exception as e:
                        print(f"[download failed] {url}: {e}")

    # A) + B) extract keypoints from every video file that has no keypoint file yet
    for split in ("train", "test"):
        if not VIDEO_DIRS[split].exists():
            continue
        for class_dir in sorted(p for p in VIDEO_DIRS[split].iterdir() if p.is_dir()):
            for video in sorted(p for p in class_dir.iterdir() if p.suffix.lower() in VIDEO_EXT):
                out_path = KEYPOINT_DIRS[split] / class_dir.name / f"{video.stem}.npz"
                key = f"{split}/{class_dir.name}/{video.stem}"
                if out_path.exists():
                    continue
                try:
                    info = extract_3d_keypoints(video, out_path)
                except Exception as e:
                    print(f"[extract failed] {key}: {e}")
                    continue
                entry = log.setdefault(key, {})
                entry.setdefault("source", "filmed by me")
                entry.update(info)
                ratio = info["detected"] / max(info["frames"], 1)
                note = "" if ratio >= 0.8 else "  <- low detection: keep the whole body in frame"
                rot = "" if info["rotation"] == "none" else f", rotated {info['rotation']}"
                print(f"{key}: {info['frames']} frames, detected {ratio:.0%}{rot}{note}")

    RESULTS.mkdir(exist_ok=True)
    log_path.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"log -> {log_path}")


if __name__ == "__main__":
    main()
