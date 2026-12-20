"""Keypoint loading, occlusion post-processing and hand-designed input features.

Coordinates: MediaPipe world landmarks (meters, origin at the hip center),
y is flipped when saved so that +y is up.
"""
import numpy as np
import pandas as pd

# MediaPipe Pose landmark indices
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_LEG = [25, 27, 29, 31]   # knee, ankle, heel, foot index
R_LEG = [26, 28, 30, 32]

VIS_THRESHOLD = 0.5


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_keypoints(path):
    """Returns motion (T, 33, 3) and visibility (T, 33).
    .npz: raw keypoints saved by p1 (rows of frame, landmark, x, y, z, visibility)
    .npy: processed keypoints (T, 33, 3) or (T, 33, 4) with visibility in the last column
    """
    path = str(path)
    if path.endswith(".npy"):
        arr = np.load(path)
        if arr.ndim == 3 and arr.shape[1:] == (33, 4):
            return arr[:, :, :3].astype(np.float32), arr[:, :, 3].astype(np.float32)
        if arr.ndim == 3 and arr.shape[1:] == (33, 3):
            return arr.astype(np.float32), np.ones(arr.shape[:2], np.float32)
        raise ValueError(f"Invalid keypoint shape: {arr.shape}")

    data = np.load(path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"]).astype(float)
    motion, vis = [], []
    for _, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        motion.append(group[["x", "y", "z"]].values)
        vis.append(group["visibility"].values)
    return np.asarray(motion, np.float32), np.asarray(vis, np.float32)


# ---------------------------------------------------------------------------
# Occlusion post-processing (side view: the far-side knee / foot is hidden and jitters)
# ---------------------------------------------------------------------------
def hidden_leg_frames(vis, thr=VIS_THRESHOLD):
    """Boolean masks (T,) : left leg hidden only, right leg hidden only."""
    vis_l = vis[:, [L_KNEE, L_ANKLE]].mean(1)
    vis_r = vis[:, [R_KNEE, R_ANKLE]].mean(1)
    return (vis_l < thr) & (vis_r >= thr), (vis_r < thr) & (vis_l >= thr)


def fix_occlusion_mirror(motion, vis, thr=VIS_THRESHOLD):
    """Method A (mirror): when one leg is hidden, rebuild it from the visible leg by
    reflecting the visible knee / ankle / heel / foot across the body's center plane
    (the plane through the hip center whose normal is the left-right hip axis).
    Both feet end up at the same height, i.e. both on the ground.
    Suits symmetric actions (squat); it erases the left-right difference of
    asymmetric actions (lunge, step-up), so compare it by experiment before using it."""
    out = motion.copy()
    left_hidden, right_hidden = hidden_leg_frames(vis, thr)
    center = (motion[:, L_HIP] + motion[:, R_HIP]) / 2.0
    normal = motion[:, R_HIP] - motion[:, L_HIP]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-8

    def reflect(p):  # p: (T, 3)
        d = ((p - center) * normal).sum(1, keepdims=True)
        return p - 2.0 * d * normal

    for hidden_mask, hidden, visible in [(left_hidden, L_LEG, R_LEG), (right_hidden, R_LEG, L_LEG)]:
        for h, v in zip(hidden, visible):
            out[hidden_mask, h] = reflect(motion[:, v])[hidden_mask]
    return out, int(left_hidden.sum() + right_hidden.sum())


def fix_occlusion_smooth(motion, vis, thr=VIS_THRESHOLD, kernel=5):
    """Method B (smooth): keep the hidden leg, only remove the jitter.
    For each leg joint, frames with low visibility are replaced by linear interpolation
    between the nearest visible frames, then a median filter is applied over time.
    Does not assume the action is symmetric."""
    out = motion.copy()
    T = len(motion)
    idx = np.arange(T)
    fixed = 0
    half = kernel // 2
    for j in L_LEG + R_LEG:
        low = vis[:, j] < thr
        if low.any() and (~low).sum() >= 2:
            for d in range(3):
                out[low, j, d] = np.interp(idx[low], idx[~low], motion[~low, j, d])
        if low.any():
            padded = np.pad(out[:, j], ((half, half), (0, 0)), mode="edge")
            med = np.stack([np.median(padded[t:t + kernel], axis=0) for t in range(T)])
            out[low, j] = med[low]
            fixed += int(low.sum())
    return out, fixed


def apply_occlusion_fix(motion, vis, method="none"):
    if method == "mirror":
        return fix_occlusion_mirror(motion, vis)
    if method == "smooth":
        return fix_occlusion_smooth(motion, vis)
    return motion, 0


# ---------------------------------------------------------------------------
# Input features
# ---------------------------------------------------------------------------
def _angle(a, b, c):
    """Angle at joint b (degrees / 180 -> 0..1). 0.5 means 90 degrees."""
    u, w = a - b, c - b
    cos = (u * w).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(w, axis=-1) + 1e-8)
    return np.arccos(np.clip(cos, -1.0, 1.0)) / np.pi


def body_axes(motion):
    """Per-frame body axes: lateral (person's left -> right, horizontal),
    up (world +y), forward (the direction the body faces, horizontal)."""
    lateral = motion[:, R_HIP] - motion[:, L_HIP] + motion[:, R_SHOULDER] - motion[:, L_SHOULDER]
    lateral[:, 1] = 0.0
    lateral /= np.linalg.norm(lateral, axis=1, keepdims=True) + 1e-8
    up = np.zeros_like(lateral)
    up[:, 1] = 1.0
    forward = np.cross(lateral, up)
    return lateral, up, forward


FEATURE_NAMES = [
    "knee_angle_L", "knee_angle_R",          # lunge: both near 90 deg / squat: both bend together
    "hip_angle_L", "hip_angle_R",
    "elbow_angle_L", "elbow_angle_R",
    "arm_raise_L", "arm_raise_R",            # jumping jack: arms go up
    "ankle_height_L", "ankle_height_R",      # vertical position of each foot below the hip
    "foot_height_diff",                      # step-up: one foot leaves the ground / lunge, squat: both on the ground
    "ankle_lateral_L", "ankle_lateral_R",    # side step: feet move left-right
    "ankle_forward_L", "ankle_forward_R",    # lunge: feet split front-back
    "stance_width", "stance_depth",
    "wrist_height_L", "wrist_height_R",
    "vel_lateral_L", "vel_lateral_R",        # left-right foot speed (side step)
    "vel_height_L", "vel_height_R",          # up-down foot speed (step-up)
]


def extract_features(motion):
    """motion (T, 33, 3) -> features (T, 23). Angles and body-frame offsets do not
    depend on where the camera is, unlike raw x/y/z coordinates."""
    J = lambda i: motion[:, i]
    hip = (J(L_HIP) + J(R_HIP)) / 2.0
    shoulder = (J(L_SHOULDER) + J(R_SHOULDER)) / 2.0
    torso = float(np.linalg.norm(shoulder - hip, axis=1).mean()) + 1e-8
    lateral, up, forward = body_axes(motion)

    def offset(i, axis):
        return ((J(i) - hip) * axis).sum(1) / torso

    lat_l, lat_r = offset(L_ANKLE, lateral), offset(R_ANKLE, lateral)
    fwd_l, fwd_r = offset(L_ANKLE, forward), offset(R_ANKLE, forward)
    h_l, h_r = offset(L_ANKLE, up), offset(R_ANKLE, up)
    vel = lambda x: np.diff(x, prepend=x[:1])

    feats = [
        _angle(J(L_HIP), J(L_KNEE), J(L_ANKLE)), _angle(J(R_HIP), J(R_KNEE), J(R_ANKLE)),
        _angle(J(L_SHOULDER), J(L_HIP), J(L_KNEE)), _angle(J(R_SHOULDER), J(R_HIP), J(R_KNEE)),
        _angle(J(L_SHOULDER), J(L_ELBOW), J(L_WRIST)), _angle(J(R_SHOULDER), J(R_ELBOW), J(R_WRIST)),
        _angle(J(L_HIP), J(L_SHOULDER), J(L_ELBOW)), _angle(J(R_HIP), J(R_SHOULDER), J(R_ELBOW)),
        h_l, h_r,
        np.abs(h_l - h_r),
        lat_l, lat_r,
        fwd_l, fwd_r,
        np.abs(lat_l - lat_r), np.abs(fwd_l - fwd_r),
        offset(L_WRIST, up), offset(R_WRIST, up),
        vel(lat_l), vel(lat_r),
        vel(h_l), vel(h_r),
    ]
    return np.stack(feats, axis=1).astype(np.float32)


def symmetric_features(feats):
    """Make the features independent of which leg (or arm) is used.
    A lunge with the left leg in front and one with the right leg in front should look the same,
    so each left/right pair is replaced by (smaller value, larger value).
    Sideways positions and speeds are replaced by their sizes (absolute values)."""
    idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    f = feats.copy()
    for base in ["knee_angle", "hip_angle", "elbow_angle", "arm_raise", "ankle_height", "ankle_forward", "wrist_height"]:
        a, b = idx[base + "_L"], idx[base + "_R"]
        lo, hi = np.minimum(feats[:, a], feats[:, b]), np.maximum(feats[:, a], feats[:, b])
        f[:, a], f[:, b] = lo, hi
    for base in ["ankle_lateral", "vel_lateral", "vel_height"]:
        a, b = idx[base + "_L"], idx[base + "_R"]
        x, y = np.abs(feats[:, a]), np.abs(feats[:, b])
        f[:, a], f[:, b] = np.minimum(x, y), np.maximum(x, y)
    return f


def make_windows(frames, seq_length=30, stride=15, aggregate="none"):
    """frames (T, D) -> list of windows.
    aggregate='none'  : each window is (seq_length, D), the frames in order
    aggregate='stats' : each window is (1, 4*D) = mean, std, min, max of every feature over the window.
                        This describes the whole repetition (how deep the knees bend at most, how far the
                        feet split ...) and does not depend on where in the window the motion happens."""
    wins = [frames[s:s + seq_length] for s in range(0, len(frames) - seq_length + 1, stride)]
    if aggregate == "stats":
        wins = [np.concatenate([w.mean(0), w.std(0), w.min(0), w.max(0)])[None].astype(np.float32) for w in wins]
    return wins


def make_input(motion, features="raw"):
    """features='raw'   -> (T, 99) x/y/z of 33 joints (baseline)
       features='angle' -> (T, 23) joint angles + body-frame foot features"""
    if features == "raw":
        return motion.reshape(len(motion), -1).astype(np.float32)
    if features == "angle":
        return extract_features(motion)
    if features == "sym":    # (T, 23) left/right-independent version of the angle features
        return symmetric_features(extract_features(motion))
    if features == "both":   # (T, 122): raw coordinates + hand-designed features
        return np.concatenate([motion.reshape(len(motion), -1), extract_features(motion)], axis=1).astype(np.float32)
    raise ValueError(f"Unknown features: {features}")
