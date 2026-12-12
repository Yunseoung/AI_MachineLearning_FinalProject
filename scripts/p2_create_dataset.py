
from pathlib import Path
import argparse
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# BlazePose left/right landmark pairs (nose = 0 has no partner)
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
            (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
MIRROR_INDEX = np.arange(33)
for a, b in LR_PAIRS:
    MIRROR_INDEX[a], MIRROR_INDEX[b] = b, a


def mirror_sequences(X):
    """Left-right mirror: negate x and swap left/right joints. X: (N, T, 99)."""
    pts = X.reshape(len(X), X.shape[1], 33, 3).copy()
    pts[..., 0] *= -1
    pts = pts[:, :, MIRROR_INDEX]
    return pts.reshape(X.shape)

def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)

TARGET_FPS = 30.0
MAX_GAP_SEC = 0.5


def segments_from_data(data, fps, resample=False):
    """
    data: (rows, 6) [frame, landmark, x, y, z, visibility] as saved by p1.
    Returns list of (segment (T,33,3), start_time_sec, fps_out).
    resample=False : baseline behaviour, detected frames simply concatenated.
    resample=True  : put detected frames on their real time axis (frame / fps),
                     linearly interpolate onto a TARGET_FPS grid, and split where
                     the pose was lost for more than MAX_GAP_SEC (no windows across it).
    """
    frames = np.unique(data[:, 0]).astype(int)
    pts = np.zeros((frames.max() + 1, 33, 3))
    pts[data[:, 0].astype(int), data[:, 1].astype(int)] = data[:, 2:5]
    pts = pts[frames]
    t = frames / fps
    if not resample:
        return [(pts, t[0], fps)]

    breaks = np.where(np.diff(t) > MAX_GAP_SEC)[0] + 1
    segments = []
    for idx in np.split(np.arange(len(t)), breaks):
        if len(idx) < 2:
            continue
        ts = t[idx]
        grid = np.arange(ts[0], ts[-1] + 1e-9, 1.0 / TARGET_FPS)
        flat = pts[idx].reshape(len(idx), -1)
        out = np.stack([np.interp(grid, ts, flat[:, k]) for k in range(flat.shape[1])], axis=1)
        segments.append((out.reshape(len(grid), 33, 3), ts[0], TARGET_FPS))
    return segments


def load_motion_segments(npz_path, resample=False):
    """Returns (segments, fps_out); each segment is (T, 33, 3)."""
    z = np.load(npz_path, allow_pickle=True)
    if not resample:   # keep the exact original baseline loader
        return [load_raw_keypoints(npz_path)], float(z["fps"])
    segs = segments_from_data(z["data"], float(z["fps"]), resample=True)
    return [seg for seg, _, _ in segs], TARGET_FPS


def create_sequences(motion):
    """
    motion: (T, 33, 3)
    return: (N, SEQ_LENGTH, 99)
    """
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    sequences = []

    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))

    return sequences


def split_video_paths(paths, rng):
    """
    Split by video, not by individual sequence.
    """
    paths = list(paths)
    rng.shuffle(paths)

    if len(paths) < 2:
        raise ValueError(
            "Each class needs at least two videos "
            "for train/validation splitting."
        )

    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)

    return paths[n_val:], paths[:n_val]


def build_dataset(mirror=False, resample=False):
    rng = np.random.default_rng(SEED)

    class_dirs = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_dir()
    )

    if not class_dirs:
        raise RuntimeError(f"No class folders found: {INPUT_DIR}")

    labels = {
        class_dir.name: i
        for i, class_dir in enumerate(class_dirs)
    }

    X_train, y_train = [], []
    X_val, y_val = [], []

    for class_dir in class_dirs:
        label = labels[class_dir.name]
        # paths = sorted(class_dir.glob("*.npy"))
        paths = sorted(class_dir.glob("*.npz"))

        train_paths, val_paths = split_video_paths(paths, rng)

        print(f"\nClass: {class_dir.name}")
        print(f"  Train videos: {len(train_paths)}")
        print(f"  Val videos:   {len(val_paths)}")

        for split, selected_paths in [
            ("train", train_paths),
            ("val", val_paths),
        ]:
            for path in selected_paths:
                segments, _ = load_motion_segments(path, resample)
                sequences = []
                for motion in segments:
                    sequences.extend(create_sequences(motion))

                if not sequences:
                    print(f"  Skipped (too short): {path.name}")
                    continue

                if split == "train":
                    X_train.extend(sequences)
                    y_train.extend([label] * len(sequences))
                else:
                    X_val.extend(sequences)
                    y_val.extend([label] * len(sequences))

    if not X_train or not X_val:
        raise RuntimeError(
            "No valid training or validation sequences were created."
        )

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)

    if mirror:  # augmentation on TRAIN only; val/test stay untouched
        X_train = np.concatenate([X_train, mirror_sequences(X_train)])
        y_train = np.concatenate([y_train, y_train])
        print("\nMirror augmentation: train windows doubled")
    print("Train windows per class:", np.bincount(y_train),
          "| Val:", np.bincount(y_val))

    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    # p5 / p4 read this so test videos get exactly the same preprocessing
    with open(OUTPUT_DIR / "preprocess.json", "w", encoding="utf-8") as f:
        json.dump({"mirror_train": mirror, "resample": resample,
                   "target_fps": TARGET_FPS, "seq_length": SEQ_LENGTH,
                   "stride": STRIDE}, f, indent=2)

    print("\nDataset created successfully!")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:  ", X_val.shape)
    print("y_val:  ", y_val.shape)
    print("Labels: ", labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mirror", action="store_true",
                        help="add left-right mirrored copies of train windows (Exp 1)")
    parser.add_argument("--resample", action="store_true",
                        help="resample every video to 30 fps, interpolate small gaps (Exp 2)")
    args = parser.parse_args()
    build_dataset(mirror=args.mirror, resample=args.resample)
