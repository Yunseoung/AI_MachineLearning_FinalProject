import os
import numpy as np
import pandas as pd
from glob import glob
from scipy.signal import butter, filtfilt
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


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


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq


# =====================================================================
# [Bonus] Additional post-processing (smoothing)
#   1) remove_spikes   : one-frame outliers -> interpolate
#   2) lowpass_filter  : Butterworth low-pass (zero-phase) -> remove jitter
#   3) ground_align    : lowest foot joint = floor, with a smooth floor offset
# =====================================================================
FPS = 30.0
FOOT_JOINTS = [27, 28, 29, 30, 31, 32]   # ankles, heels, toes


def remove_spikes(seq, fps=FPS, k=6.0):
    """
    A joint is a spike at frame t if it jumps in AND jumps back out
    (speed above median + k * MAD on both sides). Spikes are replaced
    by linear interpolation from the neighbouring good frames.
    """
    seq = seq.copy()
    T = len(seq)
    speed = np.linalg.norm(np.diff(seq, axis=0), axis=2) * fps      # (T-1,33)
    med = np.median(speed, axis=0)
    mad = np.median(np.abs(speed - med), axis=0) * 1.4826 + 1e-6
    jump = speed > (med + k * mad)                                    # (T-1,33)

    bad = np.zeros((T, 33), dtype=bool)
    bad[1:-1] = jump[:-1] & jump[1:]

    t = np.arange(T)
    for j in range(33):
        b = bad[:, j]
        if b.any():
            for d in range(3):
                seq[b, j, d] = np.interp(t[b], t[~b], seq[~b, j, d])
    return seq, int(bad.sum())


def lowpass_filter(seq, fps=FPS, cutoff=6.0, order=4):
    """Zero-phase Butterworth low-pass filter along time (no time delay)."""
    b, a = butter(order, cutoff / (fps / 2))
    return filtfilt(b, a, seq, axis=0)


def ground_align(seq, fps=FPS, cutoff=3.0):
    """
    Floor = lowest foot joint. The floor offset itself is smoothed so that
    foot jitter does not shake the whole body (problem of per-frame shifting).
    """
    seq = seq.copy()
    ground = seq[:, FOOT_JOINTS, 1].min(axis=1)                       # (T,)
    b, a = butter(2, cutoff / (fps / 2))
    ground_smooth = filtfilt(b, a, ground)
    seq[:, :, 1] -= ground_smooth[:, None]

    # small residual: lift the frame if a joint is still under the floor
    lowest = seq[:, :, 1].min(axis=1)
    seq[:, :, 1] -= np.minimum(lowest, 0)[:, None]
    return seq


def create_enhanced_target(raw_seq, fps=FPS):
    """raw (T,33,3) -> spike removal -> low-pass -> ground alignment."""
    seq, n_spikes = remove_spikes(raw_seq, fps)
    seq = lowpass_filter(seq, fps)
    seq = ground_align(seq, fps)
    print(f"[Bonus] spikes removed: {n_spikes} joint-frames")
    return seq


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        # Unity visualization is not used in this assignment
        # (the motion is checked with the viser viewer instead).
        # OUTPUT_PATH = (
        #         os.path.join(OUT_DIR,
        #         f"{base}_target.csv")
        #     )
        # export_unity_csv(target_seq,OUTPUT_PATH)

        # ---------------------------------------
        # 3) [Bonus] Enhanced post-processing
        # ---------------------------------------
        enhanced_seq = create_enhanced_target(raw_seq)
        enhanced_out_path = os.path.join(OUT_DIR, f"{base}_enhanced.npy")
        np.save(enhanced_out_path, enhanced_seq)
        print(f"Saved enhanced → {enhanced_out_path}")

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    # (original example file did not exist -> show the last processed file:
    #  left = provided method, right = enhanced (bonus))
    if len(paths) == 0:
        return
    vis = PoseViser(fps=30)
    print(raw_seq.shape, target_seq.shape, enhanced_seq.shape)
    print("Left: provided method  |  Right: enhanced (bonus)")
    vis.play_two_sequences(target_seq, enhanced_seq, offset=1.5)


if __name__ == "__main__":
    main()
