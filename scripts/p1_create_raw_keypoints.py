"""
Step 1 – Data acquisition (Final Project)

Reads every row of data/sources.csv, gets the video (YouTube download for training,
or a local self-filmed file in data/test_videos/ for testing), runs MediaPipe BlazePose
and saves 3D world keypoints. Rows whose local video does not exist yet are skipped.

  split=train -> data/raw_keypoints/<label>/<name>.npz   (train / val)
  split=test  -> data/test_keypoints/<label>/<name>.npz  (self-filmed test videos)
  split=extra -> data/extra_keypoints/<label>/<name>.npz (failure analysis only)

npz contents
  data   : (N, 6) rows [frame, landmark, x, y, z, visibility]  (same format as Assignment 3)
  fps    : original video fps (videos differ: 24 / 25 / 30 / 60 -> resampled to 30 fps in p2 --resample)
  source : URL or local path

Usage (run inside final_project/)
  python scripts/p1_create_raw_keypoints.py                  # process rows not done yet
  python scripts/p1_create_raw_keypoints.py --download-only  # only download videos
  python scripts/p1_create_raw_keypoints.py --overwrite      # re-extract everything
  python scripts/p1_create_raw_keypoints.py --only test_squat_front test_lunge_front
"""

import os
import sys
import argparse

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from pytubefix import YouTube

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")       # YouTube downloads (not uploaded)

OUT_SUBDIRS = {"train": "raw_keypoints", "test": "test_keypoints", "extra": "extra_keypoints"}


def load_sources(csv_path):
    df = pd.read_csv(csv_path, comment="#", dtype=str).fillna("")
    for col in ["session", "distance"]:
        if col not in df.columns:
            df[col] = ""
    for col in ["split", "label", "name", "source"]:
        if (df[col] == "").any():
            raise ValueError(f"sources.csv: empty '{col}' column")
    if df["name"].duplicated().any():
        raise ValueError(f"sources.csv: duplicated names {df[df['name'].duplicated()]['name'].tolist()}")
    return df


def get_video(row):
    """Return a local video path (download YouTube videos once)."""
    src = row["source"]
    if not src.startswith("http"):
        path = os.path.join(ROOT, src)
        if not os.path.exists(path):
            raise FileNotFoundError(f"not filmed yet? ({src})")
        return path

    os.makedirs(os.path.join(RAW_VIDEO_DIR, row["label"]), exist_ok=True)
    path = os.path.join(RAW_VIDEO_DIR, row["label"], f"{row['name']}.mp4")
    if os.path.exists(path):
        return path

    yt = YouTube(src)
    stream = yt.streams.get_highest_resolution()            # progressive mp4 (video + audio)
    if stream is None:
        stream = yt.streams.filter(file_extension="mp4").order_by("resolution").desc().first()
    stream.download(output_path=os.path.dirname(path), filename=os.path.basename(path))
    print(f"  🎬 downloaded ({stream.resolution}) -> {os.path.relpath(path, ROOT)}")
    return path


def extract_3d_keypoints(video_path, start_sec=None, end_sec=None):
    """MediaPipe BlazePose world landmarks for every frame in [start_sec, end_sec]."""
    # A NEW model per video: with static_image_mode=False the tracker keeps state,
    # so sharing one model across videos would leak the previous video's pose.
    pose_model = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # Phone videos store their rotation as metadata (e.g. 180 deg); OpenCV here does
    # not apply it automatically, so rotate frames ourselves.
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    rotation = int(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0) % 360
    rotate_code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                   270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rotation)
    start_frame = int(round(start_sec * fps)) if start_sec is not None else 0
    end_frame = int(round(end_sec * fps)) if end_sec is not None else None
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    rows, frame_idx, n_detected = [], 0, 0
    while True:
        if end_frame is not None and start_frame + frame_idx >= end_frame:
            break
        ret, frame = cap.read()
        if not ret:
            break
        if rotate_code is not None:
            frame = cv2.rotate(frame, rotate_code)
        res = pose_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            n_detected += 1
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                rows.append([frame_idx, i, lm.x, -lm.y, lm.z, lm.visibility])  # flip y (up = +)
        frame_idx += 1

    cap.release()
    pose_model.close()
    return np.asarray(rows, dtype=np.float64), fps, frame_idx, n_detected


def to_float(s):
    return float(s) if s != "" else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--only", nargs="*", help="process only these names")
    ap.add_argument("--sources", default="data/sources.csv", help="source list (relative to final_project/)")
    ap.add_argument("--out-root", default="data", help="output root folder (relative to final_project/)")
    args = ap.parse_args()

    out_root = os.path.join(ROOT, args.out_root)
    OUT_DIRS = {k: os.path.join(out_root, v) for k, v in OUT_SUBDIRS.items()}
    SUMMARY_CSV = os.path.join(out_root, "keypoints_summary.csv")

    sources = load_sources(os.path.join(ROOT, args.sources))
    sources = sources[sources["split"].isin(OUT_DIRS)]          # spare / excluded: documented, not used
    if args.only:
        sources = sources[sources["name"].isin(args.only)]

    summary = []
    if os.path.exists(SUMMARY_CSV):
        summary = pd.read_csv(SUMMARY_CSV).to_dict("records")

    for _, row in sources.iterrows():
        print(f"[{row['split']}/{row['label']}] {row['name']}")
        out_dir = os.path.join(OUT_DIRS[row["split"]], row["label"])
        out_path = os.path.join(out_dir, f"{row['name']}.npz")

        try:
            video_path = get_video(row)
        except Exception as e:                                   # deleted / private / blocked
            print(f"  ❌ cannot get video: {e}")
            continue
        if args.download_only:
            continue
        if os.path.exists(out_path) and not args.overwrite:
            print("  (already extracted, skip)")
            continue

        start, end = to_float(row["start_sec"]), to_float(row["end_sec"])
        data, fps, n_frames, n_det = extract_3d_keypoints(video_path, start, end)
        os.makedirs(out_dir, exist_ok=True)
        np.savez(out_path, data=data, fps=fps, source=row["source"])

        ratio = n_det / max(n_frames, 1)
        print(f"  📌 {n_frames} frames @ {fps:.1f} fps ({n_frames / fps:.1f}s), "
              f"pose detected {ratio * 100:.0f}% -> {os.path.relpath(out_path, ROOT)}")

        summary = [s for s in summary if s["name"] != row["name"]]
        summary.append({
            "split": row["split"], "label": row["label"], "name": row["name"],
            "session": row["session"], "distance": row["distance"],
            "fps": round(fps, 2), "frames": n_frames, "seconds": round(n_frames / fps, 1),
            "detected_ratio": round(ratio, 3), "source": row["source"],
        })

    if summary:
        pd.DataFrame(summary).sort_values(["split", "label", "name"]).to_csv(
            SUMMARY_CSV, index=False, encoding="utf-8-sig")
        print(f"\nSummary -> {os.path.relpath(SUMMARY_CSV, ROOT)}")


if __name__ == "__main__":
    main()
