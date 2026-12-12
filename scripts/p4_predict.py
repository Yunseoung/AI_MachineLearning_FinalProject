"""
Run the final model on a video and write an annotated MP4.

    python scripts/p4_predict.py --video data/test_videos/squat_test.mp4 --label squat

Pipeline (same preprocessing as training, read from data/dataset/preprocess.json):
  video -> MediaPipe 3D world keypoints (p1) -> 30 fps resampling (p2)
        -> 30-frame windows, stride 15 (1.0 s windows every 0.5 s)
        -> model softmax per window
Display unit: every video frame shows the average softmax of the (up to two)
windows that contain that frame, so the label changes every 0.5 s.
On screen: predicted label + confidence bars, ground truth (if given),
green frame = correct, red frame = wrong, and a timeline of all predictions.
"""
from pathlib import Path
from importlib import import_module
import argparse
import json
import subprocess
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
p2 = import_module("p2_create_dataset")
load_model = import_module("p3_train_mlp").load_model

DATASET_DIR = ROOT / "data" / "dataset"
FINAL_EXP, FINAL_SEED = "exp3_cnn", 1          # chosen by validation accuracy

OUT_W, OUT_H, OUT_FPS = 1280, 720, 30
TIMELINE_H = 46
COLORS = {"jumping_jack": (235, 140, 40),       # BGR
          "lunge": (40, 160, 245),
          "squat": (90, 200, 90)}
GREEN, RED, YELLOW, WHITE, GRAY = (60, 200, 60), (40, 40, 230), (0, 215, 255), (255, 255, 255), (130, 130, 130)
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ----------------------------------------------------------------------------- prediction
def predict_windows(data, fps, exp=FINAL_EXP, seed=FINAL_SEED):
    """Keypoint rows (p1 format) -> window start times, window duration, softmax, class names."""
    labels = json.load(open(DATASET_DIR / "labels.json", encoding="utf-8"))
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    prep = json.load(open(DATASET_DIR / "preprocess.json"))

    X, starts, dur = [], [], None
    for seg, t0, f in p2.segments_from_data(data, fps, resample=prep["resample"]):
        seqs = p2.create_sequences(seg)
        X.extend(seqs)
        starts.extend(t0 + np.arange(len(seqs)) * p2.STRIDE / f)
        dur = p2.SEQ_LENGTH / f
    if not X:
        raise RuntimeError("Video too short or no pose detected.")
    X = torch.tensor(np.asarray(X, dtype=np.float32))
    model = load_model(exp, seed, X.shape[1], X.shape[2], len(names))
    with torch.no_grad():
        probs = torch.softmax(model(X), dim=1).numpy()
    return np.asarray(starts), dur, probs, names


def probs_at(t, starts, dur, probs):
    mask = (starts <= t) & (t < starts + dur)
    return probs[mask].mean(0) if mask.any() else None


def get_keypoints(video, start, end, keypoints=None):
    if keypoints:                       # reuse keypoints already extracted by p1
        z = np.load(keypoints, allow_pickle=True)
        return z["data"], float(z["fps"])
    p1 = import_module("p1_create_raw_keypoints")
    data, fps, n, n_det = p1.extract_3d_keypoints(str(video), start, end)
    print(f"  extracted {n} frames, pose detected {n_det / max(n, 1):.0%}")
    return data, fps


# ----------------------------------------------------------------------------- drawing
def open_video(video):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    rot = int(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0) % 360
    code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rot)
    return cap, code


def letterbox(frame, w, h):
    fh, fw = frame.shape[:2]
    s = min(w / fw, h / fh)
    img = cv2.resize(frame, (int(fw * s), int(fh * s)))
    canvas = np.zeros((h, w, 3), np.uint8)
    y, x = (h - img.shape[0]) // 2, (w - img.shape[1]) // 2
    canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
    return canvas


def panel(img, x, y, w, h, alpha=0.6):
    roi = img[y:y + h, x:x + w]
    img[y:y + h, x:x + w] = (roi * (1 - alpha)).astype(np.uint8)


def draw_frame(frame, t, duration, label, title, starts, dur, probs, names, timeline):
    img = letterbox(frame, OUT_W, OUT_H - TIMELINE_H)
    img = np.vstack([img, np.zeros((TIMELINE_H, OUT_W, 3), np.uint8)])
    p = probs_at(t, starts, dur, probs)

    # prediction panel (top-left)
    panel(img, 0, 0, 430, 205)
    if p is None:
        cv2.putText(img, "PRED: - (waiting for 1 s window)", (15, 45), FONT, 0.7, GRAY, 2)
        border = GRAY
    else:
        k = int(p.argmax())
        pred = names[k]
        cv2.putText(img, f"PRED: {pred.upper()}", (15, 48), FONT, 1.15, COLORS[pred], 3)
        for i, n in enumerate(names):
            yy = 80 + i * 40
            cv2.putText(img, n, (15, yy + 20), FONT, 0.6, WHITE, 1)
            cv2.rectangle(img, (160, yy), (160 + 200, yy + 26), GRAY, 1)
            cv2.rectangle(img, (160, yy), (160 + int(200 * p[i]), yy + 26), COLORS[n], -1)
            cv2.putText(img, f"{p[i]:.2f}", (368, yy + 20), FONT, 0.6, WHITE, 1)
        if label in names:
            border = GREEN if pred == label else RED
        else:
            border = YELLOW

    # ground truth / clip info (top-right)
    panel(img, OUT_W - 470, 0, 470, 95)
    gt = label if label in names else f"{label} (untrained)"
    cv2.putText(img, f"TRUE: {gt}", (OUT_W - 455, 38), FONT, 0.75, WHITE, 2)
    cv2.putText(img, title, (OUT_W - 455, 75), FONT, 0.55, (200, 200, 200), 1)

    if border == RED:
        cv2.putText(img, "WRONG", (OUT_W // 2 - 90, 70), FONT, 1.8, RED, 5)
    elif border == YELLOW:
        cv2.putText(img, "UNKNOWN ACTION", (OUT_W // 2 - 190, 70), FONT, 1.3, YELLOW, 4)
    cv2.rectangle(img, (0, 0), (OUT_W - 1, OUT_H - TIMELINE_H - 1), border, 8)

    # timeline (bottom): predicted class colour over the whole clip, red marks = wrong
    y0 = OUT_H - TIMELINE_H
    img[y0 + 6:y0 + 30, :] = timeline
    x = int(t / duration * (OUT_W - 1))
    cv2.line(img, (x, y0 + 2), (x, OUT_H - 2), WHITE, 3)
    cv2.putText(img, f"{t:5.1f}s", (min(x + 6, OUT_W - 70), OUT_H - 4), FONT, 0.45, WHITE, 1)
    return img


def build_timeline(duration, label, starts, dur, probs, names):
    bar = np.zeros((24, OUT_W, 3), np.uint8)
    for x in range(OUT_W):
        p = probs_at(x / OUT_W * duration, starts, dur, probs)
        if p is None:
            bar[:, x] = (40, 40, 40)
            continue
        pred = names[int(p.argmax())]
        bar[:16, x] = COLORS[pred]
        if label in names and pred != label:
            bar[16:, x] = RED
    return bar


def render_clip(writer, video, label, title, start=None, end=None, keypoints=None,
                exp=FINAL_EXP, seed=FINAL_SEED):
    data, fps = get_keypoints(video, start, end, keypoints)
    starts, dur, probs, names = predict_windows(data, fps, exp, seed)

    cap, rot = open_video(video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    s0 = start or 0.0
    duration = (end if end is not None else n_src / src_fps) - s0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(s0 * src_fps)))
    timeline = build_timeline(duration, label, starts, dur, probs, names)

    src_idx, frame = -1, None
    wrong = 0
    n_out = int(duration * OUT_FPS)
    for k in range(n_out):
        t = k / OUT_FPS
        want = int(t * src_fps)
        while src_idx < want:                     # step through source frames in time
            ok, f = cap.read()
            if not ok:
                break
            frame = cv2.rotate(f, rot) if rot is not None else f
            src_idx += 1
        if frame is None:
            break
        img = draw_frame(frame, t, duration, label, title, starts, dur, probs, names, timeline)
        writer.write(img)
    cap.release()

    pred = probs.argmax(1)
    if label in names:
        wrong = int((pred != names.index(label)).sum())
    video_pred = names[int(probs.mean(0).argmax())]
    print(f"  {Path(video).name}: {len(pred)} windows, wrong {wrong}, "
          f"video-level prediction = {video_pred}")
    return duration


def to_h264(src, dst):
    """Re-encode OpenCV's mp4v output to H.264 so it plays everywhere."""
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(dst)], check=True)
    Path(src).unlink()


def open_writer(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), OUT_FPS, (OUT_W, OUT_H))


def main():
    ap = argparse.ArgumentParser(description="Annotate a video with the model's predictions.")
    ap.add_argument("--video", required=True)
    ap.add_argument("--label", default="unknown", help="ground-truth label (optional)")
    ap.add_argument("--start", type=float)
    ap.add_argument("--end", type=float)
    ap.add_argument("--keypoints", help="use an existing p1 .npz instead of re-extracting")
    ap.add_argument("--exp", default=FINAL_EXP)
    ap.add_argument("--seed", type=int, default=FINAL_SEED)
    ap.add_argument("--out", default=None, help="default: data/demo/<video name>_pred.mp4")
    args = ap.parse_args()

    out = Path(args.out or ROOT / "data" / "demo" / f"{Path(args.video).stem}_pred.mp4")
    tmp = out.with_suffix(".tmp.mp4")
    writer = open_writer(tmp)
    render_clip(writer, args.video, args.label, Path(args.video).name, args.start, args.end,
                args.keypoints, args.exp, args.seed)
    writer.release()
    to_h264(tmp, out)
    print("Saved:", out)


if __name__ == "__main__":
    main()
