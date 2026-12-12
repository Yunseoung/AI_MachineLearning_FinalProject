"""
Build the demo video (MP4 for E-class, NOT committed to GitHub).

    python scripts/p6_make_demo.py          ->  data/demo/demo.mp4

Every clip below was NOT used for training or validation:
  * test_*      : self-filmed test videos (different person / place / session)
  * squat_05    : spare YouTube video, never used for training  -> real failure
  * side_lunge  : an action outside the 3 classes               -> failure / limitation
Needs the raw videos locally (data/test_videos, data/raw_videos via p1 --download-only).
"""
from pathlib import Path
from importlib import import_module
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
p4 = import_module("p4_predict")

D = ROOT / "data"
CLIPS = [
    dict(video=D / "test_videos/squat_test.mp4", label="squat",
         keypoints=D / "test_keypoints/squat/test_squat_front.npz",
         title="self-filmed test video (unseen)"),
    dict(video=D / "test_videos/lunge_test.mp4", label="lunge",
         keypoints=D / "test_keypoints/lunge/test_lunge_front.npz",
         title="self-filmed test video (unseen)"),
    dict(video=D / "test_videos/jumpingjack_test.mp4", label="jumping_jack",
         keypoints=D / "test_keypoints/jumping_jack/test_jumping_jack_front.npz",
         title="self-filmed test video (unseen)"),
    dict(video=D / "raw_videos/squat/squat_05.mp4", label="squat",
         keypoints=D / "spare_keypoints/squat/squat_05.npz",
         title="unseen YouTube clip (squat_05)"),
    dict(video=D / "raw_videos/side_lunge/side_lunge_01.mp4", label="side_lunge",
         start=4.0, end=12.5, keypoints=D / "extra_keypoints/side_lunge/side_lunge_01.npz",
         title="unseen YouTube clip (side lunge)"),
]


def title_card(writer, lines, seconds=3.0):
    img = np.zeros((p4.OUT_H, p4.OUT_W, 3), np.uint8)
    y = p4.OUT_H // 2 - 40 * len(lines) // 2
    for i, (text, scale, color) in enumerate(lines):
        (w, _), _ = cv2.getTextSize(text, p4.FONT, scale, 2)
        cv2.putText(img, text, ((p4.OUT_W - w) // 2, y + i * 60), p4.FONT, scale, color, 2)
    for _ in range(int(seconds * p4.OUT_FPS)):
        writer.write(img)


def main():
    out = D / "demo" / "demo.mp4"
    tmp = out.with_suffix(".tmp.mp4")
    writer = p4.open_writer(tmp)
    title_card(writer, [("Home Workout Action Recognition", 1.3, p4.WHITE),
                        ("classes:  squat  /  lunge  /  jumping_jack", 0.9, p4.WHITE),
                        ("squat", 0.8, p4.COLORS["squat"]),
                        ("lunge", 0.8, p4.COLORS["lunge"]),
                        ("jumping_jack", 0.8, p4.COLORS["jumping_jack"])], 4.0)
    total = 4.0
    for c in CLIPS:
        total += p4.render_clip(writer, c["video"], c["label"], c["title"],
                                c.get("start"), c.get("end"), str(c["keypoints"]))
    writer.release()
    p4.to_h264(tmp, out)
    print(f"Saved: {out}  ({total:.0f} s)")


if __name__ == "__main__":
    main()
