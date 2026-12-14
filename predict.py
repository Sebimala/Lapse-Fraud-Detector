import json
import os
import sys
import tempfile
import urllib.request

import cv2
import joblib
import numpy as np
import pandas as pd

MODEL_PATH = os.path.join(os.path.dirname(__file__), "activity_tree.joblib")

DEFAULT_FEATURE_COLS = [
    "r_mean", "g_mean", "b_mean",
    "r_std", "g_std", "b_std",
    "sat_mean", "val_mean",
    "edge_density", "center_edge_density",
    "frame_diff", "changed_pixel_ratio",
    "diff_roll_mean", "changed_roll_mean",
    "edge_roll_mean", "diff_roll_std",
]

loaded = joblib.load(MODEL_PATH)
if isinstance(loaded, dict):
    model = loaded["model"]
    DEFAULT_THRESHOLD = float(loaded.get("threshold", 0.70))
    FEATURE_COLS = loaded.get("feature_cols", DEFAULT_FEATURE_COLS)
else:
    model = loaded
    DEFAULT_THRESHOLD = 0.70
    FEATURE_COLS = DEFAULT_FEATURE_COLS


def extract_video_features(video_url: str, sample_every_sec: float = 0.25) -> pd.DataFrame:
    tmp_path = None
    try:
        req = urllib.request.Request(video_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp, tempfile.NamedTemporaryFile(
            delete=False, suffix=".mp4"
        ) as tmp_file:
            tmp_path = tmp_file.name
            tmp_file.write(resp.read())

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return pd.DataFrame()

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(fps * sample_every_sec)))

        rows = []
        prev_gray = None
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step == 0:
                t = round(frame_idx / fps, 3)

                small = cv2.resize(frame, (320, 180))
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

                r_mean, g_mean, b_mean = rgb.mean(axis=(0, 1))
                r_std, g_std, b_std = rgb.std(axis=(0, 1))
                _, sat_mean, val_mean = hsv.mean(axis=(0, 1))

                edges = cv2.Canny(gray, 80, 160)
                edge_density = float((edges > 0).mean())
                center_edges = edges[30:150, 50:270]
                center_edge_density = float((center_edges > 0).mean())

                if prev_gray is not None:
                    abs_diff = np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))
                    frame_diff = float(abs_diff.mean())
                    changed_pixel_ratio = float((abs_diff > 15.0).mean())
                else:
                    frame_diff = 0.0
                    changed_pixel_ratio = 0.0

                prev_gray = gray

                rows.append({
                    "timestamp": t,
                    "r_mean": r_mean,
                    "g_mean": g_mean,
                    "b_mean": b_mean,
                    "r_std": r_std,
                    "g_std": g_std,
                    "b_std": b_std,
                    "sat_mean": sat_mean,
                    "val_mean": val_mean,
                    "edge_density": edge_density,
                    "center_edge_density": center_edge_density,
                    "frame_diff": frame_diff,
                    "changed_pixel_ratio": changed_pixel_ratio,
                })

            frame_idx += 1

        cap.release()
    except Exception:
        return pd.DataFrame()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["diff_roll_mean"] = df["frame_diff"].rolling(5, center=True, min_periods=1).mean()
    df["changed_roll_mean"] = df["changed_pixel_ratio"].rolling(5, center=True, min_periods=1).mean()
    df["edge_roll_mean"] = df["center_edge_density"].rolling(5, center=True, min_periods=1).mean()
    df["diff_roll_std"] = df["frame_diff"].rolling(5, center=True, min_periods=1).std().fillna(0.0)
    return df


def predict(video_url: str, sample_every_sec: float = 0.25, threshold: float | None = None) -> list[list[float]]:
    """Returns predicted [start, end] segments for a single timelapse URL."""
    feat_df = extract_video_features(video_url, sample_every_sec=sample_every_sec)
    if feat_df.empty:
        return []

    thresh = DEFAULT_THRESHOLD if threshold is None else threshold
    probs = np.asarray(model.predict_proba(feat_df[FEATURE_COLS]))[:, 1]
    smooth_prob = (
        pd.Series(probs)
        .rolling(window=5, center=True, min_periods=1)
        .mean()
        .to_numpy()
    )
    is_flagged = smooth_prob >= thresh
    if not np.any(is_flagged):
        return []

    timestamps = feat_df["timestamp"].to_numpy()
    segments = []
    in_seg = False
    start = 0.0

    for t, flag in zip(timestamps, is_flagged):
        if flag and not in_seg:
            start = float(t)
            in_seg = True
        elif not flag and in_seg:
            end = float(t)
            if (end - start) >= 0.5:
                segments.append([round(start, 3), round(end, 3)])
            in_seg = False

    if in_seg:
        end = float(timestamps[-1] + sample_every_sec)
        if (end - start) >= 0.5:
            segments.append([round(start, 3), round(end, 3)])

    return segments


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else (
        "https://lapse-legacy.hackclub-assets.com/timelapses/mzOxCrpm8LVL/timelapse-mzOxCrpm8LVL.mp4"
    )
    if arg.endswith(".json") and os.path.exists(arg):
        with open(arg, "r", encoding="utf-8") as f:
            items = json.load(f)
        out = [{"id": item.get("id"), "segments": predict(item["video_url"])} for item in items]
        print(json.dumps(out))
    else:
        print(json.dumps({"video_url": arg, "segments": predict(arg)}))