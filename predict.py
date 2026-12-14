import json
import os
import sys
import tempfile
import urllib.request

import cv2
import joblib
import numpy as np

try:
    import urllib3
    _HTTP = urllib3.PoolManager(num_pools=16, maxsize=16, headers={"User-Agent": "Mozilla/5.0"})
except ImportError:
    _HTTP = None

MODEL_PATH = os.path.join(os.path.dirname(__file__), "activity_tree.joblib")

loaded = joblib.load(MODEL_PATH)
if isinstance(loaded, dict):
    model = loaded["model"]
    DEFAULT_THRESHOLD = float(loaded.get("threshold", 0.70))
else:
    model = loaded
    DEFAULT_THRESHOLD = 0.70


def _rolling_mean_std(arr: np.ndarray, window: int = 5) -> tuple[np.ndarray, np.ndarray]:
    n = len(arr)
    half = window // 2
    means = np.empty(n, dtype=np.float32)
    stds = np.zeros(n, dtype=np.float32)
    for i in range(n):
        w = arr[max(0, i - half) : min(n, i + half + 1)]
        means[i] = w.mean()
        if len(w) > 1:
            stds[i] = w.std(ddof=1)
    return means, stds


def _download_bytes(video_url: str) -> bytes:
    if _HTTP is not None:
        resp = _HTTP.request("GET", video_url, timeout=30.0)
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}")
        return resp.data
    req = urllib.request.Request(video_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def extract_video_features(video_source: str, sample_every_sec: float = 0.25) -> dict | None:
    tmp_path = None
    is_local = os.path.exists(video_source)
    try:
        if is_local:
            video_path = video_source
        else:
            raw_bytes = _download_bytes(video_source)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
                tmp_path = tmp_file.name
                tmp_file.write(raw_bytes)
            video_path = tmp_path

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(fps * sample_every_sec)))

        timestamps = []
        feats = []
        prev_gray = None
        frame_idx = 0

        while True:
            if frame_idx % step == 0:
                ret, frame = cap.read()
                if not ret:
                    break

                t = round(frame_idx / fps, 3)
                small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

                mean_bgr, std_bgr = cv2.meanStdDev(small)
                b_mean, g_mean, r_mean = mean_bgr.ravel()
                b_std, g_std, r_std = std_bgr.ravel()

                mean_hsv, _ = cv2.meanStdDev(hsv)
                _, sat_mean, val_mean = mean_hsv.ravel()

                edges = cv2.Canny(gray, 80, 160)
                edge_density = float(np.count_nonzero(edges)) / edges.size
                center_edges = edges[30:150, 50:270]
                center_edge_density = float(np.count_nonzero(center_edges)) / center_edges.size

                if prev_gray is not None:
                    diff_u8 = cv2.absdiff(gray, prev_gray)
                    frame_diff = float(cv2.mean(diff_u8)[0])
                    changed_pixel_ratio = float(np.count_nonzero(diff_u8 > 15)) / diff_u8.size
                else:
                    frame_diff = 0.0
                    changed_pixel_ratio = 0.0

                prev_gray = gray
                timestamps.append(t)
                feats.append((
                    r_mean, g_mean, b_mean,
                    r_std, g_std, b_std,
                    sat_mean, val_mean,
                    edge_density, center_edge_density,
                    frame_diff, changed_pixel_ratio,
                ))
            else:
                if not cap.grab():
                    break

            frame_idx += 1

        cap.release()
    except Exception:
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    if not feats:
        return None

    base = np.array(feats, dtype=np.float32)
    diff_roll_mean, diff_roll_std = _rolling_mean_std(base[:, 10], window=5)
    changed_roll_mean, _ = _rolling_mean_std(base[:, 11], window=5)
    edge_roll_mean, _ = _rolling_mean_std(base[:, 9], window=5)

    X = np.column_stack([
        base,
        diff_roll_mean,
        changed_roll_mean,
        edge_roll_mean,
        diff_roll_std,
    ]).astype(np.float32)

    return {
        "timestamp": np.array(timestamps, dtype=np.float32),
        "X": X,
    }


def predict(video_source: str, sample_every_sec: float = 0.25, threshold: float | None = None) -> list[list[float]]:
    extracted = extract_video_features(video_source, sample_every_sec=sample_every_sec)
    if extracted is None:
        return []

    thresh = DEFAULT_THRESHOLD if threshold is None else threshold
    probs = np.asarray(model.predict_proba(extracted["X"]))[:, 1]
    smooth_prob, _ = _rolling_mean_std(probs, window=5)
    is_flagged = smooth_prob >= thresh
    if not np.any(is_flagged):
        return []

    timestamps = extracted["timestamp"]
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
        out = [
            {
                "id": item.get("id"),
                "segments": predict(item.get("video_path") or item.get("file_path") or item["video_url"]),
            }
            for item in items
        ]
        print(json.dumps(out))
    else:
        print(json.dumps({"video_url": arg, "segments": predict(arg)}))