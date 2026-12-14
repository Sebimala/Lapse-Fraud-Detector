import json
import os
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

try:
    import urllib3
    _HTTP = urllib3.PoolManager(num_pools=32, maxsize=32, headers={"User-Agent": "Mozilla/5.0"})
except ImportError:
    _HTTP = None


FEATURE_COLS = [
    "r_mean", "g_mean", "b_mean",
    "r_std", "g_std", "b_std",
    "sat_mean", "val_mean",
    "edge_density", "center_edge_density",
    "frame_diff", "changed_pixel_ratio",
    "diff_roll_mean", "changed_roll_mean",
    "edge_roll_mean", "diff_roll_std",
]


def overlap(a, b):
    return sum(max(0, min(e1, e2) - max(s1, s2)) for s1, e1 in a for s2, e2 in b)


def f1(actual, predicted):
    found = sum(overlap(a, p) for a, p in zip(actual, predicted))
    total = sum(e - s for v in actual + predicted for s, e in v)
    return 2 * found / total if total else 1.0


def load_train_json(path: str) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    try:
        records = json.loads(raw)
    except json.JSONDecodeError:
        last_complete = raw.rfind("},")
        records = json.loads(raw[: last_complete + 1] + "]")
    return pd.DataFrame(records)


def _rolling_mean_std(arr: np.ndarray, window: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Fast centered rolling mean and sample std matching pandas rolling(..., min_periods=1)."""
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


def extract_video_features(video_url: str, sample_every_sec: float = 0.25) -> dict | None:
    """Downloads an online MP4/WebM and extracts visual & motion features using fast OpenCV paths."""
    tmp_path = None
    try:
        raw_bytes = _download_bytes(video_url)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
            tmp_path = tmp_file.name
            tmp_file.write(raw_bytes)

        cap = cv2.VideoCapture(tmp_path)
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


def _process_single_row(row_dict: dict, sample_every_sec: float) -> dict | None:
    extracted = extract_video_features(row_dict["video_url"], sample_every_sec=sample_every_sec)
    if extracted is None:
        return None

    ts = extracted["timestamp"]
    segments = row_dict["segments"]
    if segments:
        labels = np.array(
            [int(any(start <= t <= end for start, end in segments)) for t in ts],
            dtype=np.int8,
        )
    else:
        labels = np.zeros(len(ts), dtype=np.int8)

    return {
        "video_id": row_dict["id"],
        "person": row_dict["person"],
        "timestamp": ts,
        "X": extracted["X"],
        "y": labels,
    }


def build_dataset(
    train_json_path: str,
    sample_every_sec: float = 0.25,
    max_videos: int = 2146,
    workers: int = 16,
    cache_path: str = "training_frames.joblib",
) -> tuple[dict, dict]:
    """Builds or loads a balanced 2,146-video dataset using multi-process OpenCV extraction."""
    videos_df = load_train_json(train_json_path)
    segments_map = dict(zip(videos_df["id"], videos_df["segments"]))

    if os.path.exists(cache_path):
        cached = joblib.load(cache_path)
        if cached["n_videos"] >= min(max_videos - 50, 2000):
            print(f"Loaded {cached['n_videos']} cached videos from {cache_path}")
            return cached, segments_map

    has_seg = videos_df[videos_df["segments"].str.len() > 0]
    no_seg = videos_df[videos_df["segments"].str.len() == 0]
    half = max_videos // 2

    sampled_df = pd.DataFrame(
        pd.concat(
            [
                has_seg.sample(min(len(has_seg), half), random_state=42),
                no_seg.sample(min(len(no_seg), max_videos - half), random_state=42),
            ],
            ignore_index=True,
        )
    )

    records = sampled_df.to_dict(orient="records")
    total = len(records)
    results = []

    print(f"Extracting frames from {total} videos across {workers} processes...")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_process_single_row, rec, sample_every_sec) for rec in records]
        for done_idx, future in enumerate(as_completed(futures), start=1):
            item = future.result()
            if item is not None:
                results.append(item)
            if done_idx % 100 == 0 or done_idx == total:
                print(f"Progress: {done_idx}/{total} videos processed")

    if not results:
        raise RuntimeError("No frames were extracted from any video.")

    X = np.vstack([r["X"] for r in results])
    y = np.concatenate([r["y"] for r in results])
    timestamps = np.concatenate([r["timestamp"] for r in results])
    video_ids = np.concatenate([np.full(len(r["y"]), r["video_id"], dtype=object) for r in results])
    persons = np.concatenate([np.full(len(r["y"]), r["person"], dtype=object) for r in results])

    dataset = {
        "n_videos": len(results),
        "X": X,
        "y": y,
        "timestamp": timestamps,
        "video_id": video_ids,
        "person": persons,
    }
    joblib.dump(dataset, cache_path, compress=1)
    print(f"Dataset shape: {X.shape} | Positive frames: {int(y.sum())} / {len(y)}")
    return dataset, segments_map


def probs_to_segments(
    timestamps: np.ndarray,
    probs: np.ndarray,
    sample_every_sec: float = 0.25,
    threshold: float = 0.70,
    smooth_window: int = 5,
    min_segment_sec: float = 0.5,
) -> list[list[float]]:
    if len(timestamps) == 0:
        return []

    smooth_prob, _ = _rolling_mean_std(probs, window=smooth_window)
    is_flagged = smooth_prob >= threshold
    if not np.any(is_flagged):
        return []

    segments = []
    in_seg = False
    start = 0.0

    for t, flag in zip(timestamps, is_flagged):
        if flag and not in_seg:
            start = float(t)
            in_seg = True
        elif not flag and in_seg:
            end = float(t)
            if (end - start) >= min_segment_sec:
                segments.append([round(start, 3), round(end, 3)])
            in_seg = False

    if in_seg:
        end = float(timestamps[-1] + sample_every_sec)
        if (end - start) >= min_segment_sec:
            segments.append([round(start, 3), round(end, 3)])

    return segments


def train_and_tune_random_forest(
    dataset: dict,
    segments_map: dict,
    sample_every_sec: float = 0.25,
    model_path: str = "activity_tree.joblib",
):
    X = dataset["X"]
    y = dataset["y"]
    groups = dataset["person"]

    oof_probs = np.zeros(len(y), dtype=np.float32)
    gkf = GroupKFold(n_splits=5)

    print("\nRunning 5-fold cross-person validation with RandomForest (16 threads)...")
    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups), start=1):
        rf = RandomForestClassifier(
            n_estimators=150,
            max_depth=14,
            min_samples_leaf=10,
            max_features="sqrt",
            max_samples=0.5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42 + fold,
        )
        rf.fit(X[train_idx], y[train_idx])
        oof_probs[val_idx] = rf.predict_proba(X[val_idx])[:, 1]
        print(f"  Fold {fold}/5 complete")

    # Group frame indices by video_id cleanly
    vid_series = pd.Series(dataset["video_id"])
    video_groups = []
    for vid, idx in vid_series.groupby(vid_series, sort=False).groups.items():
        actual_segs = segments_map.get(vid, [])
        video_groups.append((
            vid,
            dataset["timestamp"][idx],
            oof_probs[idx],
            actual_segs,
            len(actual_segs) > 0,
        ))

    pos_videos = [v for v in video_groups if v[4]]
    neg_videos = [v for v in video_groups if not v[4]]
    neg_repeat = max(1, round(5 * len(pos_videos) / max(1, len(neg_videos))))

    print(
        f"\nAuto-tuning threshold on 1-in-6 mix "
        f"({len(pos_videos)} unfocused + {len(neg_videos) * neg_repeat} weighted clean videos):"
    )
    best_threshold = 0.70
    best_f1 = -1.0

    for thresh in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]:
        actual_list = []
        pred_list = []
        for _, ts, probs, actual_segs, is_pos in video_groups:
            preds = probs_to_segments(ts, probs, sample_every_sec=sample_every_sec, threshold=thresh)
            repeats = 1 if is_pos else neg_repeat
            for _ in range(repeats):
                actual_list.append(actual_segs)
                pred_list.append(preds)

        score = f1(actual_list, pred_list)
        print(f"  Threshold {thresh:.2f} -> 1-in-6 Interval F1: {score:.4f}")
        if score > best_f1:
            best_f1 = score
            best_threshold = thresh

    print(f"\nBest Threshold: {best_threshold:.2f} (Cross-Person 1-in-6 F1: {best_f1:.4f})")

    print("Training final RandomForest on all videos...")
    final_rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=14,
        min_samples_leaf=10,
        max_features="sqrt",
        max_samples=0.5,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )
    final_rf.fit(X, y)

    artifact = {
        "model": final_rf,
        "threshold": best_threshold,
        "feature_cols": FEATURE_COLS,
    }
    joblib.dump(artifact, model_path, compress=3)
    print(f"Saved model bundle to {model_path} ({os.path.getsize(model_path) / (1024 * 1024):.2f} MB)")
    return artifact


if __name__ == "__main__":
    data, seg_map = build_dataset("train.json", sample_every_sec=0.25, max_videos=2146, workers=16)
    bundle = train_and_tune_random_forest(data, seg_map, sample_every_sec=0.25, model_path="activity_tree.joblib")

    test_url = "https://lapse-legacy.hackclub-assets.com/timelapses/mzOxCrpm8LVL/timelapse-mzOxCrpm8LVL.mp4"
    extracted = extract_video_features(test_url, sample_every_sec=0.25)
    if extracted is not None:
        probs = bundle["model"].predict_proba(extracted["X"])[:, 1]
        segs = probs_to_segments(
            extracted["timestamp"],
            probs,
            sample_every_sec=0.25,
            threshold=bundle["threshold"],
        )
        print("\nSample Test Prediction:")
        print(json.dumps({"video_url": test_url, "threshold": bundle["threshold"], "segments": segs}, indent=2))