import json
import os
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold


FEATURE_COLS = [
    "r_mean", "g_mean", "b_mean",
    "r_std", "g_std", "b_std",
    "sat_mean", "val_mean",
    "edge_density", "center_edge_density",
    "frame_diff", "changed_pixel_ratio",
    "diff_roll_mean", "changed_roll_mean",
    "edge_roll_mean", "diff_roll_std",
]


# --- Haggle's exact evaluation functions ---
def overlap(a, b):
    return sum(max(0, min(e1, e2) - max(s1, s2)) for s1, e1 in a for s2, e2 in b)


def f1(actual, predicted):  # one list of [start, end] pairs per timelapse, same order
    found = sum(overlap(a, p) for a, p in zip(actual, predicted))
    total = sum(e - s for v in actual + predicted for s, e in v)
    return 2 * found / total if total else 1.0


def load_train_json(path: str) -> pd.DataFrame:
    """Loads train.json and safely recovers complete entries if truncated."""
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    try:
        records = json.loads(raw)
    except json.JSONDecodeError:
        last_complete = raw.rfind("},")
        records = json.loads(raw[: last_complete + 1] + "]")
    return pd.DataFrame(records)


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds rolling window motion and edge stability features."""
    df["diff_roll_mean"] = df["frame_diff"].rolling(5, center=True, min_periods=1).mean()
    df["changed_roll_mean"] = df["changed_pixel_ratio"].rolling(5, center=True, min_periods=1).mean()
    df["edge_roll_mean"] = df["center_edge_density"].rolling(5, center=True, min_periods=1).mean()
    df["diff_roll_std"] = df["frame_diff"].rolling(5, center=True, min_periods=1).std().fillna(0.0)
    return df


def extract_video_features(video_url: str, sample_every_sec: float = 0.25) -> pd.DataFrame:
    """Downloads an online MP4/WebM to a temp file and extracts visual & motion features."""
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
    except Exception as e:
        print(f"[Warning] Failed to fetch {video_url}: {e}")
        return pd.DataFrame()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    return add_temporal_features(df)


def _process_single_row(row_dict: dict, sample_every_sec: float) -> pd.DataFrame:
    feat_df = extract_video_features(row_dict["video_url"], sample_every_sec=sample_every_sec)
    if feat_df.empty:
        return feat_df

    feat_df["video_id"] = row_dict["id"]
    feat_df["person"] = row_dict["person"]
    segments = row_dict["segments"]
    feat_df["label"] = feat_df["timestamp"].apply(
        lambda t: int(any(start <= t <= end for start, end in segments))
    )
    return feat_df


def build_dataset(
    train_json_path: str,
    sample_every_sec: float = 0.25,
    max_videos: int = 2146,
    workers: int = 24,
    cache_csv: str = "training_frames.csv",
) -> tuple[pd.DataFrame, dict]:
    """Builds or loads a balanced 2,146-video dataset and returns ground-truth segment map."""
    videos_df = load_train_json(train_json_path)
    segments_map = dict(zip(videos_df["id"], videos_df["segments"]))

    if os.path.exists(cache_csv):
        cached = pd.read_csv(cache_csv)
        if cached["video_id"].nunique() >= min(max_videos - 50, 2000):
            print(f"Loaded {cached['video_id'].nunique()} cached videos from {cache_csv}")
            if "edge_roll_mean" not in cached.columns or "diff_roll_std" not in cached.columns:
                cached = cached.groupby("video_id", group_keys=False).apply(add_temporal_features)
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
    all_frames = []

    print(f"Extracting frames from {total} balanced videos using {workers} threads...")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_process_single_row, rec, sample_every_sec): rec["id"]
            for rec in records
        }
        for done_idx, future in enumerate(as_completed(futures), start=1):
            res_df = future.result()
            if not res_df.empty:
                all_frames.append(res_df)
            if done_idx % 50 == 0 or done_idx == total:
                print(f"Progress: {done_idx}/{total} videos processed")

    if not all_frames:
        raise RuntimeError("No frames were extracted from any video.")

    dataset = pd.concat(all_frames, ignore_index=True)
    dataset.to_csv(cache_csv, index=False)
    print("Dataset shape:", dataset.shape)
    print("Label counts:\n", dataset["label"].value_counts())
    return dataset, segments_map


def probs_to_segments(
    timestamps: np.ndarray,
    probs: np.ndarray,
    sample_every_sec: float = 0.25,
    threshold: float = 0.70,
    smooth_window: int = 5,
    min_segment_sec: float = 0.5,
) -> list[list[float]]:
    """Converts frame probabilities into merged [start, end] segments."""
    if len(timestamps) == 0:
        return []

    smooth_prob = (
        pd.Series(probs)
        .rolling(window=smooth_window, center=True, min_periods=1)
        .mean()
        .to_numpy()
    )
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
    dataset: pd.DataFrame,
    segments_map: dict,
    sample_every_sec: float = 0.25,
    model_path: str = "activity_tree.joblib",
):
    """Trains RandomForest with GroupKFold and tunes threshold on a 1-in-6 video mix."""
    X = dataset[FEATURE_COLS]
    y = dataset["label"]
    groups = dataset["person"]

    oof_probs = np.zeros(len(dataset), dtype=np.float32)
    gkf = GroupKFold(n_splits=5)

    print("\nRunning 5-fold cross-person validation with RandomForest (all CPU threads)...")
    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups), start=1):
        rf = RandomForestClassifier(
            n_estimators=250,
            max_depth=14,
            min_samples_leaf=10,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42 + fold,
        )
        rf.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof_probs[val_idx] = rf.predict_proba(X.iloc[val_idx])[:, 1]
        print(f"  Fold {fold}/5 complete")

    eval_df = dataset[["video_id", "timestamp"]].copy()
    eval_df["oof_prob"] = oof_probs

    video_groups = []
    for vid, grp in eval_df.groupby("video_id", sort=False):
        actual_segs = segments_map.get(vid, [])
        video_groups.append((
            vid,
            grp["timestamp"].to_numpy(),
            grp["oof_prob"].to_numpy(),
            actual_segs,
            len(actual_segs) > 0,
        ))

    pos_videos = [v for v in video_groups if v[4]]
    neg_videos = [v for v in video_groups if not v[4]]
    # Weight clean videos ~5x so validation reflects Haggle's 1-in-6 (~16.7%) positive ratio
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

    print("Training final RandomForest on all 2,146 videos...")
    final_rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=14,
        min_samples_leaf=10,
        max_features="sqrt",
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
    df, seg_map = build_dataset("train.json", sample_every_sec=0.25, max_videos=2146, workers=24)
    bundle = train_and_tune_random_forest(df, seg_map, sample_every_sec=0.25, model_path="activity_tree.joblib")

    test_url = "https://lapse-legacy.hackclub-assets.com/timelapses/mzOxCrpm8LVL/timelapse-mzOxCrpm8LVL.mp4"
    feat_df = extract_video_features(test_url, sample_every_sec=0.25)
    if not feat_df.empty:
        probs = bundle["model"].predict_proba(feat_df[FEATURE_COLS])[:, 1]
        segs = probs_to_segments(
            feat_df["timestamp"].to_numpy(),
            probs,
            sample_every_sec=0.25,
            threshold=bundle["threshold"],
        )
        print("\nSample Test Prediction:")
        print(json.dumps({"video_url": test_url, "threshold": bundle["threshold"], "segments": segs}, indent=2))