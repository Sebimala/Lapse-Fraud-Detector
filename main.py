import os
import tempfile
import urllib.request
import json
import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score


FEATURE_COLS = [
    "r_mean", "g_mean", "b_mean",
    "r_std", "g_std", "b_std",
    "sat_mean", "val_mean",
    "edge_density", "center_edge_density",
    "frame_diff", "changed_pixel_ratio",
    "diff_roll_mean", "changed_roll_mean",
]


def load_train_json(path: str) -> pd.DataFrame:
    """Loads train.json and safely recovers complete entries if the file is truncated."""
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    try:
        records = json.loads(raw)
    except json.JSONDecodeError:
        last_complete = raw.rfind("},")
        records = json.loads(raw[: last_complete + 1] + "]")
    return pd.DataFrame(records)

def extract_video_features(video_url: str, sample_every_sec: float = 1.0) -> pd.DataFrame:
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
            print(f"[Warning] Could not decode video: {video_url}")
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
                t = round(frame_idx / fps, 2)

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

    df["diff_roll_mean"] = df["frame_diff"].rolling(5, center=True, min_periods=1).mean()
    df["changed_roll_mean"] = df["changed_pixel_ratio"].rolling(5, center=True, min_periods=1).mean()
    return df


def build_dataset(train_json_path: str, sample_every_sec: float = 1.0, max_videos: int | None = None) -> pd.DataFrame:
    """Builds the labeled pandas training dataset from train.json."""
    videos_df = load_train_json(train_json_path)
    if max_videos is not None:
        videos_df = videos_df.head(max_videos)

    all_frames = []
    total = len(videos_df)

    for idx, (_, row) in enumerate(videos_df.iterrows(), start=1):
        print(f"[{idx}/{total}] Extracting frames from {row['id']} ({row['person']})...")
        feat_df = extract_video_features(row["video_url"], sample_every_sec=sample_every_sec)
        if feat_df.empty:
            continue

        feat_df["video_id"] = row["id"]
        feat_df["person"] = row["person"]
        feat_df["label"] = feat_df["timestamp"].apply(
            lambda t: int(any(start <= t <= end for start, end in row["segments"]))
        )
        all_frames.append(feat_df)

    if not all_frames:
        raise RuntimeError("No frames were extracted from any video. Check network access or URLs.")

    dataset = pd.concat(all_frames, ignore_index=True)
    dataset.to_csv("training_frames.csv", index=False)
    print("Dataset shape:", dataset.shape)
    print("Label counts:\n", dataset["label"].value_counts())
    return dataset


def train_decision_tree(dataset: pd.DataFrame, model_path: str = "activity_tree.joblib") -> DecisionTreeClassifier:
    """Trains and validates a DecisionTreeClassifier across users."""
    X = dataset[FEATURE_COLS]
    y = dataset["label"]
    groups = dataset["person"]

    n_splits = min(5, groups.nunique())
    if n_splits >= 2:
        gkf = GroupKFold(n_splits=n_splits)
        scores = []
        for train_idx, val_idx in gkf.split(X, y, groups):
            tree = DecisionTreeClassifier(
                max_depth=6,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=42,
            )
            tree.fit(X.iloc[train_idx], y.iloc[train_idx])
            preds = tree.predict(X.iloc[val_idx])
            scores.append(f1_score(y.iloc[val_idx], preds))
        print(f"Cross-person F1 score: {np.mean(scores):.3f}")

    final_tree = DecisionTreeClassifier(
        max_depth=6,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42,
    )
    final_tree.fit(X, y)
    joblib.dump(final_tree, model_path)

    print("\nTop learned decision rules:")
    print(export_text(final_tree, feature_names=FEATURE_COLS, max_depth=3))
    return final_tree


def predict_segments(
    video_url: str,
    model: DecisionTreeClassifier,
    sample_every_sec: float = 1.0,
    threshold: float = 0.5,
    smooth_window: int = 3,
    min_segment_sec: float = 2.0,
) -> dict:
    """Predicts [start, end] timestamps of relevant activity for an online MP4."""
    feat_df = extract_video_features(video_url, sample_every_sec=sample_every_sec)
    if feat_df.empty:
        return {"video_url": video_url, "segments": []}

    # Probability of class 1 (relevant: coding, PCB layout, game dev)
    probs = np.asarray(model.predict_proba(feat_df[FEATURE_COLS]))
    feat_df["prob"] = probs[:, 1]

    # Force completely static screens (no motion across rolling window) to 0
    feat_df.loc[feat_df["diff_roll_mean"] < 0.8, "prob"] = 0.0

    # Smooth out 1-frame noise or quick Alt-Tabs
    feat_df["smooth_prob"] = (
        feat_df["prob"].rolling(window=smooth_window, center=True, min_periods=1).mean()
    )
    feat_df["is_relevant"] = feat_df["smooth_prob"] >= threshold

    # Group consecutive relevant frames into [start, end] intervals
    feat_df["block"] = (feat_df["is_relevant"] != feat_df["is_relevant"].shift()).cumsum()

    segments = []
    for _, group in feat_df[feat_df["is_relevant"]].groupby("block"):
        start = float(group["timestamp"].iloc[0])
        end = float(group["timestamp"].iloc[-1] + sample_every_sec)
        if (end - start) >= min_segment_sec:
            segments.append([round(start, 2), round(end, 2)])

    return {
        "video_url": video_url,
        "duration": round(float(feat_df["timestamp"].max() + sample_every_sec), 2),
        "segments": segments,
    }


if __name__ == "__main__":
    # 1. Extract features from train.json (limit to 15 videos for a quick test)
    df = build_dataset("train.json", sample_every_sec=1.0, max_videos=15)
    clf = train_decision_tree(df, model_path="activity_tree.joblib")

    # 2. Run prediction on your Lapse MP4 link
    test_url = "https://lapse-legacy.hackclub-assets.com/timelapses/mzOxCrpm8LVL/timelapse-mzOxCrpm8LVL.mp4"
    result = predict_segments(test_url, clf, sample_every_sec=1.0)
    print("\nPredicted Relevant Segments:")
    print(json.dumps(result, indent=2))