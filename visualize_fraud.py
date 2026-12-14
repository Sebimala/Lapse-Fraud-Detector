import os
import sys
import tempfile
import urllib.request

import cv2
import joblib
import numpy as np

from predict import _rolling_mean_std, extract_video_features


def download_if_url(video_source: str) -> tuple[str, bool]:
    """Downloads video if source is a URL; otherwise returns local path."""
    if video_source.startswith(("http://", "https://")):
        req = urllib.request.Request(video_source, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp, tempfile.NamedTemporaryFile(
            delete=False, suffix=".mp4"
        ) as tmp:
            tmp.write(resp.read())
            return tmp.name, True
    return video_source, False


def find_segments(flags: np.ndarray, fps: float, min_duration_sec: float = 0.5) -> list[dict]:
    """Converts boolean frame flags into start/end timestamp intervals."""
    segments = []
    start_idx = None

    for i, is_flagged in enumerate(flags):
        if is_flagged and start_idx is None:
            start_idx = i
        elif not is_flagged and start_idx is not None:
            duration = (i - start_idx) / fps
            if duration >= min_duration_sec:
                segments.append({
                    "start_frame": start_idx,
                    "end_frame": i - 1,
                    "start_sec": round(start_idx / fps, 2),
                    "end_sec": round((i - 1) / fps, 2),
                    "duration_sec": round(duration, 2),
                })
            start_idx = None

    if start_idx is not None:
        duration = (len(flags) - start_idx) / fps
        if duration >= min_duration_sec:
            segments.append({
                "start_frame": start_idx,
                "end_frame": len(flags) - 1,
                "start_sec": round(start_idx / fps, 2),
                "end_sec": round((len(flags) - 1) / fps, 2),
                "duration_sec": round(duration, 2),
            })

    return segments


def analyze_and_render(
    video_source: str,
    model_path: str = "activity_tree.joblib",
    output_video: str = "annotated_output.mp4",
    sample_every_sec: float = 0.25,
    threshold_override: float | None = None,
):
    # 1. Load model bundle
    bundle = joblib.load(model_path)
    if isinstance(bundle, dict):
        model = bundle.get("model") or bundle.get("clf") or bundle.get("classifier")
        threshold = float(
            threshold_override if threshold_override is not None else bundle.get("threshold", 0.70)
        )
    else:
        model = bundle
        threshold = float(threshold_override if threshold_override is not None else 0.70)

    if model is None:
        raise ValueError(f"No valid classifier found in {model_path}")

    # 2. Download or open video
    local_path, is_temp = download_if_url(video_source)

    try:
        extracted = extract_video_features(local_path, sample_every_sec=sample_every_sec)
        if extracted is None:
            print("No features could be extracted from video.")
            return

        raw_probs = np.asarray(model.predict_proba(extracted["X"]))[:, 1]
        sample_probs, _ = _rolling_mean_std(raw_probs, window=5)
        sample_ts = extracted["timestamp"]

        cap = cv2.VideoCapture(local_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {local_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Map 0.25s sample probabilities onto every video frame
        frame_times = np.arange(max(total_frames, 1), dtype=np.float32) / fps
        sample_indices = np.clip(
            np.searchsorted(sample_ts, frame_times, side="right") - 1,
            0,
            len(sample_probs) - 1,
        )
        frame_probs = sample_probs[sample_indices]
        flags = frame_probs >= threshold

        # 3. Print suspicious segments
        segments = find_segments(flags, fps)
        print(f"\nThreshold: {threshold:.2f} | Total Frames: {len(frame_probs)} | FPS: {fps:.2f}")
        if not segments:
            print("Result: Clean video — no suspicious segments detected.")
        else:
            print(f"Result: Found {len(segments)} suspicious segment(s):")
            for idx, seg in enumerate(segments, 1):
                print(
                    f"  [{idx}] {seg['start_sec']}s -> {seg['end_sec']}s "
                    f"(duration: {seg['duration_sec']}s, frames {seg['start_frame']}-{seg['end_frame']})"
                )

        # 4. Render annotated video highlighting flagged frames
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
        out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            prob = float(frame_probs[min(frame_idx, len(frame_probs) - 1)])
            is_sus = prob >= threshold
            timestamp = frame_idx / fps

            if is_sus:
                cv2.rectangle(frame, (0, 0), (width - 1, height - 1), (0, 0, 255), 12)
                cv2.rectangle(frame, (10, 10), (430, 80), (0, 0, 200), -1)
                label = f"SUSPICIOUS ({prob:.2f}) | {timestamp:.2f}s"
            else:
                cv2.rectangle(frame, (10, 10), (360, 80), (0, 140, 0), -1)
                label = f"CLEAN ({prob:.2f}) | {timestamp:.2f}s"

            cv2.putText(
                frame,
                label,
                (20, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            out.write(frame)
            frame_idx += 1

        cap.release()
        out.release()
        print(f"\nSaved visual review video to: {os.path.abspath(output_video)}")

    finally:
        if is_temp and os.path.exists(local_path):
            os.remove(local_path)


if __name__ == "__main__":
    target = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "https://lapse-legacy.hackclub-assets.com/timelapses/mzOxCrpm8LVL/timelapse-mzOxCrpm8LVL.mp4"
    )
    analyze_and_render(target)