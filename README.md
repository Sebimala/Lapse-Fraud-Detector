# Timelapse Activity Detector

Finds non-coding segments (YouTube, games, static/AFK screens) in Lapse timelapses and outputs `[start, end]` timestamps for them.

## How it works
- Samples 4 frames per second from each video with OpenCV.
- Extracts basic visual features into `pandas`: RGB/HSV color values, Canny edge density (code and PCB layouts have dense sharp edges), and pixel differences between frames.
- Trains a `DecisionTreeClassifier` (`scikit-learn`) on `train.json` and smooths out quick 1-frame glitches with a rolling average.

## Files
- `main.py` - extracts features from `train.json`, runs cross-user validation, and saves `activity_tree.joblib`.
- `predict.py` - loads `activity_tree.joblib` and predicts `[start, end]` segments for new videos.
- `activity_tree.joblib` - trained decision tree weights.

## Usage
```bash
pip install -r requirements.txt
python predict.py
