"""
Predict the digit in your own image (photo or drawing of a single digit).

The image goes through an OpenCV pipeline that makes it look like the training data:
grayscale -> blur -> Otsu threshold -> crop to the digit -> pad to a square ->
resize to 8x8 -> scale to 0-16 -> same preprocessing + HOG as training.

Run:  python predict.py samples/digit_3.png
"""
import os
import sys

import cv2
import joblib
import numpy as np

from train import hog_features, preprocess

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "model.joblib")


def image_to_8x8(path):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    # Digit should be white on black; invert if the background is light
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if th.mean() > 127:
        th = 255 - th
    pts = cv2.findNonZero(th)
    if pts is None:
        raise ValueError("No digit found in the image")
    x, y, w, h = cv2.boundingRect(pts)
    digit = th[y:y + h, x:x + w]
    side = max(w, h)  # square canvas, digit fills it like in the dataset
    canvas = np.zeros((side, side), np.uint8)
    canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = digit
    small = cv2.resize(canvas, (8, 8), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32) / 255.0 * 16.0


def predict(path, model):
    feat = hog_features(preprocess(image_to_8x8(path)))
    return int(model.predict([feat])[0])


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image> [<image> ...]")
        sys.exit(1)
    model = joblib.load(MODEL)
    for p in sys.argv[1:]:
        print(f"{p}: predicted digit = {predict(p, model)}")
