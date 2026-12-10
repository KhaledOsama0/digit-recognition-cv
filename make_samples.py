"""Create hand-drawn-style test images (thick black strokes on white) to try predict.py.

These are NOT from the training dataset, so they test how the model handles new images.
"""
import os
import cv2
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")
os.makedirs(OUT, exist_ok=True)
T = 16  # stroke thickness

def line(img, pts):
    cv2.polylines(img, [np.array(pts, np.int32)], False, 0, T, cv2.LINE_AA)

def arc(img, c, axes, a0, a1):
    cv2.ellipse(img, c, axes, 0, a0, a1, 0, T, cv2.LINE_AA)

def draw(d):
    img = np.full((200, 200), 255, np.uint8)
    if d == 0: arc(img, (100, 100), (45, 70), 0, 360)
    if d == 1: line(img, [(80, 55), (105, 30), (105, 170)])
    if d == 2: arc(img, (100, 70), (42, 40), 180, 360); line(img, [(141, 75), (60, 170), (145, 170)])
    if d == 3: arc(img, (95, 65), (40, 35), 200, 450); arc(img, (95, 135), (45, 37), 270, 520)
    if d == 4: line(img, [(115, 170), (115, 30), (55, 125), (150, 125)])
    if d == 5: line(img, [(140, 30), (70, 30), (65, 90)]); arc(img, (95, 125), (48, 45), 230, 500)
    if d == 6: line(img, [(130, 30), (70, 110)]); arc(img, (100, 130), (40, 40), 0, 360)
    if d == 7: line(img, [(55, 35), (145, 35), (85, 170)]); line(img, [(80, 100), (135, 100)])
    if d == 8: arc(img, (100, 62), (35, 32), 0, 360); arc(img, (100, 135), (43, 38), 0, 360)
    if d == 9: arc(img, (100, 70), (40, 38), 0, 360); line(img, [(140, 70), (125, 170)])
    return img

for d in range(10):
    cv2.imwrite(os.path.join(OUT, f"digit_{d}.png"), draw(d))
print(f"Saved 10 sample images to {OUT}")
