"""
Handwritten Digit Recognition — Computer Vision project (Python)

Pipeline:
  1. Load the scikit-learn digits dataset (1,797 grayscale 8x8 images, digits 0-9)
  2. Preprocess: upscale to 32x32 with OpenCV, normalize
  3. Feature extraction: HOG (Histogram of Oriented Gradients) — a classic CV descriptor
  4. Train and compare three classifiers: KNN, SVM (raw pixels), SVM (HOG features)
  5. Tune the best model with GridSearchCV
  6. Evaluate: accuracy, classification report, confusion matrix, misclassified samples
  7. Save the trained model to outputs/model.joblib

Run:  python train.py
"""
import os
import time

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import hog
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)
IMG_SIZE = 32
RANDOM_STATE = 42


# ---------- Preprocessing & features ----------
def preprocess(img):
    """8x8 (values 0-16) -> 32x32 float image in [0, 1]."""
    img = img.astype(np.float32) / 16.0
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC).clip(0, 1)


def hog_features(img32):
    return hog(img32, orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), block_norm="L2-Hys")


def extract(images):
    pre = np.array([preprocess(i) for i in images])
    raw = pre.reshape(len(pre), -1)
    hogs = np.array([hog_features(i) for i in pre])
    return pre, raw, hogs


def main():
    # 1. Data
    digits = load_digits()
    X_img, y = digits.images, digits.target
    print(f"Dataset: {len(X_img)} images, {len(np.unique(y))} classes")

    # Sample grid
    fig, axes = plt.subplots(2, 10, figsize=(12, 3))
    for ax, img, label in zip(axes.ravel(), X_img[:20], y[:20]):
        ax.imshow(img, cmap="gray_r"); ax.set_title(label); ax.axis("off")
    fig.suptitle("Sample images from the dataset"); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "01_samples.png"), dpi=120); plt.close(fig)

    # 2-3. Preprocess + features
    pre, raw, hogs = extract(X_img)
    print(f"Raw pixel features: {raw.shape[1]} | HOG features: {hogs.shape[1]}")

    # HOG visualisation
    _, hog_img = hog(pre[0], orientations=9, pixels_per_cell=(8, 8),
                     cells_per_block=(2, 2), visualize=True)
    fig, ax = plt.subplots(1, 2, figsize=(6, 3))
    ax[0].imshow(pre[0], cmap="gray_r"); ax[0].set_title("Preprocessed 32x32")
    ax[1].imshow(hog_img, cmap="gray"); ax[1].set_title("HOG visualisation")
    for a in ax: a.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "02_hog.png"), dpi=120); plt.close(fig)

    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    # 4. Compare models
    models = {
        "KNN (raw pixels)": (make_pipeline(StandardScaler(), KNeighborsClassifier(3)), raw),
        "SVM (raw pixels)": (make_pipeline(StandardScaler(), SVC()), raw),
        "SVM (HOG features)": (make_pipeline(StandardScaler(), SVC()), hogs),
    }
    results = {}
    for name, (model, X) in models.items():
        t = time.time()
        model.fit(X[tr], y[tr])
        acc = accuracy_score(y[te], model.predict(X[te]))
        results[name] = acc
        print(f"{name:22s} accuracy = {acc:.4f}  ({time.time() - t:.2f}s)")

    fig, ax = plt.subplots(figsize=(7, 3.5))
    bars = ax.bar(results.keys(), [v * 100 for v in results.values()], color=["#9aa5b1", "#7b8794", "#2f6fdb"])
    ax.bar_label(bars, fmt="%.1f%%"); ax.set_ylim(90, 100); ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Model comparison"); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "03_model_comparison.png"), dpi=120); plt.close(fig)

    # 5. Tune HOG + SVM
    grid = GridSearchCV(
        make_pipeline(StandardScaler(), SVC()),
        {"svc__C": [1, 5, 10, 50], "svc__gamma": ["scale", 0.001, 0.01]},
        cv=5, n_jobs=-1)
    grid.fit(hogs[tr], y[tr])
    best = grid.best_estimator_
    print(f"Best params: {grid.best_params_} | CV accuracy = {grid.best_score_:.4f}")

    # 6. Evaluate
    pred = best.predict(hogs[te])
    final_acc = accuracy_score(y[te], pred)
    report = classification_report(y[te], pred, digits=4)
    print(f"\nFinal test accuracy (tuned HOG + SVM): {final_acc:.4f}\n")
    print(report)

    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay.from_predictions(y[te], pred, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion matrix — accuracy {final_acc * 100:.2f}%"); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "04_confusion_matrix.png"), dpi=120); plt.close(fig)

    wrong = np.where(pred != y[te])[0]
    if len(wrong):
        n = min(len(wrong), 10)
        fig, axes = plt.subplots(1, n, figsize=(1.5 * n, 2), squeeze=False)
        for ax, w in zip(axes[0], wrong[:n]):
            ax.imshow(X_img[te[w]], cmap="gray_r")
            ax.set_title(f"T:{y[te[w]]} P:{pred[w]}", fontsize=9); ax.axis("off")
        fig.suptitle("Misclassified samples (T = true, P = predicted)"); fig.tight_layout()
        fig.savefig(os.path.join(OUT, "05_misclassified.png"), dpi=120); plt.close(fig)

    with open(os.path.join(OUT, "results.txt"), "w") as f:
        for k, v in results.items():
            f.write(f"{k}: {v:.4f}\n")
        f.write(f"\nBest params: {grid.best_params_}\nCV accuracy: {grid.best_score_:.4f}\n")
        f.write(f"Final test accuracy: {final_acc:.4f}\n\n{report}")

    # 7. Save
    joblib.dump(best, os.path.join(OUT, "model.joblib"))
    print(f"Model saved to {os.path.join(OUT, 'model.joblib')}")


if __name__ == "__main__":
    main()
