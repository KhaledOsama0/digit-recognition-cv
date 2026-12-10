# Handwritten Digit Recognition — Computer Vision with Python

**Task 2 — Computer Vision.** A Python project that classifies images of handwritten digits (0–9) using classic computer vision: OpenCV image processing, HOG feature extraction and an SVM classifier.

## Results

| Model | Features | Test accuracy |
|---|---|---|
| KNN (k=3) | Raw pixels | 95.8% |
| SVM (RBF) | Raw pixels | 97.5% |
| **SVM (RBF), tuned** | **HOG** | **99.4%** |

- Test set: 360 images (20% stratified split), 5-fold cross-validation accuracy: 99.4%
- Only 2 of 360 test images were misclassified
- On 10 new hand-drawn images that were never in the dataset, the model got 9/10 right (it read a "7" with a crossbar as a "1", since crossed 7s are rare in the training data)

## How it works

1. **Dataset**: scikit-learn `digits` dataset: 1,797 grayscale 8×8 images of handwritten digits (no download needed).
2. **Preprocessing (OpenCV)**: normalize pixels to [0, 1] and upscale to 32×32 with bicubic interpolation.
3. **Feature extraction (HOG)**: Histogram of Oriented Gradients describes the shape of the strokes through edge directions (324 features per image). It is more robust than raw pixels to small shifts and changes in stroke thickness.
4. **Classification**: three models compared, then the best one (SVM + HOG) tuned with `GridSearchCV`.
5. **Evaluation**: accuracy, precision/recall/F1 per digit, confusion matrix and misclassified samples.
6. **Inference on new images** (`predict.py`): grayscale → Gaussian blur → Otsu thresholding → auto-invert → crop to the digit's bounding box → pad to a square → resize to 8×8 → same HOG + SVM pipeline.

## Project structure

```
digit_recognition/
├── train.py           # training, comparison, tuning, evaluation, saves model
├── predict.py         # predict the digit in any image file
├── make_samples.py    # draws 10 test images into samples/
├── requirements.txt
├── samples/           # test images (digit_0.png … digit_9.png)
└── outputs/
    ├── 01_samples.png             # dataset examples
    ├── 02_hog.png                 # HOG feature visualisation
    ├── 03_model_comparison.png    # accuracy of the 3 models
    ├── 04_confusion_matrix.png
    ├── 05_misclassified.png
    ├── 06_custom_predictions.png  # predictions on new images
    ├── results.txt                # full metrics report
    └── model.joblib               # trained model
```

## How to run

```bash
pip install -r requirements.txt
python train.py                       # train + evaluate (~10 seconds)
python predict.py samples/digit_5.png # predict one image
python predict.py my_photo.jpg        # works with your own photo/drawing of one digit
```

Tips for your own images: one digit per image, a thick dark pen on plain light paper, and the digit roughly in the middle.

## Limitations & future work

- The dataset images are only 8×8, so fine detail is lost. Training on MNIST (28×28, 70k images) with a CNN (e.g. PyTorch/Keras) would handle more writing styles.
- Writing styles that are rare in the data (crossed 7s, 1s with a base) can be misread. Data augmentation (rotation, shift, thickness) would help.
- `predict.py` expects a single digit; recognizing multi-digit numbers would need contour detection to split the digits first.
