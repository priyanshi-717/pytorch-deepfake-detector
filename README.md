<<<<<<< HEAD
# Deepfake Detector Using PyTorch

An image-based deepfake detection system built using PyTorch and
EfficientNet-B0 transfer learning. It classifies uploaded face images
as REAL or FAKE through a Streamlit web interface.

## Project Overview

This project uses a pretrained EfficientNet-B0 model and fine-tunes
its later feature-extraction layers to distinguish real and
AI-generated face images.

## Technologies Used

- Python
- PyTorch
- Torchvision
- EfficientNet-B0
- Streamlit
- NumPy
- Scikit-learn
- Matplotlib
- PIL / Pillow

## Dataset

**Dataset:** 140K Real and Fake Faces

**Source:** https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces

| Split | Real | Fake | Total |
|---|---:|---:|---:|
| Train | 50,000 | 50,000 | 100,000 |
| Validation | 10,000 | 10,000 | 20,000 |
| Test | 10,000 | 10,000 | 20,000 |

## Model Architecture

- Base model: EfficientNet-B0
- Pretrained ImageNet weights
- Input image size: 224 x 224
- Binary classification output
- Loss function: BCEWithLogitsLoss
- Optimizer: Adam, followed by AdamW fine-tuning
- Prediction threshold: 0.5

## Training Approach

1. Load pretrained EfficientNet-B0.
2. Freeze the feature extraction layers.
3. Replace the final classifier with a binary classification layer.
4. Train the classifier.
5. Unfreeze the later feature layers.
6. Fine-tune using a lower learning rate.
7. Evaluate the final model on the test dataset.

## Model Evaluation

The fine-tuned model was evaluated on 20,000 test images.

| Metric | Score |
|---|---:|
| Accuracy | 98.63% |
| Precision | 99.59% |
| Recall | 97.67% |
| F1 Score | 98.62% |
| ROC-AUC | 99.94% |

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

### ROC Curve

![ROC Curve](results/roc_curve.png)

### Training Accuracy

![Training Accuracy](results/finetuning_accuracy.png)

### Training Loss

![Training Loss](results/finetuning_loss.png)

## Web Application

The Streamlit application allows users to:

- Upload JPG, JPEG, and PNG images.
- Preview uploaded images.
- Classify images as REAL or FAKE.
- View prediction confidence and class probabilities.

## Project Structure

```text
deepfake_detector_app/
│
├── app/
│   └── app.py
│
├── models/
│   └── deepfake_detector_final.pth
│
├── results/
│   ├── confusion_matrix.png
│   ├── final_test_results.json
│   ├── finetuning_accuracy.png
│   ├── finetuning_loss.png
│   └── roc_curve.png
│
├── README.md
└── requirements.txt

## Limitations
This model was trained and evaluated on the 140K Real and Fake Faces
dataset. Its test performance does not guarantee reliable detection
of images from unseen generators, face-swapping techniques, or
deepfake videos.

The confidence score is a model output, not proof of authenticity.
Future Improvements
- Evaluate on external datasets.
- Test against unseen image-generation methods.
- Add video-based deepfake detection.
- Improve the user interface.
- Deploy the application online.

## Author
Priyanshi Patel

Electronics and Communication Engineering
=======
# pytorch-deepfake-detector
Deepfake image detection using PyTorch and pretrained EfficientNet-B0
>>>>>>> origin/main
