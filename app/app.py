
import streamlit as st
from pathlib import Path
import torch
import torch.nn as nn

from torchvision import models, transforms
from PIL import Image


# -----------------------------
# PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="Deepfake Detector",
    page_icon="🔍",
    layout="wide"
)


# -----------------------------
# MODEL CONFIGURATION
# -----------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "deepfake_detector_final.pth"
)


# -----------------------------
# IMAGE PREPROCESSING
# -----------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# -----------------------------
# LOAD MODEL
# -----------------------------

@st.cache_resource
def load_model():

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    model = models.efficientnet_b0(weights=None)

    num_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        num_features, 1
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model


model = load_model()


# -----------------------------
# PREDICTION FUNCTION
# -----------------------------

def predict_image(image):

    image = image.convert("RGB")

    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        output = model(image_tensor)

        real_probability = torch.sigmoid(output).item()

        fake_probability = 1 - real_probability

    if real_probability >= 0.5:
        prediction = "REAL"
        confidence = real_probability
    else:
        prediction = "FAKE"
        confidence = fake_probability

    return prediction, confidence, real_probability, fake_probability


# -----------------------------
# APPLICATION UI
# -----------------------------

st.title("🔍 Deepfake Detector")

st.write(
    "An AI-powered face image classification system "
    "built using PyTorch and EfficientNet-B0."
)

st.divider()

st.subheader("Upload an image")

uploaded_file = st.file_uploader(
    "Choose a face image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

    with col2:

        if st.button("Analyze Image", type="primary"):

            with st.spinner("Analyzing image..."):

                prediction, confidence, real_prob, fake_prob = (
                    predict_image(image)
                )

            st.subheader("Detection Result")

            if prediction == "REAL":

                st.success("Prediction: REAL")

            else:

                st.error("Prediction: FAKE")

            st.metric(
                "Prediction Confidence",
                f"{confidence * 100:.2f}%"
            )

            st.write(
                f"Real Probability: {real_prob * 100:.2f}%"
            )

            st.progress(real_prob)

            st.write(
                f"Fake Probability: {fake_prob * 100:.2f}%"
            )

            st.progress(fake_prob)


# -----------------------------
# ABOUT MODEL
# -----------------------------

st.divider()

st.subheader("About the Model")

st.write("""
- Architecture: EfficientNet-B0
- Framework: PyTorch
- Input image size: 224 × 224
- Dataset: 140K Real and Fake Faces
- Test accuracy: 98.63%
- ROC-AUC: 99.94%
""")

st.warning(
    "This model was evaluated on GAN-generated face images. "
    "Its predictions are not proof of authenticity and may "
    "not generalize to unseen generators or deepfake videos."
)

st.caption("Developed using PyTorch, torchvision and Streamlit.")
