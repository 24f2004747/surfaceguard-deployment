
import streamlit as st
import torch
import numpy as np
import segmentation_models_pytorch as smp
from PIL import Image
from pathlib import Path

st.set_page_config(
    page_title="SurfaceGuard AI",
    page_icon="🔍",
    layout="wide"
)

HEIGHT, WIDTH = 128, 800

CLASSES = ["Defect A", "Defect B", "Defect C", "Defect D"]
THRESHOLDS = [0.25, 0.15, 0.20, 0.15]
MIN_AREAS = [32, 256, 32, 128]

COLORS = [
    (255, 60, 60),
    (50, 130, 255),
    (255, 210, 0),
    (50, 220, 120)
]

torch.set_num_threads(2)


@st.cache_resource
def load_model():
    model = smp.Unet(
        encoder_name="efficientnet-b0",
        encoder_weights=None,
        in_channels=1,
        classes=4,
        activation=None
    )

    path = Path(__file__).parent / "efficientnet_unet_best.pth"

    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)
    )

    model.eval()
    return model


@torch.inference_mode()
def predict(model, image):
    image = image.convert("L").resize((WIDTH, HEIGHT))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)

    p = torch.sigmoid(model(x).float())
    p += torch.sigmoid(model(x.flip(3)).float()).flip(3)
    p += torch.sigmoid(model(x.flip(2)).float()).flip(2)
    p += torch.sigmoid(model(x.flip(2, 3)).float()).flip(2, 3)
    p = p / 4

    probs = (p * 255).round().byte().numpy()[0]
    probs = probs.astype(np.float32) / 255.0

    masks = []

    for k in range(4):
        mask = probs[k] >= THRESHOLDS[k]

        if mask.sum() < MIN_AREAS[k]:
            mask[:] = False

        masks.append(mask)

    return image, masks


def create_overlay(image, masks):
    original = np.array(image.convert("RGB"))
    overlay = original.copy()

    for mask, color in zip(masks, COLORS):
        overlay[mask] = (
            0.4 * overlay[mask] +
            0.6 * np.array(color)
        ).astype(np.uint8)

    return overlay


st.title("SurfaceGuard AI")
st.caption("Industrial Surface Defect Detection and Segmentation")

with st.sidebar:
    st.header("Model Information")
    st.write("Architecture: EfficientNet-B0 U-Net")
    st.write("Input size: 128 × 800")
    st.write("Defect classes: 4")
    st.write("Test-time augmentation: Enabled")

    st.divider()

    st.metric("Validation Score", "0.7144")
    st.metric("Validation F1 Score", "0.7183")

    st.divider()
    st.write("IIT Madras BS Degree")
    st.write("DL & GenAI Project")
    st.write("Mohith Nag Chowdary Sudanagunta")
    st.write("24f2004747")

st.write(
    "Upload an industrial surface image to identify "
    "and visualize surface defects using deep learning."
)

uploaded_file = st.file_uploader(
    "Upload surface image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Detect Defects", type="primary"):

        with st.spinner("Analyzing surface image..."):
            model = load_model()
            processed, masks = predict(model, image)
            overlay = create_overlay(processed, masks)

        st.subheader("Segmentation Results")

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                processed,
                caption="Original Surface",
                use_container_width=True
            )

        with col2:
            st.image(
                overlay,
                caption="Predicted Defects",
                use_container_width=True
            )

        detected = sum(bool(mask.any()) for mask in masks)

        if detected:
            st.warning(f"{detected} defect categories detected.")
        else:
            st.success("No defects detected by the model.")

        st.subheader("Defect Analysis")

        cols = st.columns(4)

        for k, col in enumerate(cols):
            pixels = int(masks[k].sum())
            area = pixels / (HEIGHT * WIDTH) * 100

            with col:
                st.metric(CLASSES[k], f"{area:.2f}%")

                if pixels > 0:
                    st.write("Detected")
                else:
                    st.write("Not detected")

                st.image(
                    masks[k].astype(np.uint8) * 255,
                    caption=f"{CLASSES[k]} Mask",
                    use_container_width=True
                )

        st.caption("Red: Defect A | Blue: Defect B | Yellow: Defect C | Green: Defect D")

st.divider()
st.caption("SurfaceGuard AI | DL & GenAI Project | IIT Madras BS")
