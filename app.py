import io
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageOps
from torchvision import models, transforms


# ============================================================
# TRUSTSKIN AI — E04 INFERENCE APPLICATION
# Frozen model: EfficientNet-B0, E04, epoch 30
# No training, fine-tuning, or dataset access in this application.
# ============================================================

ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = (
    ROOT / "models" / "trustskin_efficientnet_b0_e04_epoch30.pt"
)

CLASS_NAMES = [
    "actinic_keratosis",
    "basal_cell_carcinoma",
    "benign_keratosis",
    "dermatofibroma",
    "healthy_skin",
    "melanoma",
    "monkeypox",
    "nevus",
    "vascular_lesion",
]

DISPLAY_NAMES = {
    "actinic_keratosis": "Actinic keratosis",
    "basal_cell_carcinoma": "Basal cell carcinoma",
    "benign_keratosis": "Benign keratosis",
    "dermatofibroma": "Dermatofibroma",
    "healthy_skin": "Healthy skin",
    "melanoma": "Melanoma",
    "monkeypox": "Monkeypox",
    "nevus": "Nevus",
    "vascular_lesion": "Vascular lesion",
}

EXPECTED_SHA256 = (
    "4c84b4bb90c5ee0907479b9405413ef4"
    "d3f032a815fcf177a1f09cea6bd4d748"
)

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@st.cache_resource(show_spinner="Loading the frozen E04 model...")
def load_model():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}"
        )

    actual_hash = sha256_file(CHECKPOINT_PATH)
    if actual_hash != EXPECTED_SHA256:
        raise RuntimeError(
            "Checkpoint SHA-256 verification failed. "
            "The application will not load an unexpected model file."
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # EfficientNet-B0 architecture used by E04.
    model = models.efficientnet_b0(weights=None)
    model.classifier[0] = torch.nn.Dropout(p=0.40)
    model.classifier[1] = torch.nn.Linear(1280, len(CLASS_NAMES))

    # This is a trusted, locally generated project checkpoint.
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise RuntimeError(
            "Unexpected checkpoint format: expected a 'model' state dictionary."
        )

    saved_classes = checkpoint.get("classes")
    if saved_classes is not None:
        saved_classes = [str(x) for x in saved_classes]
        if saved_classes != CLASS_NAMES:
            raise RuntimeError(
                "Checkpoint class order does not match the application's "
                "documented class order. Refusing to continue."
            )

    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device)
    model.eval()

    return model, device


def make_gradcam(model, input_tensor, target_class: int):
    """
    Grad-CAM using the final EfficientNet feature block.
    Returns a normalized 224x224 heatmap in [0, 1].
    """
    activations = {}
    gradients = {}

    target_layer = model.features[-1]

    def forward_hook(_module, _inputs, output):
        activations["value"] = output
        output.register_hook(
            lambda grad: gradients.__setitem__("value", grad)
        )

    handle = target_layer.register_forward_hook(forward_hook)

    try:
        model.zero_grad(set_to_none=True)

        # Gradients are required for Grad-CAM.
        with torch.enable_grad():
            logits = model(input_tensor)
            score = logits[0, target_class]
            score.backward()

        if "value" not in activations or "value" not in gradients:
            raise RuntimeError("Grad-CAM activation or gradient was not captured.")

        feature_maps = activations["value"]
        grads = gradients["value"]

        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * feature_maps).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )

        cam = cam[0, 0]
        cam_min = cam.min()
        cam_max = cam.max()
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return cam.detach().cpu().numpy()

    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)


def create_gradcam_overlay(original_image: Image.Image, heatmap: np.ndarray):
    """
    Creates a heatmap overlay without requiring OpenCV.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.cm as cm

    base = original_image.resize((224, 224)).convert("RGB")
    heatmap_rgb = cm.jet(heatmap)[..., :3]
    heatmap_image = Image.fromarray(
        np.uint8(np.clip(heatmap_rgb, 0, 1) * 255)
    ).convert("RGB")

    return Image.blend(base, heatmap_image, alpha=0.40)



# -------------------------- PAGE ----------------------------

st.set_page_config(
    page_title="TrustSkin AI | Research Prototype",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Warm, restrained styling: a clinical-research feel rather than a dark AI dashboard.
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --page: #f5f6f2;
        --surface: #ffffff;
        --surface-soft: #f0f4ef;
        --ink: #24332d;
        --muted: #68766f;
        --line: #e2e8e1;
        --green: #557b68;
        --green-dark: #365b49;
        --green-pale: #e8f0e9;
        --amber-bg: #fbf4e6;
        --amber-line: #ead9b5;
        --amber-ink: #70552a;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--ink);
    }
    .stApp { background: var(--page); }
    [data-testid="stHeader"] { background: rgba(245,246,242,0.92); }
    [data-testid="stToolbar"] { right: 1rem; }
    .block-container {
        max-width: 1180px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }
    h1, h2, h3, h4 {
        font-family: 'Manrope', sans-serif !important;
        color: var(--ink) !important;
        letter-spacing: -0.025em;
    }
    h1 { font-size: 2.25rem !important; font-weight: 800 !important; }
    h2 { font-size: 1.45rem !important; font-weight: 700 !important; }
    h3, h4 { font-weight: 700 !important; }
    p, li, label, .stCaption { color: var(--ink); }
    [data-testid="stFileUploader"] {
        background: var(--surface);
        border: 1px dashed #a9bcae;
        border-radius: 16px;
        padding: 0.75rem 1rem;
    }
    [data-testid="stFileUploader"] section {
        background: transparent;
        border: 0;
    }
    [data-testid="stFileUploader"] button {
        background: var(--green) !important;
        color: white !important;
        border: 0 !important;
        border-radius: 9px !important;
    }
    [data-testid="stMetric"] {
        background: var(--green-pale);
        border: 1px solid #d9e6db;
        border-radius: 14px;
        padding: 1rem 1.1rem;
    }
    [data-testid="stMetricLabel"] { color: var(--muted) !important; }
    [data-testid="stMetricValue"] {
        color: var(--green-dark) !important;
        font-family: 'Manrope', sans-serif;
    }
    [data-testid="stProgress"] > div > div {
        background: var(--green) !important;
        border-radius: 20px;
    }
    [data-testid="stProgress"] > div {
        background: #e7ece6 !important;
        border-radius: 20px;
    }
    [data-testid="stExpander"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 12px;
    }
    div[data-testid="stAlert"] {
        border-radius: 12px;
    }
    .brand-row {
        display: flex; align-items: center; gap: 12px;
        margin-bottom: 0.6rem;
    }
    .brand-mark {
        width: 42px; height: 42px; border-radius: 13px;
        display: flex; align-items: center; justify-content: center;
        background: var(--green-pale); color: var(--green-dark);
        font-size: 22px;
    }
    .brand-name {
        font-family: 'Manrope', sans-serif; font-weight: 800;
        font-size: 1.05rem; letter-spacing: -0.02em; color: var(--ink);
    }
    .eyebrow {
        color: var(--green-dark); text-transform: uppercase;
        font-size: 0.72rem; font-weight: 700; letter-spacing: 0.12em;
        margin-bottom: 0.4rem;
    }
    .lead { color: var(--muted); font-size: 1.04rem; max-width: 760px; }
    .panel {
        background: var(--surface); border: 1px solid var(--line);
        border-radius: 16px; padding: 1.15rem 1.25rem;
        margin: 0.35rem 0 1rem 0;
    }
    .panel-title {
        font-family: 'Manrope', sans-serif; font-weight: 700;
        font-size: 1rem; color: var(--ink); margin-bottom: 0.25rem;
    }
    .panel-note { color: var(--muted); font-size: 0.86rem; }
    .result-label {
        color: var(--muted); font-size: 0.78rem;
        text-transform: uppercase; letter-spacing: 0.08em; font-weight: 700;
    }
    .result-name {
        font-family: 'Manrope', sans-serif; font-size: 1.45rem;
        font-weight: 800; color: var(--green-dark); margin: 0.2rem 0 0.4rem;
    }
    .soft-warning {
        background: var(--amber-bg); border: 1px solid var(--amber-line);
        border-left: 4px solid #c49a50; border-radius: 12px;
        padding: 0.9rem 1rem; color: var(--amber-ink);
        font-size: 0.9rem; line-height: 1.55;
    }
    .footer {
        border-top: 1px solid var(--line); margin-top: 2rem;
        padding-top: 1rem; color: var(--muted); font-size: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="brand-row">
      <div class="brand-mark">✳</div>
      <div class="brand-name">TrustSkin AI</div>
    </div>
    <div class="eyebrow">Academic research prototype</div>
    <h1>Skin-lesion image analysis</h1>
    <p class="lead">
      An experimental image-classification interface using a frozen
      EfficientNet-B0 model. Explore its outputs alongside a qualitative
      Grad-CAM visualization.
    </p>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="soft-warning">
      <strong>Important medical disclaimer.</strong> TrustSkin AI is an
      academic research prototype, not a medical device. Do not use it to
      diagnose, rule out, or treat any condition. It cannot replace assessment
      by a qualified dermatologist. If a lesion is new, changing, bleeding,
      painful, or otherwise concerning, seek professional medical evaluation
      regardless of this application's output.
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")
with st.expander("About this model and its evaluation", expanded=False):
    st.markdown(
        """
        - **Architecture:** EfficientNet-B0
        - **Experiment:** E04, selected epoch 30
        - **Input:** RGB image; 224 × 224 after documented preprocessing
        - **Output:** Nine model classes
        - **Validation accuracy:** 80.89%
        - **Validation macro-F1:** 82.23%
        - **Validation melanoma recall:** 68.54%

        These are validation-set results, not independent clinical performance
        estimates. The project history includes earlier access to the test
        split in experiment E03. Independent external and prospective
        validation have not been established.

        Grad-CAM is a qualitative visualization. It does not prove that the
        model used medically meaningful features or accurately localized a
        lesion. Displayed scores are softmax model outputs, not calibrated
        clinical risks or probabilities of disease.
        """
    )

st.markdown("### Image assessment")
st.markdown(
    '<p class="panel-note">Upload one JPG, JPEG, PNG, or WEBP image. '
    'For privacy, avoid images containing identifying information.</p>',
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "webp"],
    help="Use a clear, well-lit image. Avoid including identifying information.",
    label_visibility="collapsed",
)

if uploaded_file is not None:
    try:
        image_bytes = uploaded_file.getvalue()
        original_image = Image.open(io.BytesIO(image_bytes))
        original_image = ImageOps.exif_transpose(original_image).convert("RGB")

        st.write("")
        with st.spinner("Analyzing image with the frozen E04 model..."):
            model, device = load_model()

            input_tensor = IMAGE_TRANSFORM(original_image).unsqueeze(0)
            input_tensor = input_tensor.to(device)

            # Inference is performed on one image at a time.
            model.eval()
            with torch.no_grad():
                logits = model(input_tensor)
                probabilities = torch.softmax(logits, dim=1)[0]

            predicted_index = int(torch.argmax(probabilities).item())
            predicted_class = CLASS_NAMES[predicted_index]
            predicted_score = float(probabilities[predicted_index].item())

            # Grad-CAM requires gradients; it is computed separately.
            heatmap = make_gradcam(model, input_tensor, predicted_index)
            overlay = create_gradcam_overlay(original_image, heatmap)

        st.markdown("## Image review")
        image_col, cam_col = st.columns(2, gap="large")
        with image_col:
            st.markdown(
                '<div class="panel-title">Uploaded image</div>',
                unsafe_allow_html=True,
            )
            st.image(original_image, width="stretch")
        with cam_col:
            st.markdown(
                '<div class="panel-title">Grad-CAM overlay</div>',
                unsafe_allow_html=True,
            )
            st.image(
                overlay,
                width="stretch",
                caption=(
                    "Qualitative activation map only — not lesion segmentation "
                    "or a diagnostic explanation."
                ),
            )

        st.write("")
        st.markdown("## Model output")
        st.markdown(
            f"""
            <div class="panel">
              <div class="result-label">Highest-scoring model class</div>
              <div class="result-name">{DISPLAY_NAMES[predicted_class]}</div>
              <div class="panel-note">Softmax model score</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        metric_col, note_col = st.columns([1, 2], gap="large")
        with metric_col:
            st.metric("Top-class score", f"{predicted_score * 100:.2f}%")
        with note_col:
            st.markdown(
                """
                <div class="panel-note" style="padding: 0.65rem 0;">
                This number is the model's softmax output for this image.
                It is not a calibrated clinical probability or an estimate
                of disease risk.
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("### Scores across all nine classes")
        st.caption("Classes are ordered from highest to lowest model score.")

        sorted_indices = torch.argsort(
            probabilities,
            descending=True,
        ).tolist()

        for index in sorted_indices:
            class_name = CLASS_NAMES[index]
            score = float(probabilities[index].item())
            label_col, value_col = st.columns([5, 1])
            with label_col:
                st.markdown(
                    f"**{DISPLAY_NAMES[class_name]}**"
                )
            with value_col:
                st.markdown(
                    f"<div style='text-align:right;color:#557b68;"
                    f"font-weight:700'>{score * 100:.2f}%</div>",
                    unsafe_allow_html=True,
                )
            st.progress(score)

        st.markdown(
            """
            <div class="soft-warning">
              Do not use these results to make medical decisions. A low score
              does not rule out a condition, and a high score does not confirm
              one. Please consult a qualified healthcare professional for
              medical concerns.
            </div>
            """,
            unsafe_allow_html=True,
        )

    except Exception as error:
        st.error(
            "The image could not be processed. Check the application "
            "terminal for the technical error."
        )
        st.exception(error)

st.markdown(
    """
    <div class="footer">
      TrustSkin AI &nbsp;·&nbsp; Academic research prototype &nbsp;·&nbsp;
      Frozen E04 EfficientNet-B0 &nbsp;·&nbsp; Not for clinical diagnosis
    </div>
    """,
    unsafe_allow_html=True,
)
