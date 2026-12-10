
import streamlit as st
import tensorflow.compat.v1 as tf
import numpy as np
import cv2
import re
import pandas as pd
from PIL import Image
from pathlib import Path
from io import BytesIO

tf.disable_v2_behavior()

st.set_page_config(
    page_title="AI Traffic Sign Detection",
    page_icon="🚦",
    layout="wide"
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "models" / "inference_graph"
    / "frozen_inference_graph.pb"
)

LABEL_PATH = (
    BASE_DIR / "scripts" / "gtsdb3_label_map.pbtxt"
)

# Load pretrained model
@st.cache_resource
def load_model():
    graph = tf.Graph()

    with graph.as_default():
        graph_def = tf.GraphDef()

        with tf.io.gfile.GFile(str(MODEL_PATH), "rb") as f:
            graph_def.ParseFromString(f.read())

        tf.import_graph_def(graph_def, name="")

    return graph


# Load traffic sign labels
@st.cache_data
def load_labels():
    labels = {}

    for item in re.findall(
        r"item\s*\{(.*?)\}",
        LABEL_PATH.read_text(encoding="utf-8"),
        re.DOTALL
    ):
        class_id = re.search(r"id:\s*(\d+)", item)
        name = re.search(
            r"""name:\s*['"]([^'"]+)['"]""",
            item
        )

        if class_id and name:
            labels[int(class_id.group(1))] = name.group(1)

    return labels


# Detection function
def detect_signs(image, threshold):

    graph = load_model()
    labels = load_labels()

    image = np.array(image.convert("RGB"))
    output = image.copy()

    with tf.Session(graph=graph) as sess:
        boxes, scores, classes, num = sess.run(
            [
                graph.get_tensor_by_name("detection_boxes:0"),
                graph.get_tensor_by_name("detection_scores:0"),
                graph.get_tensor_by_name("detection_classes:0"),
                graph.get_tensor_by_name("num_detections:0")
            ],
            feed_dict={
                graph.get_tensor_by_name("image_tensor:0"):
                np.expand_dims(image, axis=0)
            }
        )

    height, width = image.shape[:2]
    results = []

    for i in range(int(num[0])):

        score = float(scores[0][i])

        if score >= threshold:

            ymin, xmin, ymax, xmax = boxes[0][i]

            x1 = max(0, int(xmin * width))
            y1 = max(0, int(ymin * height))
            x2 = min(width - 1, int(xmax * width))
            y2 = min(height - 1, int(ymax * height))

            class_id = int(classes[0][i])
            label = labels.get(
                class_id, f"Class {class_id}"
            )

            text = f"{label}: {score * 100:.1f}%"

            cv2.rectangle(
                output, (x1, y1), (x2, y2),
                (0, 255, 0), 3
            )

            cv2.putText(
                output, text,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2
            )

            results.append({
                "Traffic Sign": label,
                "Confidence (%)": round(score * 100, 2)
            })

    return output, results


# Main application
st.title("🚦 AI Traffic Sign Detection")

st.markdown(
    "Traffic sign detection using Deep Learning "
    "and Computer Vision."
)

# Sidebar
st.sidebar.header("Model Settings")

threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.5,
    step=0.05
)

st.sidebar.info("Model: SSD MobileNet V1")

st.sidebar.markdown("""
### Supported Categories
- Prohibitory
- Mandatory
- Danger

### Technologies
- Python
- TensorFlow
- OpenCV
- Streamlit
""")

# Select input source
source = st.radio(
    "Select image source",
    ["Upload Image", "Sample Image"],
    horizontal=True
)

image = None

if source == "Upload Image":

    uploaded_file = st.file_uploader(
        "Upload a road image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

else:

    sample = st.selectbox(
        "Choose a sample image",
        ["image1.jpg", "image2.jpg"]
    )

    image = Image.open(
        BASE_DIR / "test_images" / sample
    ).convert("RGB")


# Display detection results
if image is not None:

    with st.spinner("Detecting traffic signs..."):
        output, results = detect_signs(
            image, threshold
        )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Detection Result")
        st.image(output, use_container_width=True)

    st.divider()
    st.subheader("Detection Statistics")

    m1, m2, m3 = st.columns(3)

    m1.metric("Signs Detected", len(results))

    average = (
        np.mean([r["Confidence (%)"] for r in results])
        if results else 0
    )

    m2.metric(
        "Average Confidence",
        f"{average:.1f}%" if results else "N/A"
    )

    m3.metric(
        "Confidence Threshold",
        f"{threshold * 100:.0f}%"
    )

    if results:

        st.success("Traffic signs detected successfully!")

        st.dataframe(
            pd.DataFrame(results),
            use_container_width=True
        )

    else:
        st.warning(
            "No traffic signs detected. "
            "Try lowering the confidence threshold."
        )

    # Download detection result
    buffer = BytesIO()
    Image.fromarray(output).save(buffer, format="JPEG")

    st.download_button(
        label="Download Detection Result",
        data=buffer.getvalue(),
        file_name="detected_traffic_signs.jpg",
        mime="image/jpeg"
    )

else:
    st.info("Upload an image or select a sample to begin.")

st.divider()

st.caption(
    "Traffic Sign Detection | Computer Vision Project"
)

st.caption(
    "For educational purposes only. "
    "Not intended for real-world driving decisions."
)
