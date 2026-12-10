
import tensorflow.compat.v1 as tf
import numpy as np
import cv2
import re
from pathlib import Path

tf.disable_v2_behavior()

# Project paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "models" / "inference_graph"
    / "frozen_inference_graph.pb"
)

IMAGE_PATH = BASE_DIR / "test_images" / "image2.jpg"
LABEL_PATH = BASE_DIR / "scripts" / "gtsdb3_label_map.pbtxt"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load class labels
labels = {}

for item in re.findall(
    r"item\s*\{(.*?)\}",
    LABEL_PATH.read_text(encoding="utf-8"),
    re.DOTALL
):
    class_id = re.search(r"id:\s*(\d+)", item)
    name = re.search(r"""name:\s*['"]([^'"]+)['"]""", item)

    if class_id and name:
        labels[int(class_id.group(1))] = name.group(1)

# Load pretrained model
print("Loading model...")

detection_graph = tf.Graph()

with detection_graph.as_default():
    graph_def = tf.GraphDef()

    with tf.io.gfile.GFile(str(MODEL_PATH), "rb") as file:
        graph_def.ParseFromString(file.read())

    tf.import_graph_def(graph_def, name="")

print("Model loaded successfully!")

# Load input image
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image_expanded = np.expand_dims(image_rgb, axis=0)

# Run traffic sign detection
with tf.Session(graph=detection_graph) as sess:

    image_tensor = detection_graph.get_tensor_by_name(
        "image_tensor:0"
    )

    boxes = detection_graph.get_tensor_by_name(
        "detection_boxes:0"
    )

    scores = detection_graph.get_tensor_by_name(
        "detection_scores:0"
    )

    classes = detection_graph.get_tensor_by_name(
        "detection_classes:0"
    )

    num = detection_graph.get_tensor_by_name(
        "num_detections:0"
    )

    print("Detecting traffic signs...")

    boxes, scores, classes, num = sess.run(
        [boxes, scores, classes, num],
        feed_dict={image_tensor: image_expanded}
    )

# Draw bounding boxes
height, width = image.shape[:2]
detected_count = 0

for i in range(int(num[0])):

    score = float(scores[0][i])

    if score >= 0.5:

        ymin, xmin, ymax, xmax = boxes[0][i]

        x1 = int(xmin * width)
        y1 = int(ymin * height)
        x2 = int(xmax * width)
        y2 = int(ymax * height)

        class_id = int(classes[0][i])
        label = labels.get(class_id, f"Class {class_id}")

        text = f"{label}: {score * 100:.1f}%"

        cv2.rectangle(
            image, (x1, y1), (x2, y2),
            (0, 255, 0), 2
        )

        cv2.putText(
            image, text, (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (0, 255, 0), 2
        )

        detected_count += 1
        print(f"Detected: {text}")

# Save detection result
output_path = OUTPUT_DIR / "detected_image2.jpg"

if not cv2.imwrite(str(output_path), image):
    raise IOError("Could not save output image")

print(f"Total signs detected: {detected_count}")
print(f"Result saved to: {output_path}")

# Display result
cv2.imshow("Traffic Sign Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
