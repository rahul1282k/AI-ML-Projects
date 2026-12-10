
# 🚦 AI Traffic Sign Detection

An interactive computer vision application for detecting
traffic signs in road images using a pretrained SSD
MobileNet V1 model and Streamlit.

## Project Overview

This project adapts an existing traffic sign detection
research implementation into an interactive application
using TensorFlow 2.15 compatibility APIs.

## Features

- Traffic sign detection from uploaded images
- Built-in sample images
- Bounding boxes and confidence scores
- Adjustable confidence threshold
- Detection statistics
- Downloadable detection results
- Interactive Streamlit interface

## Supported Categories

- Prohibitory signs
- Mandatory signs
- Danger signs

## Application Demo

![Application Demo](screenshots/demo.png)

## Technologies Used

- Python 3.10
- TensorFlow 2.15.0
- Streamlit 1.41.1
- OpenCV
- NumPy
- Pandas
- Pillow
- SSD MobileNet V1

## Project Structure

    traffic-sign-detection-ai/
    ├── models/
    ├── scripts/
    ├── test_images/
    ├── screenshots/
    ├── app.py
    ├── detect.py
    ├── requirements.txt
    ├── .gitignore
    ├── LICENSE
    └── README.md

## Installation

Create a virtual environment:

    python -m venv .venv

Activate it on Windows:

    .venv\Scripts\activate.bat

Install dependencies:

    pip install -r requirements.txt

## Model Download

Download the pretrained SSD MobileNet V1 model:

[Download Model](https://drive.google.com/open?id=1U31RhUvE1Urr5Q92AJynMvl-oFBVRxxg)

Extract the model so that the following file exists:

    models/inference_graph/frozen_inference_graph.pb

Model weights are not included in this repository.

## Run the Application

    python -m streamlit run app.py

Open http://localhost:8501 in your browser.

## My Contributions

- Adapted legacy TensorFlow inference code.
- Implemented a standalone image detection script.
- Integrated the pretrained model into Streamlit.
- Added interactive confidence threshold adjustment.
- Added detection statistics and image downloads.
- Configured a reproducible Python environment.

## Original Research and Attribution

This project builds upon the research:

"Evaluation of deep neural networks for traffic
sign detection systems."

Authors:
Álvaro Arcos-García,
Juan Antonio Álvarez-García,
Luis M. Soria-Morillo.

Neurocomputing, Volume 316, 2018, Pages 332–344.

https://doi.org/10.1016/j.neucom.2018.08.009

The pretrained model was provided by the original
research authors. This project does not claim to
have trained the model from scratch.

## Future Improvements

- Real-time video detection
- Webcam integration
- Modern object detection architectures
- Independent model performance evaluation
- Cloud deployment

## Limitations

This application detects three broad traffic sign
categories. Prediction confidence is not equivalent
to overall model accuracy.

For educational purposes only. Not intended for
real-world driving decisions.

## License

MIT License. Original copyright and license
notice are retained in the LICENSE file.






