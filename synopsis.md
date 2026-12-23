# Local Face and Facial Expression Detection

## Abstract

This project includes a static landing page and a local web application that
uses a computer's webcam to detect faces and estimate facial expressions in
real time. OpenCV finds face regions in each camera frame, and a pretrained
vision transformer classifies a face crop. The local page displays a box around
each detected face together with the model's top expression estimate and
confidence score. Vercel hosts the landing page only; the live camera app runs
on the local computer, so frames are not sent to Vercel or saved.

## Problem Statement

Viewing a webcam feed alone does not provide an automated indication of where a
face is or what expression the model estimates from it. The project combines
live face detection and expression classification in a simple local interface,
without requiring a hosted application.

## Objectives

- Detect faces from a live webcam stream.
- Estimate a facial-expression category for detected faces.
- Display the estimated category and confidence over the video.
- Provide a local browser landing page with controls to start and stop the feed.
- Keep camera processing local and avoid saving video frames.

## Proposed Method

1. The Python server loads OpenCV's Haar cascade detector and the
   `trpakov/vit-face-expression` image-classification model.
2. When the user starts the camera, OpenCV reads frames from the default camera.
3. Each frame is converted to grayscale for face detection.
4. Detected face crops are converted to RGB and passed to the expression model.
   Predictions are refreshed every five frames to reduce repeated inference.
5. OpenCV draws face boxes, the top expression estimate, its confidence, and
   the number of detected faces onto the frame.
6. The local server streams the annotated frames to the local page as MJPEG.
   Stopping the feed releases the camera.
7. Vercel serves `index.html` as a static project landing page. The
   `.vercelignore` file excludes local Python scripts and dependencies from
   deployment; the hosted camera control is disabled because Vercel cannot
   access the user's webcam.

## Tools and Requirements

- Python
- OpenCV (`opencv-python`)
- PyTorch (`torch`)
- Hugging Face Transformers (`transformers`)
- Pillow
- A webcam and a modern browser

The pretrained model may need to be downloaded the first time the app starts;
after it is cached, inference runs locally.

## Running the Application

From the project directory:

```powershell
pip install -r requirements.txt
python local_server.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) and select **Start camera**.
Select **Stop camera** to end the stream, or press **Ctrl+C** in the terminal to
stop the server.

## Expected Outcome

The browser shows a live camera preview with visible face boxes and an estimated
expression label and confidence score for detected faces. If the camera cannot
be opened, the page displays an error message.

## Scope and Limitations

This is a demonstration of face detection and expression classification, not
identity recognition. Expression labels are model estimates, not definitive
readings of a person's emotions. Results may be affected by lighting, pose,
occlusion, camera quality, and model bias. Inference uses the CPU and may reduce
the stream frame rate. The local app binds to `127.0.0.1`; the Vercel deployment
is a static landing page and does not provide live camera detection.
