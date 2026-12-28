"""Serve the face and expression detector for browser camera frames."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import threading

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from transformers import pipeline


HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))
MAX_FRAME_BYTES = 2_000_000
MAX_FRAME_PIXELS = 640 * 480
CASCADE_PATH = (
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

face_detector = cv2.CascadeClassifier(CASCADE_PATH)
if face_detector.empty():
    raise RuntimeError("Could not load the OpenCV face detection model.")

print("Loading facial expression model...", flush=True)
emotion_model = pipeline(
    "image-classification",
    model="trpakov/vit-face-expression",
    device=-1,
)
print("Facial expression model loaded.", flush=True)

inference_lock = threading.Lock()


def detect_faces(rgb_frame: np.ndarray) -> bytes:
    gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(40, 40),
    )

    for (x, y, width, height) in faces:
        face = Image.fromarray(rgb_frame[y:y + height, x:x + width])
        prediction = emotion_model(face)[0]
        expression = str(prediction["label"])
        confidence = float(prediction["score"])

        cv2.rectangle(
            rgb_frame,
            (x, y),
            (x + width, y + height),
            (55, 225, 160),
            2,
        )
        cv2.putText(
            rgb_frame,
            "%s %.1f%%" % (expression.upper(), confidence * 100),
            (x, max(y - 10, 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (55, 225, 160),
            2,
        )

    cv2.putText(
        rgb_frame,
        "Faces: %s" % len(faces),
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (55, 225, 160),
        2,
    )

    encoded, jpeg = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
    )
    if not encoded:
        raise RuntimeError("Could not encode the processed camera frame.")
    return jpeg.tobytes()


class FaceDetectionHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = self.path.partition("?")[0]
        if path == "/" or path == "/index.html":
            page = Path(__file__).with_name("index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(page)
            return

        if path == "/health":
            body = json.dumps({"status": "ok"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_error(404, "Not found")

    def do_POST(self) -> None:
        if self.path.partition("?")[0] != "/detect":
            self.send_error(404, "Not found")
            return

        if self.headers.get_content_type() != "image/jpeg":
            self.send_error(415, "Send a JPEG frame.")
            return

        try:
            content_length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.send_error(400, "Invalid content length.")
            return

        if content_length <= 0:
            self.send_error(400, "The camera frame is empty.")
            return
        if content_length > MAX_FRAME_BYTES:
            self.send_error(413, "The camera frame is too large.")
            return

        payload = self.rfile.read(content_length)
        if len(payload) != content_length:
            self.send_error(400, "Incomplete camera frame.")
            return

        try:
            with Image.open(BytesIO(payload)) as image:
                if image.format != "JPEG":
                    self.send_error(415, "Send a JPEG frame.")
                    return
                width, height = image.size
                if width * height > MAX_FRAME_PIXELS:
                    self.send_error(413, "The camera frame dimensions are too large.")
                    return
                rgb_frame = np.array(image.convert("RGB"))
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
            self.send_error(400, "The camera frame is not a valid JPEG.")
            return

        if not inference_lock.acquire(blocking=False):
            self.send_error(503, "The detection server is busy. Try again shortly.")
            return
        try:
            processed_jpeg = detect_faces(rgb_frame)
        finally:
            inference_lock.release()

        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(processed_jpeg)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(processed_jpeg)

    def log_message(self, format: str, *args: object) -> None:
        print("%s - %s" % (self.address_string(), format % args), flush=True)


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), FaceDetectionHandler)
    print("Serving face detection on %s:%s." % (HOST, PORT), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping face detection server.", flush=True)
    finally:
        server.server_close()
