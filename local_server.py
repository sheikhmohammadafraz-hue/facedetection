"""Run the webcam-based face and expression demo on this computer."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
from PIL import Image
from transformers import pipeline


HOST = "127.0.0.1"
PORT = 8000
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


class FaceDetectionHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = self.path.partition("?")[0]
        if path == "/" or path == "/index.html":
            page = Path(__file__).with_name("index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
            return

        if path == "/video_feed":
            self.stream_video()
            return

        self.send_error(404, "Not found")

    def stream_video(self) -> None:
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            self.send_error(
                503,
                "Camera not available. Check that it is connected and not in use.",
            )
            return

        self.send_response(200)
        self.send_header(
            "Content-Type", "multipart/x-mixed-replace; boundary=frame"
        )
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.end_headers()

        try:
            frame_count = 0
            last_expression = "Detecting..."
            last_confidence = 0.0

            while True:
                success, frame = camera.read()
                if not success:
                    break

                frame_count += 1
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_detector.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=4,
                    minSize=(40, 40),
                )

                for (x, y, width, height) in faces:
                    if frame_count == 1 or frame_count % 5 == 0:
                        face = frame[y:y + height, x:x + width]
                        rgb_face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                        prediction = emotion_model(Image.fromarray(rgb_face))[0]
                        last_expression = str(prediction["label"])
                        last_confidence = float(prediction["score"])

                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x + width, y + height),
                        (55, 225, 160),
                        2,
                    )
                    label = "%s %.1f%%" % (
                        last_expression.upper(),
                        last_confidence * 100,
                    )
                    cv2.putText(
                        frame,
                        label,
                        (x, max(y - 10, 22)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (55, 225, 160),
                        2,
                    )

                cv2.putText(
                    frame,
                    "Faces: %s | Expression updates every 5 frames" % len(faces),
                    (20, 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (55, 225, 160),
                    2,
                )

                encoded, jpeg = cv2.imencode(".jpg", frame)
                if not encoded:
                    continue

                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n\r\n")
                self.wfile.write(jpeg.tobytes())
                self.wfile.write(b"\r\n")
        except ConnectionError:
            pass
        finally:
            camera.release()

    def log_message(self, format: str, *args: object) -> None:
        print("%s - %s" % (self.address_string(), format % args))


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), FaceDetectionHandler)
    print("Open http://%s:%s in your browser." % (HOST, PORT))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping local face detection server.")
    finally:
        server.server_close()
