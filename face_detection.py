
import cv2

# Load Haar Cascade face detection model
face_cap = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Check whether model loaded successfully
if face_cap.empty():
    print("Error: Face detection model not loaded!")
    exit()

# Start webcam
video_cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not video_cap.isOpened():
    print("Error: Webcam not opening!")
    exit()

print("Face detection started...")

while True:

    ret, video_data = video_cap.read()

    if not ret:
        print("Cannot read webcam frame")
        break

    # Convert to grayscale
    gray = cv2.cvtColor(video_data, cv2.COLOR_BGR2GRAY)

    # Improve image contrast
    gray = cv2.equalizeHist(gray)

    # Detect faces
    faces = face_cap.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(40, 40)
    )

    # Draw rectangles around faces
    for (x, y, w, h) in faces:
        cv2.rectangle(
            video_data,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

    # Display number of faces
    cv2.putText(
        video_data,
        "Faces Detected: " + str(len(faces)),
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Display live video
    cv2.imshow("Face Detection", video_data)

    # Press A to exit
    if cv2.waitKey(1) & 0xFF == ord('a'):
        break

video_cap.release()
cv2.destroyAllWindows()

import cv2
from transformers import pipeline
from PIL import Image

print("Loading facial expression AI model...")

# Load pretrained expression recognition model
emotion_model = pipeline(
    "image-classification",
    model="trpakov/vit-face-expression",
    device=-1
)

print("Model loaded successfully!")

# Load face detector
face_cap = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Open webcam
video_cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not video_cap.isOpened():
    print("Camera not detected!")
    exit()

frame_count = 0
last_expression = "Detecting..."
last_confidence = 0.0

while True:

    ret, frame = video_cap.read()

    if not ret:
        print("Cannot read webcam")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cap.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    frame_count += 1

    for (x, y, w, h) in faces:

        face = frame[y:y+h, x:x+w]

        # Run AI prediction every 5 frames
        if frame_count % 5 == 0:
            rgb_face = cv2.cvtColor(
                face, cv2.COLOR_BGR2RGB
            )

            pil_face = Image.fromarray(rgb_face)

            predictions = emotion_model(pil_face)

            last_expression = predictions[0]["label"]
            last_confidence = predictions[0]["score"]

        # Draw rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        # Display expression
        text = (
            f"{last_expression.upper()} "
            f"{last_confidence * 100:.1f}%"
        )

        cv2.putText(
            frame,
            text,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow("Facial Expression Detection", frame)

    # Press A to exit
    if cv2.waitKey(1) & 0xFF == ord('a'):
        break

video_cap.release()
cv2.destroyAllWindows()
