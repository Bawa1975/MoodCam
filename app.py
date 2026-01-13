import json
import cv2
import numpy as np
import tensorflow as tf

MODEL_PATH = "moodcam_best.keras"
LABELS_PATH = "labels.json"
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# === Load model + labels ===
model = tf.keras.models.load_model(MODEL_PATH)
with open(LABELS_PATH) as f:
    labels = json.load(f)

# === Face detector ===
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
if face_cascade.empty():
    raise RuntimeError("Could not load Haar cascade. Ensure OpenCV is installed correctly.")

# === Bonus visuals ===
EMOJI = {
    "happy":"🙂","sad":"😢","angry":"😠","surprise":"😮",
    "fear":"😨","disgust":"🤢","neutral":"😐"
}
COLORS = {
    "happy": (0,255,0),      # green
    "sad": (255,0,0),        # blue/red-ish
    "angry": (0,0,255),      # red
    "surprise": (255,255,0), # yellow
    "fear": (255,0,255),     # magenta
    "disgust": (0,255,255),  # cyan
    "neutral": (200,200,200)
}
show_bar = False  # toggle with 'b'

def preprocess(gray_face):
    """Resize to 48x48, normalize [0,1], add channel and batch dims."""
    img = cv2.resize(gray_face, (48, 48))
    img = img.astype("float32") / 255.0
    return np.expand_dims(img[..., None], axis=0)  # (1,48,48,1)

def open_camera():
    """Try backends/indices that work well on macOS; fall back to any."""
    tries = [
        (0, cv2.CAP_AVFOUNDATION),  # best for macOS
        (1, cv2.CAP_AVFOUNDATION),
        (0, cv2.CAP_ANY),
        (1, cv2.CAP_ANY),
        (2, cv2.CAP_ANY),
    ]
    for index, backend in tries:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            return cap
        cap.release()
    return None

cap = open_camera()
if cap is None or not cap.isOpened():
    raise RuntimeError(
        "Could not open webcam. After granting Camera permission in System Settings, "
        "fully quit and reopen your terminal/IDE, then try again."
    )

print("Press 'q' or ESC to quit. Press 'b' to toggle probability bars.")
while True:
    ok, frame = cap.read()
    if not ok:
        print("Frame grab failed.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

    # On-screen hint
    cv2.putText(frame, "q/ESC quit  |  b bars on/off", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    if len(faces) > 0:
        # Choose the largest face (principal)
        (x, y, w, h) = max(faces, key=lambda r: r[2]*r[3])
        roi = gray[y:y+h, x:x+w]

        pred = model.predict(preprocess(roi), verbose=0)[0]
        idx = int(np.argmax(pred))
        label = labels[idx]
        conf = float(np.max(pred))

        # Bonus: colored frame + emoji label
        color = COLORS.get(label, (0,255,0))
        emo = EMOJI.get(label, "🙂")
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
        cv2.putText(frame, f"{emo} {label} ({conf:.2f})", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)

        # Bonus: probability bars (toggle with 'b')
        if show_bar:
            bars_x, bars_y = 10, 60
            for i, (cls, p) in enumerate(zip(labels, pred)):
                pct = int(p * 100)
                # bar background
                cv2.rectangle(frame, (bars_x, bars_y + 22*i),
                              (bars_x + 200, bars_y + 16 + 22*i), (40,40,40), 1)
                # bar fill
                cv2.rectangle(frame, (bars_x, bars_y + 22*i),
                              (bars_x + int(2*pct), bars_y + 16 + 22*i), (70,70,70), -1)
                cv2.putText(frame, f"{cls}: {pct:3d}%", (bars_x + 5, bars_y + 15 + 22*i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    cv2.imshow("MoodCam", frame)

    # Key handling
    k = cv2.waitKey(1) & 0xFF
    if k == ord('b'):
        show_bar = not show_bar
    if k == ord('q') or k == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
