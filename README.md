MoodCam - Real-Time Facial Emotion Recognition 
MoodCam trains a CNN on grayscale facial expressions and runs a real-time webcam app that draws a bounding box and predicted emotion label. 
Author : Agamjot Bawa & Nicolas Nguyen
Environment : macOS (Apple Silicon), Python 3.12, TensorFlow 2.20, OpenCV 4.x

1. Project Structure : 
MoodCam
├─ notebook/
│  └─ MoodCam.ipynb
├─ models/
│  └─ moodcam_best.keras
├─ labels.json
├─ app.py
├─ README.md
├─ requirements.txt

2. What this does 
Notebook (Colab) : EDA —> preprocessing —> training —> evaluation —> export model. 
App (local) : Captures webcam, detects the principal face, shows emotion label, confidence, emoji, Color-coded box.

3. Train On google Colab (GPU)
 Open Colab → Runtime → Change runtime type → GPU
Mount Drive and load dataset (folder-per-class), create train_ds/val_ds.
Preprocess: grayscale 48×48, normalize /255.0, light augmentation.
Train:
	•	Baseline CNN (fast), and/or
	•	MobileNetV2 transfer learning (better accuracy).
	•	Use callbacks: ModelCheckpoint, EarlyStopping, ReduceLROnPlateau.
Evaluate: show validation accuracy, classification report, confusion matrix.
Export artifacts:
model.save("/content/moodcam_best.keras")
import json; json.dump(train_ds.class_names, open("/content/labels.json","w"))
Download : 
from google.colab import files
files.download("/content/moodcam_best.keras")
files.download("/content/labels.json")

4) Run the webcam app 
# Go to the project
cd ~/Desktop/moodcam_app   # or the root of MoodCam_<YourName>

# Create and activate a Python 3.12 venv (if not already)
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -m venv .venv
source .venv/bin/activate

# Install deps
pip install --upgrade pip setuptools wheel
pip install "tensorflow==2.20.0" opencv-python numpy

# Place these files beside app.py:
#  - models/moodcam_best.keras (or move model file here and adjust MODEL_PATH)
#  - labels.json

# macOS Privacy → Camera: enable Terminal (or your IDE), then run
python app.py

Q or Esc ; quit 
B : toggle probability bars 

5) App Features 
Principal face selection (largest bounding box).
Emoji and color-coded frame per emotion (e.g., 🙂 happy, 😢 sad).
Probability bars (press b to toggle).
On-screen hint: q/ESC quit | b bars on/off.

6) Results & evaluation (what to show in the notebook)

- Overall **validation accuracy**.  
- **Per-class precision/recall/F1** (classification report).  
- **Confusion matrix** plot.  
- 2–3 **failure cases** with short notes (e.g., fear vs surprise).  
- Save plots to `report/` (optional).

---

## 7) Design choices (short rationale)

- **48×48 grayscale** keeps the model light while preserving facial cues.  
- **Normalization & light augmentation** (flip/rotation/zoom) improve generalization.  
- **Transfer learning** (MobileNetV2) typically boosts accuracy with limited data.  
- Identical **preprocessing** in training and inference ensures consistency.

---

## 8) Troubleshooting

- **Camera not opening / black screen**  
  - macOS → Settings → Privacy & Security → **Camera** → enable **Terminal/IDE**.  
  - Fully quit & reopen Terminal, re-activate venv, run again.  
  - Try AVFoundation and index 1 (the app already tries multiple backends).

- **Module not found (cv2/tensorflow)**  
  - `source .venv/bin/activate` then `pip install -r requirements.txt`  
  - Or: `pip install "tensorflow==2.20.0" opencv-python numpy`

- **OpenCV GUI issues on macOS**  
  - Use `pip install opencv-python-headless` (still works with `imshow` on most setups).

- **Wrong Python version**  
  - Use Python **3.12**. TensorFlow may not support 3.13+ yet on macOS at the time of submission.

---

## 9) Requirements

See `requirements.txt`:
```
tensorflow==2.20.0
opencv-python
numpy
```
(If needed, replace `opencv-python` with `opencv-python-headless`.)

---

## 10) Submission checklist

- [ ] `notebook/MoodCam.ipynb` with clear sections: EDA, preprocessing, training, evaluation, export  
- [ ] `models/moodcam_best.keras`  
- [ ] `labels.json`  
- [ ] `app.py` (emoji, colors, bars toggle)  
- [ ] `README.md` (this file)  
- [ ] `requirements.txt`  
- [ ] *(Optional)* `report/samples_grid.png`, `report/confusion_matrix.png`  
- [ ] **Zip** and upload:
  ```bash
  cd ..
  zip -r MoodCam_SumeetKaurBawa.zip MoodCam_SumeetKaurBawa




