# Facial Emotion Detector (Your Own Trained CNN)

Detects 7 emotions — Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral —
from a webcam feed, using a CNN you train yourself.

## 1. Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Get the dataset (FER2013)

1. Go to Kaggle and search **"FER2013"** (e.g. the dataset
   `msambare/fer2013`). You'll need a free Kaggle account.
2. Download it — it comes already split into `train/` and `test/`
   folders, each containing one subfolder per emotion
   (`angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`).
3. Place them so your project looks like this:

```
emotion_detector/
├── data/
│   ├── train/
│   │   ├── angry/
│   │   ├── disgust/
│   │   ├── fear/
│   │   ├── happy/
│   │   ├── sad/
│   │   ├── surprise/
│   │   └── neutral/
│   └── test/
│       └── (same subfolders)
├── model.py
├── train.py
├── webcam_detect.py
└── requirements.txt
```

## 3. Train your model

```bash
python train.py
```

This will:
- Build the CNN defined in `model.py`
- Train it on FER2013 with data augmentation
- Save the **best** version to `saved_model/emotion_model.h5`
- Save an accuracy/loss plot to `training_history.png`

**Time estimate:** ~5-15 min/epoch on CPU, much faster on GPU or in
Google Colab (free GPU). 50 epochs total, but early stopping will
usually stop it sooner. Expect somewhere around 60-68% test accuracy
— that's normal and roughly matches published results for a
from-scratch CNN on FER2013 (it's a genuinely hard, noisy dataset).

> 💡 If training on your laptop is too slow: upload this folder to
> Google Colab, switch runtime to GPU (Runtime → Change runtime type),
> upload the dataset to Colab or mount Google Drive, and run
> `!python train.py` there. Then download `emotion_model.h5` back.

## 4. Run real-time detection

```bash
python webcam_detect.py
```

This opens your webcam, detects faces (OpenCV Haar Cascade — a
built-in classical detector, not something you train), and labels
each face with the emotion your model predicts. Press `q` to quit.

## How it fits together

```
Webcam frame → Haar Cascade finds face box → crop & resize to 48x48
   grayscale → YOUR trained CNN → predicted emotion + confidence
```

## Ideas to extend it

- Try a deeper architecture or transfer learning (e.g. MobileNetV2)
  to push accuracy higher.
- Log emotion over time and plot a "mood timeline."
- Merge "Disgust" into another class — it's the rarest/noisiest class
  in FER2013 and often hurts accuracy.
- Deploy with a simple Flask/Streamlit app instead of a raw OpenCV window.
