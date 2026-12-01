DEEPFAKE FACE DETECTOR — QUICK START

1) Install Python 3.10 or 3.11 (recommended).
2) Open this folder in VS Code.
3) Open Terminal in this folder and run:

   py -m venv .venv
   .venv\Scripts\activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt

4) Put your labelled dataset images into these folders:
   dataset/train/fake
   dataset/train/real
   dataset/valid/fake
   dataset/valid/real
   dataset/test/fake
   dataset/test/real

   Each folder must contain actual JPG/PNG images. Use a permitted real/fake face dataset.
   Keep separate images in train, valid and test.

5) Train the model ONCE:
   python train.py

   Wait until it prints Test accuracy and "Saved model: deepfake_model.keras".
   Training can take time and requires internet the first time to download MobileNetV2 weights.

6) Start the demo:
   streamlit run app.py

7) Browser opens. Upload a JPG/PNG face image and click "Detect Deepfake".

IMPORTANT:
- The app needs the trained model file deepfake_model.keras, created by train.py.
- No honest accuracy or prediction can be shown until you train it with a real labelled dataset.
- This is a single-image detector, not live video/audio detection.
- A prediction is only a warning for human review, not proof.
