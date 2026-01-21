import os
import joblib
from preprocess import clean_text
import subprocess

MODEL_PATH = "sentiment_model.pkl"

# Auto-train if model not found
if not os.path.exists(MODEL_PATH):
    print("Model not found. Training model...")
    subprocess.run(["python", "src/train.py"], check=True)

model = joblib.load(MODEL_PATH)

print("Type 'exit' to quit")

while True:
    text = input("Enter text: ")
    if text.lower() == "exit":
        break
    prediction = model.predict([clean_text(text)])
    print("Sentiment:", prediction[0])
