# get_helmet_model.py
# Run this ONCE to get helmet_best.pt
# Requires: pip install roboflow ultralytics

from roboflow import Roboflow
from ultralytics import YOLO
import os, shutil

print("Step 1: Downloading helmet dataset...")
rf = Roboflow(api_key="YOUR_FREE_API_KEY_FROM_ROBOFLOW")
project = rf.workspace("learning-evidence").project("helmet-detection_yolov8")
version = project.version(3)
dataset = version.download("yolov8")

print("Step 2: Training YOLOv8 (takes 5-10 mins)...")
model = YOLO("yolov8n.pt")
model.train(
    data=f"{dataset.location}/data.yaml",
    epochs=20,
    imgsz=416,
    batch=8,
)

print("Step 3: Copying model to models/ folder...")
os.makedirs("models", exist_ok=True)
shutil.copy("runs/detect/train/weights/best.pt", "models/helmet_best.pt")
print("✅ Done! helmet_best.pt is ready in models/ folder")
print("Now run: python main.py")