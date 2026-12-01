# config.py - Central configuration for TrafficViolationDetectionSystem

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR            = os.path.dirname(os.path.abspath(__file__))
VIDEO_PATH          = os.path.join(BASE_DIR, "videos", "traffic.mp4")
OUTPUT_VIDEO_PATH   = os.path.join(BASE_DIR, "output_annotated.avi")
VIOLATIONS_DIR      = os.path.join(BASE_DIR, "violations")
REPORT_CSV_PATH     = os.path.join(BASE_DIR, "violation_report.csv")

# ─── Model Paths ──────────────────────────────────────────────────────────────
HELMET_MODEL_PATH   = os.path.join(BASE_DIR, "models", "helmet_best.pt")
COCO_MODEL_NAME     = "yolov8n.pt"   # Downloaded automatically by ultralytics

# ─── Detection Thresholds ─────────────────────────────────────────────────────
COCO_CONF_THRESHOLD    = 0.40
HELMET_CONF_THRESHOLD  = 0.35   # Slightly lower for better helmet violation recall

# ─── COCO Class IDs (YOLOv8 COCO) ────────────────────────────────────────────
# 0=person, 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck
PERSON_CLASS_ID      = 0
MOTORCYCLE_CLASS_ID  = 3
VEHICLE_CLASS_IDS    = {2, 3, 5, 7}   # car, motorcycle, bus, truck

# ─── Helmet Model Class IDs ───────────────────────────────────────────────────
# YOUR MODEL (helmet_best.pt) has these classes confirmed from model file:
#   Class 0 = "With Helmet"    → rider IS wearing helmet (SAFE)
#   Class 1 = "Without Helmet" → rider NOT wearing helmet (VIOLATION)
HELMET_CLASS_ID      = 0   # "With Helmet"    - safe, no action needed
NO_HELMET_CLASS_ID   = 1   # "Without Helmet" - triggers violation

# ─── Stop Line ────────────────────────────────────────────────────────────────
STOP_LINE_Y          = 420    # pixel Y-coordinate of the stop line
                              # Adjust this to match your video's stop line position

# ─── Traffic Light State ──────────────────────────────────────────────────────
# Manually set: "RED" or "GREEN"
TRAFFIC_LIGHT_STATE  = "RED"

# ─── Triple Riding ────────────────────────────────────────────────────────────
TRIPLE_RIDING_THRESHOLD = 3   # persons on one motorcycle = violation

# ─── DeepSORT Config ──────────────────────────────────────────────────────────
MAX_COSINE_DISTANCE  = 0.4
NN_BUDGET            = None
MAX_IOU_DISTANCE     = 0.7
MAX_AGE              = 30
N_INIT               = 3

# ─── Video Output ─────────────────────────────────────────────────────────────
FRAME_SCALE          = 1.0    # resize factor (1.0 = original, 0.5 = half size)

# ─── Colours (BGR) ────────────────────────────────────────────────────────────
COLOR_PERSON         = (0,   255,   0)
COLOR_VEHICLE        = (255, 165,   0)
COLOR_VIOLATION      = (0,     0, 255)
COLOR_STOP_LINE      = (0,     0, 255)
COLOR_TRACK_ID       = (255, 255,   0)
