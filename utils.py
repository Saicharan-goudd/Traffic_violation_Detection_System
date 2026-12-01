# utils.py - Drawing helpers and misc utilities

import cv2
import numpy as np
import config


def draw_stop_line(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    cv2.line(frame, (0, config.STOP_LINE_Y), (w, config.STOP_LINE_Y),
             config.COLOR_STOP_LINE, 2)
    cv2.putText(frame, "STOP LINE", (10, config.STOP_LINE_Y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, config.COLOR_STOP_LINE, 2)
    return frame


def draw_traffic_light_state(frame: np.ndarray, state: str) -> np.ndarray:
    color = (0, 0, 255) if state == "RED" else (0, 200, 0)
    text  = f"TRAFFIC LIGHT: {state}"
    cv2.rectangle(frame, (10, 10), (280, 42), (30, 30, 30), -1)
    cv2.putText(frame, text, (14, 33),
                cv2.FONT_HERSHEY_SIMPLEX, 0.70, color, 2)
    return frame


def draw_track(frame: np.ndarray, track: dict, color=None) -> np.ndarray:
    x1, y1, x2, y2 = track["bbox"]
    col = color or (
        config.COLOR_VEHICLE
        if track["class_id"] in config.VEHICLE_CLASS_IDS
        else config.COLOR_PERSON
    )
    cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
    label = f"{track['class_name']} #{track['track_id']}"
    cv2.putText(frame, label, (x1, max(y1 - 6, 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, config.COLOR_TRACK_ID, 2)
    return frame


def draw_violation_banner(
    frame: np.ndarray,
    track: dict,
    violation_type: str,
) -> np.ndarray:
    x1, y1, x2, y2 = track["bbox"]
    cv2.rectangle(frame, (x1, y1), (x2, y2), config.COLOR_VIOLATION, 3)
    banner = f"!! {violation_type.replace('_', ' ')} !!"
    cv2.putText(frame, banner, (x1, y2 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, config.COLOR_VIOLATION, 2)
    return frame


def resize_frame(frame: np.ndarray, scale: float = 1.0) -> np.ndarray:
    if scale == 1.0:
        return frame
    h, w = frame.shape[:2]
    return cv2.resize(frame, (int(w * scale), int(h * scale)))


def overlay_frame_info(frame: np.ndarray, frame_no: int, fps: float) -> np.ndarray:
    info = f"Frame: {frame_no}  |  FPS: {fps:.1f}"
    cv2.putText(frame, info, (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)
    return frame