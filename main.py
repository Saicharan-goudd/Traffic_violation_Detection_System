# main.py - Entry point for TrafficViolationDetectionSystem

import os
import time
import cv2

import config
from detector          import VehiclePersonDetector, HelmetDetector
from tracker           import ObjectTracker
from violation_checker import ViolationChecker
from report_generator  import ReportGenerator
import utils


def main():
    # ── Validate input ────────────────────────────────────────────────────────
    if not os.path.exists(config.VIDEO_PATH):
        raise FileNotFoundError(
            f"Input video not found: {config.VIDEO_PATH}\n"
            "Place your video at videos/traffic.mp4"
        )

    os.makedirs(config.VIOLATIONS_DIR, exist_ok=True)

    # ── Initialise components ─────────────────────────────────────────────────
    print("[INFO] Loading models …")
    vehicle_detector = VehiclePersonDetector()
    helmet_detector  = HelmetDetector()
    tracker          = ObjectTracker()
    checker          = ViolationChecker()
    reporter         = ReportGenerator()
    print("[INFO] All components ready.")

    # ── Open video ────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(config.VIDEO_PATH)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {config.VIDEO_PATH}")

    src_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out_w   = int(src_w * config.FRAME_SCALE)
    out_h   = int(src_h * config.FRAME_SCALE)
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[INFO] Video: {src_w}x{src_h} @ {src_fps:.1f} fps  |  {total} frames")

    # ── Video writer ──────────────────────────────────────────────────────────
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(
        config.OUTPUT_VIDEO_PATH, fourcc, src_fps, (out_w, out_h)
    )

    # ── Processing loop ───────────────────────────────────────────────────────
    frame_no      = 0
    t_start       = time.time()
    violation_count = 0

    print(f"[INFO] Traffic light is: {config.TRAFFIC_LIGHT_STATE}")
    print("[INFO] Processing frames … (press Q in the preview window to quit)\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_no += 1
        frame = utils.resize_frame(frame, config.FRAME_SCALE)

        # ── 1. Detect vehicles & persons ─────────────────────────────────────
        detections = vehicle_detector.detect(frame)

        # ── 2. Track ─────────────────────────────────────────────────────────
        tracks = tracker.update(detections, frame)

        # Partition tracks
        vehicle_tracks  = [t for t in tracks if t["class_id"] in config.VEHICLE_CLASS_IDS]
        moto_tracks     = [t for t in tracks if t["class_id"] == config.MOTORCYCLE_CLASS_ID]
        person_tracks   = [t for t in tracks if t["class_id"] == config.PERSON_CLASS_ID]

        # ── 3. Draw all tracked objects ───────────────────────────────────────
        for t in tracks:
            utils.draw_track(frame, t)

        # ── 4. Violation detection ────────────────────────────────────────────
        new_violations: list[tuple[dict, dict]] = []   # (violation, track)

        # 4a. Red Light Jump – all vehicles
        for vt in vehicle_tracks:
            v = checker.check_red_light_jump(vt, config.TRAFFIC_LIGHT_STATE)
            if v:
                new_violations.append((v, vt))

        # 4b. Helmet Violation – motorcycles only
        for mt in moto_tracks:
            if helmet_detector.available:
                h_dets = helmet_detector.detect(frame, mt["bbox"])
                v = checker.check_helmet_violation(mt, h_dets)
                if v:
                    new_violations.append((v, mt))

        # 4c. Triple Riding – motorcycles + surrounding persons
        for mt in moto_tracks:
            v = checker.check_triple_riding(mt, person_tracks)
            if v:
                new_violations.append((v, mt))

        # ── 5. Annotate & save evidence ───────────────────────────────────────
        for violation, vtrack in new_violations:
            utils.draw_violation_banner(frame, vtrack, violation["violation_type"])
            img_path = reporter.save_evidence(frame, violation, frame_no)
            violation_count += 1
            print(
                f"  [VIOLATION] Frame {frame_no:5d} | "
                f"ID={int(violation['track_id']):4d} | "
                f"{violation['violation_type']:<20s} | "
                f"Saved → {img_path}"
            )

        # ── 6. HUD overlays ───────────────────────────────────────────────────
        utils.draw_stop_line(frame)
        utils.draw_traffic_light_state(frame, config.TRAFFIC_LIGHT_STATE)

        elapsed = time.time() - t_start
        fps_live = frame_no / elapsed if elapsed > 0 else 0
        utils.overlay_frame_info(frame, frame_no, fps_live)

        # ── 7. Write & preview ────────────────────────────────────────────────
        writer.write(frame)
        cv2.imshow("TrafficViolationDetectionSystem", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("\n[INFO] User requested quit.")
            break

        # Progress every 100 frames
        if frame_no % 100 == 0:
            pct = (frame_no / total * 100) if total else 0
            print(f"  [Progress] {frame_no}/{total} frames ({pct:.1f}%)  "
                  f"Violations so far: {violation_count}")

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    elapsed_total = time.time() - t_start
    print(f"\n{'─'*60}")
    print(f"  Processing complete in {elapsed_total:.1f}s")
    print(f"  Total frames processed : {frame_no}")
    print(f"  Total violations found : {violation_count}")
    print(f"  Output video saved     : {config.OUTPUT_VIDEO_PATH}")
    print(f"  Violation report saved : {config.REPORT_CSV_PATH}")
    print(f"  Evidence images in     : {config.VIOLATIONS_DIR}/")
    print(f"{'─'*60}\n")


if __name__ == "__main__":
    main()