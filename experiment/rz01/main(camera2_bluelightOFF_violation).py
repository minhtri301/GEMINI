# main.py – RedZone RZ‑01 (refactored to “rule” format)
import os
import sys
import cv2
import gc
import time
import argparse
import numpy as np
import joblib
import torch
from collections import deque
from ultralytics import YOLO
from skimage.feature import hog
from pathlib import Path
import supervision as sv

# ────────── Thêm EWS root vào PYTHONPATH ──────────────────────────────────────
ews_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print(f"EWS root dir: {ews_root}")
sys.path.insert(0, ews_root)

# ────────── Internal imports (RZ‑01) ──────────────────────────────────────────
from cloud_app.internal.controller.rz01 import Camera                     # type: ignore
from cloud_app.internal.controller.rz01.detection import Detection        # type: ignore
from cloud_app.internal.controller.rz01.track     import Track            # type: ignore

# ────────── HẰNG & THAM SỐ cho RZ‑01 ─────────────────────────────────────────
BLUELIGHT_BOXES = [
    [536, 364, 551, 379], [690, 308, 705, 323], [686, 277, 701, 292],
    [714, 241, 729, 256], [792, 227, 807, 242], [783, 200, 798, 215],
]
HAT_REGION_RATIO   = 0.18
PIXEL_RATIO_THRESH = 0.15
AUTO_DETECT_NIGHT  = True
BRIGHTNESS_THRESH  = 60
BLUE_DAY   = ((98, 22, 55), (119, 209, 243))
BLUE_NIGHT = ((60, 10, 91), (114, 72, 183))

RESIZE  = (16, 16)
HOG_CFG = dict(orientations=9, pixels_per_cell=(4, 4),
               cells_per_block=(2, 2), block_norm='L2-Hys',
               visualize=False, feature_vector=True)
V_BINS  = 8
POLYGON = [
    (9, 72), (573, 88), (907, 139), (909, 173), (1020, 218),
    (775, 518), (1252, 541), (1373, 1049), (15, 1042), (10, 72)
]

# ────────── Hàm tiện ích ─────────────────────────────────────────────────────
def extract_feat(bgr: np.ndarray) -> np.ndarray:
    """Trích HOG + histogram kênh V (giống khi train SVM)."""
    bgr = cv2.resize(bgr, RESIZE)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v   = hsv[:, :, 2]
    v_eq = cv2.createCLAHE(2.0, (4,4)).apply(v)
    hog_f = hog(v_eq, **HOG_CFG)
    hist, _ = np.histogram(v_eq, bins=V_BINS, range=(0,256))
    hist = hist.astype(np.float32) / (hist.sum() + 1e-6)
    return np.hstack([hog_f, hist])

def is_night(frame: np.ndarray) -> bool:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 2].mean() < BRIGHTNESS_THRESH

def has_blue_helmet(frame: np.ndarray, bbox_xyxy) -> bool:
    x1, y1, x2, y2 = bbox_xyxy
    hat_h = int((y2 - y1) * HAT_REGION_RATIO)
    if hat_h <= 0: return False
    roi = frame[max(0, y1): y1 + hat_h, max(0, x1): x2]
    if roi.size == 0: return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    ranges = [BLUE_NIGHT] if (AUTO_DETECT_NIGHT and is_night(frame)) else [BLUE_DAY]
    if not AUTO_DETECT_NIGHT:
        ranges = [BLUE_DAY, BLUE_NIGHT]
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lower, upper in ranges:
        mask |= cv2.inRange(hsv, lower, upper)
    return (cv2.countNonZero(mask) / mask.size) >= PIXEL_RATIO_THRESH

# ────────── SECTION 1 – Load CL args & model paths ───────────────────────────
def parse_args():
    ap = argparse.ArgumentParser(description="RZ‑01 Monitor (bluelight + blue‑helmet)")
    ap.add_argument("--video", required=True, help="Input video path")
    ap.add_argument("--yolo",  required=True, help="YOLOv8 model (.pt/.engine)")
    ap.add_argument("--svm",   required=True, help="Joblib SVM bluelight model")
    ap.add_argument("--save_video_dir", default="events/redzone",
                    help="Parent dir to store results")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="Runtime device cuda/cpu")
    return ap.parse_args()

# ────────── SECTION 2 – Video & Camera setup ────────────────────────────────
def init_io(video_path: str, save_dir_parent: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps  = cap.get(cv2.CAP_PROP_FPS) or 25
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    # out dirs / filenames
    video_name = Path(video_path).stem
    save_frames_dir = os.path.join(save_dir_parent, "event_frames")
    save_video_dir  = os.path.join(save_dir_parent, "event_videos")
    os.makedirs(save_frames_dir, exist_ok=True)
    os.makedirs(save_video_dir,  exist_ok=True)
    out_path = os.path.join(save_video_dir, f"{video_name}_rz01.mp4")
    writer   = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    return cap, writer, fps, size, out_path, save_frames_dir

# ────────── SECTION 3 – Main loop ────────────────────────────────────────────
def main():
    args = parse_args()

    # 1. Kiểm tra & load model
    for p in [args.video, args.yolo, args.svm]:
        if not Path(p).is_file():
            raise FileNotFoundError(p)
    print("[LOAD] YOLO :", args.yolo)
    print("[LOAD] SVM  :", args.svm)
    yolo = YOLO(args.yolo).to(args.device)
    svm  = joblib.load(args.svm)

    # 2. Video I/O & Camera
    cap, writer, fps, size, out_path, save_frame_dir = init_io(args.video, args.save_video_dir)
    light_hist = [deque(maxlen=5) for _ in BLUELIGHT_BOXES]

    cam_cfg = {
        "polygon": POLYGON,
        "cam_resolution": [1920, 1080], 
        "confidence_threshold": 0.7,
        "target_class": ["person"],
        "helmet_persist_frames": 80,
        "max_miss": 60,
        "min_track_length": 30, 
        "light_off_confirm_frames": 60
    }
    camera = Camera(cam_id="rz01_cam", config=cam_cfg)

    # Frame buffer và video management
    frame_id = 0
    buffer_limit = int(fps * 10)  # 10 giây buffer
    frame_buffer = deque(maxlen=buffer_limit)
    saving_after_event = {}  # track_id -> (writer, remaining_frames)
    violations = {}  # Dictionary lưu track_id đã vi phạm
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_id += 1
        
        # Lưu frame vào buffer
        frame_buffer.append(frame.copy())

        # 3‑A. Bluelight inference
        light_status = []
        for idx, (x1,y1,x2,y2) in enumerate(BLUELIGHT_BOXES):
            roi  = frame[y1:y2, x1:x2]
            pred = int(svm.predict([extract_feat(roi)])[0])
            light_hist[idx].append(pred)
            vote = sum(light_hist[idx]) >= (len(light_hist[idx])//2 + 1)
            light_status.append(vote)
            clr = (0,255,0) if vote else (0,0,255)
            cv2.rectangle(frame, (x1,y1), (x2,y2), clr, 1)
            cv2.putText(frame, f"{idx+1}:{'ON' if vote else 'OFF'}",
                        (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, clr, 1)

        # 3‑B. YOLOv8 person detection
        results = yolo(frame, verbose=False)[0]
        detections_sv = sv.Detections.from_ultralytics(results)
        
        # Lọc chỉ lấy person
        person_mask = []
        for class_id in detections_sv.class_id:
            class_name = results.names[int(class_id)].lower()
            is_person = class_name == "person"
            person_mask.append(is_person)
        
        person_mask = np.array(person_mask)
        if len(person_mask) > 0:
            person_detections = detections_sv[person_mask]
        else:
            person_detections = sv.Detections.empty()
        
        # Chuyển đổi sang định dạng Detection của hệ thống
        detections = []
        if len(person_detections) > 0:
            xyxy_list = person_detections.xyxy.tolist()
            confidence_scores = person_detections.confidence.tolist()
            class_ids = person_detections.class_id.tolist()
            class_names = [results.names[int(i)].lower() for i in class_ids]
            
            for i in range(len(xyxy_list)):
                det_msg = {
                    "xyxy": xyxy_list[i],
                    "confidence": confidence_scores[i],
                    "class_id": class_ids[i],
                    "class_name": class_names[i],
                    "frame_id": frame_id,
                    "cam_id": "rz01_cam",
                    "detect_time": int(time.time()),
                    "video_url": args.video,
                }
                detections.append(
                    Detection(msg=det_msg, frame_id=frame_id,
                              cam_id="rz01_cam", video_url=args.video)
                )

        # 3‑C. Camera update & event
        camera.light_status         = light_status
        camera.has_blue_helmet_func = has_blue_helmet
        camera.update_tracks(detections=detections,
                             frame_id=frame_id, frame=frame,
                             DetectionType=Detection, TrackType=Track)
        event_dets, _, _ = camera.event_checking(frame_id=frame_id, frame=frame)

        # 3‑D. Annotation
        any_on = any(light_status)
        cv2.putText(frame, f"BLUELIGHT: {'ON' if any_on else 'OFF'}",
                    (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255,0,0) if any_on else (128,128,128), 2)

        # Vẽ bbox từ tracked_objects (đã có track_id)
        for track in camera.tracked_objects:
            if track.class_name.lower() == "person":
                det = track.detections[-1]  # Lấy detection mới nhất
                x1, y1, x2, y2 = det.bbox
                blue = has_blue_helmet(frame, det.bbox)
                color = (0,255,0) if blue else (0,0,255)
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                cv2.putText(frame, f"ID{track.track_id} {'blue' if blue else 'no‑blue'}",
                            (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.polylines(frame, [np.array(POLYGON, np.int32)], True, (0,255,255), 2)
        
        # 3‑E. Xử lý vi phạm và lưu video
        if len(event_dets) > 0:
            print(f"[VIOLATION] Frame {frame_id} - {len(event_dets)} violations detected")
            
            for det in event_dets:
                tid = det.track_id
                if tid not in violations:
                    violations[tid] = True
                    
                    # Tạo video writer cho track vi phạm
                    video_name = os.path.basename(args.video).split('.')[0]
                    out_path = os.path.join(save_frame_dir, f"redzone_violation_{tid}.mp4")
                    writer_violation = cv2.VideoWriter(
                        out_path, 
                        cv2.VideoWriter_fourcc(*'mp4v'), 
                        fps, 
                        size
                    )
                    
                    if writer_violation.isOpened():
                        # Ghi lại 5 giây trước vi phạm
                        for f in list(frame_buffer)[-int(fps * 5):]:
                            writer_violation.write(f)
                        
                        # Bắt đầu ghi thêm 5 giây sau vi phạm
                        saving_after_event[tid] = (writer_violation, int(fps * 5))
                        print(f"Created violation video for track {tid}: {out_path}")
                    else:
                        print(f"[ERROR] Cannot open writer for {out_path}")
                
                # Vẽ VIOLATION label
                x1, y1, x2, y2 = det.bbox
                cv2.putText(frame, "VIOLATION", (x1, y2+15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

        # 3‑F. Ghi tiếp 5s sau vi phạm
        for tid in list(saving_after_event.keys()):
            writer_violation, remaining = saving_after_event[tid]
            
            # Tìm bbox của track vi phạm
            bbox = None
            for track in camera.tracked_objects:
                if track.track_id == tid:
                    bbox = track.detections[-1].bbox
                    break
            
            # Vẽ bbox vi phạm nếu còn trong frame
            if bbox:
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(frame, f"VIOLATION ID{tid}", (x1, y2+25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
            
            writer_violation.write(frame)
            saving_after_event[tid] = (writer_violation, remaining - 1)
            
            if remaining - 1 <= 0:
                writer_violation.release()
                del saving_after_event[tid]
                print(f"Closed violation video for track {tid}")

        # 3‑G. Write / Show
        writer.write(frame)
        cv2.imshow("RZ‑01 Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # ─── SECTION 8 – Cleanup ───────────────────────────────────────────
    cap.release(); writer.release()
    
    # Đóng tất cả video writers còn mở
    for tid, (writer_violation, remaining) in saving_after_event.items():
        if writer_violation.isOpened():
            writer_violation.release()
            print(f"Closed unfinished violation video for track {tid}")
    
    cv2.destroyAllWindows()
    torch.cuda.empty_cache(); gc.collect()
    print(f"✅  Saved annotated video → {out_path}")
    print(f"📦 Total violations detected: {len(violations)}")

if __name__ == "__main__":
    main()
