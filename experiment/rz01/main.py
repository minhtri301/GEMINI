
import os
import gc
import argparse
import cv2
import joblib
import torch
import numpy as np
from collections import deque, defaultdict
from ultralytics import YOLO
from skimage.feature import hog
import sys
import time
ews_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ews_root)
from cloud_app.internal.controller.rz01.camera import Camera
from cloud_app.internal.controller.rz01.detection import Detection
from cloud_app.internal.controller.rz01.track import Track

BLUELIGHT_BOXES = [
    [536, 364, 551, 379],
    [690, 308, 705, 323],
    [686, 277, 701, 292],
    [714, 241, 729, 256],
    [792, 227, 807, 242],
    [783, 200, 798, 215],
]
HAT_REGION_RATIO   = 0.18
PIXEL_RATIO_THRESH = 0.15
AUTO_DETECT_NIGHT  = True
BRIGHTNESS_THRESH  = 60
BLUE_DAY   = ((98, 22, 55), (119, 209, 243))
BLUE_NIGHT = ((60, 10, 91), (114, 72, 183))
RESIZE = (16, 16)
HOG_CFG = dict(orientations=9, pixels_per_cell=(4,4),
               cells_per_block=(2,2), block_norm='L2-Hys',
               visualize=False, feature_vector=True)
V_BINS = 8

POLYGON = [
    (9, 72), (573, 88), (907, 139), (909, 173), (1020, 218),
    (775, 518), (1252, 541), (1373, 1049), (15, 1042), (10, 72)
]

def extract_feat(bgr: np.ndarray) -> np.ndarray:
    bgr = cv2.resize(bgr, RESIZE)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v   = hsv[:, :, 2]
    v_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4,4)).apply(v)
    hog_f = hog(v_eq, **HOG_CFG)
    hist, _ = np.histogram(v_eq, bins=V_BINS, range=(0,256))
    hist = hist.astype(np.float32)/(hist.sum() + 1e-6)
    return np.hstack([hog_f, hist])

def is_night(frame: np.ndarray) -> bool:
    v = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 2]
    return v.mean() < BRIGHTNESS_THRESH

def has_blue_helmet(frame: np.ndarray, bbox) -> bool:
    x1, y1, x2, y2 = bbox  # Format xyxy
    w, h = x2 - x1, y2 - y1
    hat_h = int(h * HAT_REGION_RATIO)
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

def point_inside_polygon(pt, polygon_np: np.ndarray) -> bool:
    return cv2.pointPolygonTest(np.array(polygon_np, dtype=np.float32), pt, False) >= 0

def main(video, output, yolo_path, svm_path, device="cuda"):
    if not os.path.isfile(yolo_path):
        raise FileNotFoundError(f"YOLO model not found: {yolo_path}")
    if not os.path.isfile(svm_path):
        raise FileNotFoundError(f"SVM model not found: {svm_path}")

    svm = joblib.load(svm_path)
    light_history = [deque(maxlen=5) for _ in BLUELIGHT_BOXES]

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps  = cap.get(cv2.CAP_PROP_FPS) or 25
    out  = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    model = YOLO(yolo_path).to(device)

    cam_config = {
        "polygon": [(9, 72), (573, 88), (907, 139), (909, 173), (1020, 218),
                    (775, 518), (1252, 541), (1373, 1049), (15, 1042), (10, 72)],
        "cam_resolution": [1920, 1080], 
        "confidence_threshold": 0.5,
        "target_class": ["person"],
        "helmet_persist_frames": 30,
    }
    camera = Camera(cam_id="rz01_cam", config=cam_config)

    frame_id = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_id += 1
        # --- 1. Inference: Bluelight status ---
        light_status = []
        for i, (x1,y1,x2,y2) in enumerate(BLUELIGHT_BOXES):
            roi = frame[y1:y2, x1:x2]
            pred = int(svm.predict([extract_feat(roi)])[0])
            light_history[i].append(pred)
            vote = sum(light_history[i]) >= (len(light_history[i])//2 + 1)
            light_status.append(vote)
            color = (0,255,0) if vote else (0,0,255)
            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 1)
            cv2.putText(frame, f"{i+1}:{'ON' if vote else 'OFF'}", (x1, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        # --- 2. Inference: Person detection & tracking ---
        result = model.track(frame, persist=True, device=device, verbose=False, classes=[1])[0]
        detections = []
        for track in result.boxes:
            cls_name = result.names[int(track.cls[0])]
            if cls_name.lower() != "person":
                continue
            tid = int(track.id[0]) if track.id is not None else -1
            x1, y1, x2, y2 = map(int, track.xyxy[0])
            bbox = (x1, y1, x2, y2)
            detection_msg = {
                "xyxy": bbox,
                "confidence": float(track.conf[0]),
                "class_id": int(track.cls[0]),
                "class_name": cls_name,
                "track_id": tid,
                "detect_time": int(time.time()),
            }
            det_obj = Detection(
                msg=detection_msg,
                frame_id=frame_id,
                cam_id="rz01_cam",
                video_url=video,
                extra_information={}
            )
            detections.append(det_obj)
        # --- 3. Update tracks ---
        camera.update_tracks(
            detections=detections,
            frame_id=frame_id,
            frame=frame,
            DetectionType=Detection,
            TrackType=Track
        )
        print(f"[DEBUG] After update_tracks: {len(camera.tracked_objects)} tracked_objects")
        # --- 4. Event logic ---
        camera.light_status = light_status
        camera.has_blue_helmet_func = has_blue_helmet
        event_detections, event_conf, _ = camera.event_checking(frame_id=frame_id, frame=frame)

        # Debug: In ra các event vi phạm trả về từ event_detections
        if len(event_detections) > 0:
            for det in event_detections:
                x1, y1, w, h = det.bbox
                tid = det.track_id
                wearing_blue = has_blue_helmet(frame, det.bbox)
                print(f"[VIOLATION] Frame {frame_id} | TrackID: {tid} | BBox: ({x1},{y1},{w},{h}) | Helmet: {'blue' if wearing_blue else 'not blue'} | Light: {'ON' if any(light_status) else 'OFF'}")
        # --- 5. Edient (draw) ---
        # Hiển thị trạng thái đèn
        any_light_on = any(light_status)
        light_label = "BLUELIGHT: ON" if any_light_on else "BLUELIGHT: OFF"
        light_color = (255, 0, 0) if any_light_on else (128, 128, 128)
        cv2.putText(frame, light_label, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, light_color, 2)

        # Vẽ bbox từ YOLO detection giống hm09, thêm label blue/not blue
        for det in detections:
            if det.class_name == "person" and det.confidence >= 0.5:
                x1, y1, x2, y2 = det.bbox
                # Kiểm tra mũ blue
                roi = frame[max(0, y1):min(y2, frame.shape[0]), max(0, x1):min(x2, frame.shape[1])]
                wearing_blue = has_blue_helmet(frame, det.bbox)
                label = f"ID{det.track_id} {'blue' if wearing_blue else 'not blue'}"
                color = (0, 255, 0) if wearing_blue else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Draw polygon
        cv2.polylines(frame, [np.array(POLYGON, dtype=np.int32)], isClosed=True, color=(0,255,255), thickness=2)
        # Draw violation event
        for det in event_detections:
            bbox = det.bbox
            x1, y1, w, h = bbox
            x2, y2 = x1 + w, y1 + h
            cv2.putText(frame, "VIOLATION", (x1, y2+15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
        out.write(frame)
        cv2.imshow("RedZone Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release(); out.release(); cv2.destroyAllWindows()
    torch.cuda.empty_cache(); gc.collect()
    print(f"✅ Saved result to → {output}")

    # --- 6. Lưu event vi phạm nếu có ---
    if len(event_detections) > 0:
        for det in event_detections:
            x1, y1, x2, y2 = det.bbox
            tid = det.track_id
            event_frame = frame.copy()
            cv2.rectangle(event_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            label = f"VIOLATION ID{tid}"
            cv2.putText(event_frame, label, (x1, y2+25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
            save_path = os.path.join(save_frame_dir, f"frame{frame_id}_track{tid}.jpg")
            cv2.imwrite(save_path, event_frame)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RedZone monitor with bluelight & helmet rules (refactored)")
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--save_video_dir",default="events/redzone", required=True, help="Directory to save output video")
    parser.add_argument("--yolo", required=True, help="YOLOv8 model path")
    parser.add_argument("--svm", required=True, help="SVM model path for bluelight")
    parser.add_argument("--device", default="cuda", help="Device for YOLO (cuda/cpu)")
    args = parser.parse_args()

    video_path = args.video
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    save_frame_dir = os.path.join(args.save_video_dir, "event_frames")
    save_video_dir = os.path.join(args.save_video_dir, "event_videos")
    os.makedirs(save_frame_dir, exist_ok=True)
    os.makedirs(save_video_dir, exist_ok=True)
    output_path = os.path.join(save_video_dir, f"{video_name}_redzone.mp4")

    print(f"Saving frames to {save_frame_dir}")
    print(f"Saving videos to {save_video_dir}")
    main(video_path, output_path, args.yolo, args.svm, device=args.device)


#!/usr/bin/env python3
# """
# RedZone Monitor – phiên bản đã sửa:

# • Phát hiện đèn xanh (SVM)   →   light_status
# • Phát hiện / track người    →   YOLOv8 track
# • Kiểm tra vi phạm (camera)  →   camera.event_checking
# • Ghi video kết quả

# Chạy:
# python main.py \
#     --video path/to/input.mp4 \
#     --yolo  path/to/person_model.pt \
#     --svm   path/to/svm_bluelight.joblib \
#     --out   path/to/output.mp4
# """

# import os
# import gc
# import cv2
# import time
# import joblib
# import torch
# import argparse
# import numpy as np
# from collections import deque
# from ultralytics import YOLO
# from skimage.feature import hog
# from pathlib import Path
# from cloud_app.internal.controller.rz01.camera import Camera
# from cloud_app.internal.controller.rz01.detection import Detection
# from cloud_app.internal.controller.rz01.track import Track

# # ------------------------ HẰNG & THAM SỐ ------------------------------------
# BLUELIGHT_BOXES = [
#     [536, 364, 551, 379],
#     [690, 308, 705, 323],
#     [686, 277, 701, 292],
#     [714, 241, 729, 256],
#     [792, 227, 807, 242],
#     [783, 200, 798, 215],
# ]

# HAT_REGION_RATIO = 0.18
# PIXEL_RATIO_THRESH = 0.15
# AUTO_DETECT_NIGHT = True
# BRIGHTNESS_THRESH = 60
# BLUE_DAY = ((98, 22, 55), (119, 209, 243))
# BLUE_NIGHT = ((60, 10, 91), (114, 72, 183))

# RESIZE = (16, 16)
# HOG_CFG = dict(
#     orientations=9,
#     pixels_per_cell=(4, 4),
#     cells_per_block=(2, 2),
#     block_norm="L2-Hys",
#     visualize=False,
#     feature_vector=True,
# )
# V_BINS = 8

# POLYGON = [
#     (9, 72),
#     (573, 88),
#     (907, 139),
#     (909, 173),
#     (1020, 218),
#     (775, 518),
#     (1252, 541),
#     (1373, 1049),
#     (15, 1042),
#     (10, 72),
# ]

# # -------------------- HÀM HỖ TRỢ --------------------------------------------


# def extract_feat(bgr: np.ndarray) -> np.ndarray:
#     """HOG + hist V (giống khi train SVM)."""
#     bgr = cv2.resize(bgr, RESIZE)
#     hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
#     v = hsv[:, :, 2]
#     v_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(v)
#     hog_f = hog(v_eq, **HOG_CFG)
#     hist, _ = np.histogram(v_eq, bins=V_BINS, range=(0, 256))
#     hist = hist.astype(np.float32) / (hist.sum() + 1e-6)
#     return np.hstack([hog_f, hist])


# def is_night(frame: np.ndarray) -> bool:
#     v = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 2]
#     return v.mean() < BRIGHTNESS_THRESH


# def has_blue_helmet(frame: np.ndarray, bbox_xyxy) -> bool:
#     """Bbox định dạng (x1, y1, x2, y2)."""
#     x1, y1, x2, y2 = bbox_xyxy
#     w, h = x2 - x1, y2 - y1
#     hat_h = int(h * HAT_REGION_RATIO)
#     if hat_h <= 0:
#         return False

#     roi = frame[max(0, y1) : y1 + hat_h, max(0, x1) : x2]
#     if roi.size == 0:
#         return False

#     hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
#     hsv_ranges = (
#         [BLUE_NIGHT] if (AUTO_DETECT_NIGHT and is_night(frame)) else [BLUE_DAY]
#     )
#     if not AUTO_DETECT_NIGHT:
#         hsv_ranges = [BLUE_DAY, BLUE_NIGHT]

#     mask = np.zeros(hsv.shape[:2], np.uint8)
#     for lower, upper in hsv_ranges:
#         mask |= cv2.inRange(hsv, lower, upper)

#     return (cv2.countNonZero(mask) / mask.size) >= PIXEL_RATIO_THRESH


# # -------------------- HÀM CHÍNH ---------------------------------------------


# def run(
#     video_path: str,
#     output_path: str,
#     yolo_path: str,
#     svm_path: str,
#     device: str = "cuda",
# ):
#     # ------ kiểm tra file -------
#     for p in [video_path, yolo_path, svm_path]:
#         if not Path(p).is_file():
#             raise FileNotFoundError(p)

#     # ------ load model ----------
#     svm = joblib.load(svm_path)
#     yolo = YOLO(yolo_path).to(device)

#     # ------ camera logic --------
#     cam_cfg = {
#         "polygon": POLYGON,
#         "cam_resolution": [1920, 1080],
#         "confidence_threshold": 0.5,
#         "target_class": ["person"],
#         "helmet_persist_frames": 30,
#     }
#     camera = Camera(cam_id="rz01_cam", config=cam_cfg)

#     # ------ mở video ------------
#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         raise RuntimeError(f"Cannot open: {video_path}")

#     W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(
#         cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
#     )
#     fps = cap.get(cv2.CAP_PROP_FPS) or 25
#     writer = cv2.VideoWriter(
#         output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)
#     )

#     light_hist = [deque(maxlen=5) for _ in BLUELIGHT_BOXES]
#     frame_id = 0

#     while True:
#         ok, frame = cap.read()
#         if not ok:
#             break
#         frame_id += 1

#         # ---------- 1. ĐÈN XANH -----------------------------------------
#         light_status = []
#         for i, (x1, y1, x2, y2) in enumerate(BLUELIGHT_BOXES):
#             roi = frame[y1:y2, x1:x2]
#             pred = int(svm.predict([extract_feat(roi)])[0])  # 1 = ON
#             light_hist[i].append(pred)
#             vote = sum(light_hist[i]) >= (len(light_hist[i]) // 2 + 1)
#             light_status.append(vote)

#             color = (0, 255, 0) if vote else (0, 0, 255)
#             cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
#             cv2.putText(
#                 frame,
#                 f"{i+1}:{'ON' if vote else 'OFF'}",
#                 (x1, y1 - 5),
#                 cv2.FONT_HERSHEY_SIMPLEX,
#                 0.45,
#                 color,
#                 1,
#             )

#         # ---------- 2. YOLO TRACK PERSON -------------------------------
#         result = yolo.track(
#             frame, persist=True, device=device, classes=[0], verbose=False
#         )[0]

#         detections = []
#         for box in result.boxes:
#             # chỉ còn class 0 (person) nên không cần check thêm
#             x1, y1, x2, y2 = map(int, box.xyxy[0])
#             bbox_xyxy = (x1, y1, x2, y2)
#             det_msg = {
#                 "xyxy": bbox_xyxy,
#                 "confidence": float(box.conf[0]),
#                 "class_id": int(box.cls[0]),
#                 "class_name": "person",
#                 "track_id": int(box.id[0]) if box.id is not None else -1,
#                 "detect_time": int(time.time()),
#             }
#             detections.append(
#                 Detection(
#                     msg=det_msg,
#                     frame_id=frame_id,
#                     cam_id="rz01_cam",
#                     video_url=video_path,
#                 )
#             )

#         # ---------- 3. UPDATE TRACKS + EVENT CHECK ---------------------
#         camera.light_status = light_status
#         camera.has_blue_helmet_func = has_blue_helmet

#         camera.update_tracks(
#             detections=detections,
#             frame_id=frame_id,
#             frame=frame,
#             DetectionType=Detection,
#             TrackType=Track,
#         )

#         event_dets, _, _ = camera.event_checking(frame_id=frame_id, frame=frame)

#         # ---------- 4. VẼ & LOG ---------------------------------------
#         any_light_on = any(light_status)
#         cv2.putText(
#             frame,
#             f"BLUELIGHT: {'ON' if any_light_on else 'OFF'}",
#             (30, 40),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             1.0,
#             (255, 0, 0) if any_light_on else (128, 128, 128),
#             2,
#         )

#         # Vẽ bbox người
#         for det in detections:
#             x1, y1, x2, y2 = det.bbox
#             blue = has_blue_helmet(frame, det.bbox)
#             label = f"ID{det.track_id} {'blue' if blue else 'no-blue'}"
#             color = (0, 255, 0) if blue else (0, 0, 255)
#             cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
#             cv2.putText(
#                 frame, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
#             )

#         # Polygon
#         cv2.polylines(
#             frame,
#             [np.array(POLYGON, dtype=np.int32)],
#             isClosed=True,
#             color=(0, 255, 255),
#             thickness=2,
#         )

#         # Violation highlight
#         for det in event_dets:
#             x1, y1, x2, y2 = det.bbox
#             cv2.putText(
#                 frame,
#                 "VIOLATION",
#                 (x1, y2 + 15),
#                 cv2.FONT_HERSHEY_SIMPLEX,
#                 0.6,
#                 (0, 0, 255),
#                 2,
#             )

#         # ---------- 5. GHI & HIỂN THỊ ---------------------------------
#         writer.write(frame)
#         cv2.imshow("RedZone Monitor", frame)
#         if cv2.waitKey(1) & 0xFF == ord("q"):
#             break

#     # ------------------ CLEANUP --------------------------------------
#     cap.release()
#     writer.release()
#     cv2.destroyAllWindows()
#     torch.cuda.empty_cache()
#     gc.collect()
#     print(f"✅  Saved to {output_path}")


# # -------------------- ENTRYPOINT -------------------------------------------

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(
#         description="RedZone monitor with bluelight & helmet checking"
#     )
#     parser.add_argument("--video", required=True, help="Input video path")
#     parser.add_argument("--yolo", required=True, help="YOLOv8 model (.pt/.engine)")
#     parser.add_argument("--svm", required=True, help="SVM model for bluelight")
#     parser.add_argument(
#         "--out",
#         default="redzone_output.mp4",
#         help="Output annotated video (mp4)",
#     )
#     parser.add_argument(
#         "--device",
#         default="cuda" if torch.cuda.is_available() else "cpu",
#         help="cuda / cpu",
#     )
#     args = parser.parse_args()

#     run(
#         video_path=args.video,
#         output_path=args.out,
#         yolo_path=args.yolo,
#         svm_path=args.svm,
#         device=args.device,
#     )
