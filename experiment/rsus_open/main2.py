# main.py
import os
import cv2
import sys
import argparse
import numpy as np
import supervision as sv
from ultralytics import YOLO
from datetime import datetime
from collections import deque
from PIL import Image
import onnxruntime as ort

ews_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print(f"EWS root dir: {ews_root}")
sys.path.insert(0, ews_root)

from cloud_app.internal.controller.rsus_open.detection import Detection
from cloud_app.internal.controller.rsus_open.track import Track
from cloud_app.internal.controller.rsus_open.camera import Camera


# ================= Tailgate classifier (ONNX) =================
class ONNXClassifier:
    """Dùng ONNX để phân loại OPEN/CLOSE: trả về (class_id, confidence)"""
    def __init__(self, onnx_path):
        self.sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        self.input_name = self.sess.get_inputs()[0].name
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def _preprocess(self, pil_rgb: Image.Image):
        rgb = pil_rgb.convert("RGB").resize((224, 224))
        x = (np.asarray(rgb, np.float32) / 255.0 - self.mean) / self.std
        return x.transpose(2, 0, 1)[np.newaxis, ...]

    def predict(self, pil_rgb: Image.Image):
        x = self._preprocess(pil_rgb)
        logits = self.sess.run(None, {self.input_name: x})[0]
        m = logits.max(axis=1, keepdims=True)
        e = np.exp(logits - m)
        prob = e / e.sum(axis=1, keepdims=True)
        cid = int(prob.argmax(axis=1)[0]); conf = float(prob[0, cid])
        return cid, conf, prob[0]


def crop_tail_rgb(frame_bgr, full_xyxy,
                  tail_width_ratio=0.35, tail_height_ratio=1.0, tail_y_offset_ratio=0.0):
    """
    Cắt vùng đuôi xe (tailgate) từ bbox xe (xyxy), trả về PIL.Image RGB
    """
    x1, y1, x2, y2 = map(int, full_xyxy)
    H, W = frame_bgr.shape[:2]
    fw, fh = max(0, x2 - x1), max(0, y2 - y1)
    if fw <= 0 or fh <= 0:
        return Image.fromarray(np.zeros((224, 224, 3), np.uint8))

    tw = int(fw * tail_width_ratio)
    th = int(fh * tail_height_ratio)
    ty1_off = int(fh * (1 - tail_height_ratio) / 2 + fh * tail_y_offset_ratio)
    ty1 = max(0, min(H - 1, y1 + ty1_off))
    ty2 = max(0, min(H, ty1 + th))
    tx1 = max(0, min(W - 1, x2 - tw))
    tx2 = max(0, min(W, x2))
    if tx2 <= tx1 or ty2 <= ty1:
        return Image.fromarray(np.zeros((224, 224, 3), np.uint8))

    crop = cv2.resize(frame_bgr[ty1:ty2, tx1:tx2], (224, 224), cv2.INTER_AREA)
    img_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img_rgb)


def process_video(video_path, yolo, cam_id, save_frame_dir, save_video_dir, camera, classifier):
    frame_id = 0
    event_count = 0

    track_videos = {}     # track_id -> cv2.VideoWriter
    context_frames = deque(maxlen=30)  # ~1s pre-context nếu 30FPS

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Không thể mở video: {video_path}")
        return

    size = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    original_fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    video_name = os.path.basename(video_path).split(".")[0]

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print(f"Hết video sau {frame_id} frames")
            break
        frame_id += 1

        context_frames.append(frame.copy())
        (x1, y1), (x2, y2) = camera.config["rule_line_points"]
        cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        # YOLO detect
        results = yolo(frame, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)

        # Lọc các lớp waste/truck
        vehicle_mask = []
        for class_id in detections.class_id:
            class_name = results.names[int(class_id)].lower()
            is_waste = ("waste" in class_name) or ("truck" in class_name)
            vehicle_mask.append(is_waste)

        vehicle_mask = np.array(vehicle_mask)
        if len(vehicle_mask) > 0:
            vehicle_detections = detections[vehicle_mask]
        else:
            vehicle_detections = sv.Detections.empty()

        # build Detection objects
        detections_obj = []
        if len(vehicle_detections) > 0:
            xyxy_list = vehicle_detections.xyxy.tolist()
            confidence_scores = vehicle_detections.confidence.tolist()
            class_ids = vehicle_detections.class_id.tolist()
            class_names = [results.names[int(i)].lower().replace(" ", "_") for i in class_ids]

            for i in range(len(xyxy_list)):
                # chuẩn hoá class name
                cn = class_names[i]
                norm_cn = "waste_truck" if ("waste" in cn or "truck" in cn) else cn
                det_msg = {
                    "xyxy": xyxy_list[i],
                    "confidence": confidence_scores[i],
                    "class_id": class_ids[i],
                    "class_name": norm_cn,
                    "frame_id": frame_id,
                    "cam_id": cam_id,
                    "detect_time": frame_id,
                    "push_time": datetime.now().strftime("%d/%m/%y %H:%M:%S"),
                    "video_url": video_path,
                }
                detections_obj.append(
                    Detection(
                        msg=det_msg, frame_id=frame_id, cam_id=cam_id, video_url=video_path
                    )
                )

        # attach classifier to camera
        def classify_tailgate_func(frame_bgr, bbox_xyxy):
            pil_rgb = crop_tail_rgb(frame_bgr, bbox_xyxy)
            cid, conf, _ = classifier.predict(pil_rgb)  # 0=CLOSE, 1=OPEN
            return (cid == 1), conf

        camera.classify_tailgate_func = classify_tailgate_func

        # Cập nhật tracks
        camera.update_tracks(
            detections=detections_obj,
            frame_id=frame_id,
            video_url=video_path,
            frame=frame,
            testing=False,
        )

        # Kiểm tra event (trả về list[list[Detection]] với -50:)
        event_detections, event_confs, _ = camera.event_checking(frame_id=frame_id, frame=frame)

        # Khi có event
        if event_detections:
            os.makedirs(save_frame_dir, exist_ok=True)
            os.makedirs(save_video_dir, exist_ok=True)

            for det_list in event_detections:
                if not det_list:
                    continue
                det_now = det_list[-1]
                track_id = det_now.track_id

                # tạo writer lần đầu cho track
                if track_id not in track_videos:
                    event_count += 1

                    # Lưu ảnh sự kiện hiện tại
                    x1, y1, x2, y2 = map(int, det_now.bbox)
                    display_frame = frame.copy()
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(display_frame, f"Violation ID:{track_id}",
                                (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    img_path = os.path.join(
                        save_frame_dir, f"{cam_id}_{video_name}_event{event_count}_f{frame_id}.jpg"
                    )
                    cv2.imwrite(img_path, display_frame)

                    # Tạo video writer cho track
                    track_video_path = os.path.join(
                        save_video_dir, f"{cam_id}_{video_name}_track{track_id}.mp4"
                    )
                    vw = cv2.VideoWriter(track_video_path, cv2.VideoWriter_fourcc(*"MP4V"), original_fps, size)
                    # Ghi pre-context
                    for ctx in context_frames:
                        vw.write(ctx)
                    track_videos[track_id] = vw
                    print(f"[NEW] Track {track_id} violation → {track_video_path}")

        # Ghi tiếp frame hiện tại cho các track đang có video mở
        live_ids = {t.track_id for t in camera.tracked_objects}
        for track_id in list(track_videos.keys()):
            # đóng nếu track biến mất
            if track_id not in live_ids:
                if track_videos[track_id].isOpened():
                    track_videos[track_id].release()
                    print(f"[CLOSE] Track {track_id} (disappeared)")
                del track_videos[track_id]
                continue

            # vẽ bbox hiện tại và ghi
            cur_det = None
            for t in camera.tracked_objects:
                if t.track_id == track_id:
                    cur_det = t.detections[-1] if len(t.detections) else None
                    break
            out_fr = frame.copy()
            if cur_det is not None:
                x1, y1, x2, y2 = map(int, cur_det.bbox)
                cv2.rectangle(out_fr, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(out_fr, f"Violation ID:{track_id}",
                            (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            if track_videos[track_id].isOpened():
                track_videos[track_id].write(out_fr)

    # đóng writer còn mở
    for tid, vw in track_videos.items():
        if vw.isOpened():
            vw.release()
            print(f"[CLOSE] Track {tid} final")

    cap.release()
    print(f"Hoàn thành xử lý video. Đã xử lý {frame_id} frames.")
    print(f"Phát hiện {event_count} violation(s).")


def main():
    parser = argparse.ArgumentParser(description="Waste truck tailgate (OPEN/CLOSE) with line rule")
    parser.add_argument("--model", type=str, required=True, help="YOLO weights (.pt/.engine)")
    parser.add_argument("--tail_onnx", type=str, required=True, help="Tailgate ONNX model")
    parser.add_argument("--video_url", type=str, required=True, help="Path to input video")
    parser.add_argument("--cam_id", type=str, required=False, help="Camera ID")
    parser.add_argument("--save_video_dir", type=str, default="events/waste_tailgate", help="Output root")
    args = parser.parse_args()

    # Load YOLO & classifier
    print(f"Loading YOLO model from {args.model}")
    yolo = YOLO(args.model)
    print(f"Loading tailgate classifier from {args.tail_onnx}")
    classifier = ONNXClassifier(args.tail_onnx)

    # HARD-CODED LINE_JSON → rule_line_points
    # LINE_JSON = {"line": {"x1":1765, "y1":136, "x2":1746, "y2":1065}}

    # Camera config (các ngưỡng có thể chỉnh tại đây)
    config = {
        "max_miss": 40,
        "cam_resolution": [1920, 1080],
        "confidence_threshold": 0.6,
        "min_track_length": 40,
        "target_class": ["waste"],
        "rule_line_points": [(1765, 136), (1746, 1065)],
        "open_debounce_frames": 30,
        "open_consistency": 0.88,
        "classifier_confidence_threshold": 0.85,
        "motion_threshold_pixels": 2.0,
    }
    camera = Camera(cam_id=args.cam_id, config=config)

    # Tạo thư mục lưu
    save_frame_dir = os.path.join(args.save_video_dir, "event_frames")
    save_video_dir = os.path.join(args.save_video_dir, "event_videos")
    os.makedirs(save_frame_dir, exist_ok=True)
    os.makedirs(save_video_dir, exist_ok=True)
    print(f"Saving frames to {save_frame_dir}")
    print(f"Saving videos to {save_video_dir}")

    process_video(args.video_url, yolo, args.cam_id, save_frame_dir, save_video_dir, camera, classifier)


if __name__ == "__main__":
    main()
