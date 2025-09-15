import os
import cv2
import sys
import json
import argparse
import numpy as np
from PIL import Image
from datetime import datetime
import torch, onnxruntime as ort
import torchvision.transforms as T
from ultralytics import YOLO
import supervision as sv

ews_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print(f"EWS root dir: {ews_root}")
sys.path.insert(0, ews_root)

from cloud_app.internal.controller.rsus_open.camera import Camera
from cloud_app.internal.controller.rsus_open.track import Track
from cloud_app.internal.controller.rsus_open.detection import Detection

def load_line(src):
    """
    Tải cấu hình line từ file JSON hoặc dict
    """
    if isinstance(src, dict):
        d = src
    elif isinstance(src, (str, bytes, os.PathLike)):
        with open(src, "r", encoding="utf-8") as f:
            d = json.load(f)
    else:
        raise TypeError(f"Unsupported type for LINE_JSON: {type(src)}")
    if "line" not in d:
        raise ValueError("Missing key 'line' in LINE_JSON data.")
    ln = d["line"]
    # Sửa lại: line là list 2 điểm
    if isinstance(ln, list) and len(ln) == 2:
        return [tuple(ln[0]), tuple(ln[1])]
    elif all(k in ln for k in ("x1","y1","x2","y2")):
        return [(int(ln["x1"]), int(ln["y1"])), (int(ln["x2"]), int(ln["y2"]))]
    else:
        raise ValueError("Line config must be a list of 2 points or dict with x1,y1,x2,y2")

# =================== CLASSIFIER ===================
class ONNXClassifier:
    """ONNX model (RGB 3-channel input)."""
    def __init__(self, onnx_path, device="cpu"):
        self.device = device
        self.sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        self.input_name = self.sess.get_inputs()[0].name
        self.mean = np.array([0.485,0.456,0.406], dtype=np.float32).reshape(1,1,3)
        self.std = np.array([0.229,0.224,0.225], dtype=np.float32).reshape(1,1,3)
        self.resize = T.Resize((224,224))
    
    def preprocess(self, pil_rgba):
        np_img = np.array(pil_rgba)
        if np_img.ndim == 2:
            np_img = np.stack([np_img]*3, axis=-1)
        if np_img.shape[2] == 3:
            gray = cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)
            edge = cv2.Canny(gray, 50, 150)
            np_img = np.dstack([np_img, edge])
        
        rgb = np_img[:,:,:3]
        x = (rgb.astype(np.float32)/255.0 - self.mean)/self.std
        return x.transpose(2,0,1)[np.newaxis, ...]
    
    def predict(self, pil_rgba):
        pil_rgba = self.resize(pil_rgba)
        x = self.preprocess(pil_rgba)
        logits = self.sess.run(None, {self.input_name: x})[0]
        # softmax ổn định số học
        m = logits.max(axis=1, keepdims=True)
        e = np.exp(logits - m)
        prob = e / e.sum(axis=1, keepdims=True)
        cid = int(prob.argmax(axis=1)[0])
        conf = float(prob[0, cid])
        return cid, conf, prob[0]

def crop_tail_to_rgba(frame_bgr, full_truck_xyxy):
    """
    Cắt phần đuôi xe từ frame và chuyển đổi thành RGBA
    """
    x1, y1, x2, y2 = map(int, full_truck_xyxy)
    H, W = frame_bgr.shape[:2]
    fw = max(0, x2 - x1); fh = max(0, y2 - y1)
    if fw <= 0 or fh <= 0:
        return Image.fromarray(np.zeros((224,224,4), np.uint8))
    TAIL_WIDTH_RATIO = 0.35
    TAIL_HEIGHT_RATIO = 1.0
    TAIL_Y_OFFSET_RATIO = 0.0
    tw = int(fw * TAIL_WIDTH_RATIO)
    th = int(fh * TAIL_HEIGHT_RATIO)
    ty1_off = int(fh * (1 - TAIL_HEIGHT_RATIO) / 2 + fh * TAIL_Y_OFFSET_RATIO)
    ty1 = max(y1, y1 + ty1_off); ty2 = min(y2, ty1 + th)
    tx1 = max(0, x2 - tw);       tx2 = max(tx1+1, min(W, x2))
    if tx2 <= tx1 or ty2 <= ty1:
        return Image.fromarray(np.zeros((224,224,4), np.uint8))
    crop = cv2.resize(frame_bgr[ty1:ty2, tx1:tx2], (224,224), cv2.INTER_AREA)
    img_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    edge    = cv2.Canny(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 50, 150)
    rgba    = np.dstack([img_rgb, edge])
    return Image.fromarray(rgba)

def draw_status_label(frame, x1, y1, x2, y2, status, track_id):
    """
    Vẽ nhãn trạng thái cho đối tượng
    """
    # Xác định màu dựa trên trạng thái
    if status == 1:  # OPEN
        color = (0, 255, 0)  # Xanh lá
        status_text = "OPEN"
    else:  # CLOSE
        color = (0, 0, 255)  # Đỏ
        status_text = "CLOSE"
    
    # Vẽ hình chữ nhật cho xe
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
    # Tạo label với ID và trạng thái
    label = f"Waste ID:{track_id} [{status_text}]"
    
    # Vẽ text
    cv2.putText(frame, label, (x1, max(y1-10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 
                0.7, color, 2, cv2.LINE_AA)
    
    return frame

def draw_violation(frame, x1, y1, x2, y2, track_id):
    """
    Vẽ nhãn vi phạm cho đối tượng
    """
    # Vẽ hình chữ nhật đỏ đậm hơn cho vi phạm
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 4)
    
    # Thêm nhãn "VIOLATION"
    cv2.putText(frame, f"VIOLATION (ID:{track_id})", (x1, y1 - 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3, cv2.LINE_AA)
    
    return frame

def draw_rule_line(frame, points, color=(0, 255, 255), thickness=2):
    """
    Vẽ line/polyline lên frame bằng OpenCV.
    """
    if len(points) < 2:
        return frame
    pts = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=thickness)
    return frame

def draw_statistics(frame, stats):
    """
    Vẽ thống kê lên frame
    """
    cv2.putText(frame, f"Open: {stats['open_count']} | Close: {stats['close_count']} | Violations: {stats['violations']}", 
               (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return frame

def process_video(video_path, yolo, classifier, cam_id, save_frame_dir, save_video_dir, camera, config):
    """
    Xử lý video và phát hiện vi phạm
    """
    frame_id = 0
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video file {video_path}")
        return
        
    size = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    
    # Tạo thư mục đầu ra
    os.makedirs(save_frame_dir, exist_ok=True)
    os.makedirs(save_video_dir, exist_ok=True)
    
    # Tạo writer cho video tổng thể
    output_video_path = f"{save_video_dir}/{os.path.basename(video_path)}"
    video_writer = cv2.VideoWriter(
        output_video_path,
        cv2.VideoWriter_fourcc(*"MP4V"),
        25,
        size,
    )
    
    print(f"Processing video: {video_path}")
    print(f"Output video: {output_video_path}")
    
    # Buffer để lưu frame
    frame_buffer = []
    
    # Xử lý từng frame
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_id += 1
        if frame_id % 5 != 0:  # Chỉ xử lý 1/5 frame để tăng tốc độ
            continue
            
        # Phát hiện đối tượng bằng YOLO
        results = yolo(frame, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)
        
        # Chuyển đổi thành Detection objects
        detection_objects = []
        for i in range(len(detections.xyxy)):
            try:
                # Lấy thông tin detection
                xyxy = detections.xyxy[i].tolist()
                confidence = float(detections.confidence[i])
                class_id = int(detections.class_id[i])
                class_name = detections.data["class_name"][i].lower().replace(" ", "_")
                
                # Cắt phần đuôi xe và phân loại OPEN/CLOSE
                tail_img = crop_tail_to_rgba(frame, xyxy)
                cid, cconf, prob = classifier.predict(tail_img)
                
                # Tạo detection object
                det = Detection(
                    msg={
                        "xyxy": xyxy,
                        "confidence": confidence,
                        "class_id": class_id,
                        "class_name": class_name,
                        "frame_id": frame_id,
                        "cam_id": cam_id,
                        "detect_time": frame_id,
                        "push_time": datetime.now().strftime("%d/%m/%y %H:%M:%S"),
                        "video_url": video_path,
                        "openclose_cid": cid,
                        "openclose_conf": cconf,
                    },
                    frame_id=frame_id,
                    cam_id=cam_id,
                    video_url=video_path
                )
                detection_objects.append(det)
            except Exception as e:
                print(f"Error processing detection: {e}")
        
        # Đảm bảo track_id không phải là -1 hoặc None
        next_id = 1
        for i, det in enumerate(detection_objects):
            if det.track_id is None or det.track_id < 0:
                det.track_id = next_id
                next_id += 1
        
        # Cập nhật tracks
        camera.update_tracks(
            detections=detection_objects,
            frame_id=frame_id,
            frame=frame.copy(),
            DetectionType=Detection,
            TrackType=Track,
            testing=True
        )
        
        # Kiểm tra vi phạm
        event_detections, event_confs, _ = camera.event_checking(frame_id=frame_id)
        
        # Tạo frame hiển thị
        display_frame = frame.copy()
        
        # Vẽ đường line nếu có
        if 'line' in config:
            display_frame = draw_rule_line(display_frame, config['line'], color=(0, 255, 255), thickness=2)
        
        # Vẽ trạng thái cho tất cả các track
        for track in camera.tracked_objects:
            if track.bbox:
                x1, y1, x2, y2 = map(int, track.bbox)
                tid = track.track_id
                status = camera.get_track_status(tid)
                display_frame = draw_status_label(display_frame, x1, y1, x2, y2, status, tid)
        
        # Vẽ vi phạm
        violation_tracks = camera.get_violation_tracks()
        for track in camera.tracked_objects:
            if track.track_id in violation_tracks and track.bbox:
                x1, y1, x2, y2 = map(int, track.bbox)
                display_frame = draw_violation(display_frame, x1, y1, x2, y2, track.track_id)
        
        # Vẽ thông tin frame và thống kê
        cv2.putText(display_frame, f"Frame: {frame_id}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (255, 255, 255), 2, cv2.LINE_AA)
        display_frame = draw_statistics(display_frame, camera.get_statistics())
        
        # Lưu frame vào buffer
        frame_buffer.append(display_frame)
        if len(frame_buffer) > 300:  # Giới hạn buffer size
            frame_buffer.pop(0)
        
        # Ghi frame vào video
        video_writer.write(display_frame)
        
        # Xử lý sự kiện vi phạm
        if event_detections:
            print(f"Detected {len(event_detections)} violations in frame {frame_id}")
            
            # Lưu frame vi phạm
            for i, event_list in enumerate(event_detections):
                # Lấy detection mới nhất từ danh sách
                latest_det = event_list[-1]
                x1, y1, x2, y2 = map(int, latest_det.bbox)
                tid = getattr(latest_det, 'track_id', -1)
                print(f"Violation in {video_path}: Track ID {tid}, bbox: {x1}, {y1}, {x2}, {y2}")
                
                # Lưu ảnh vi phạm
                event_img_path = f"{save_frame_dir}/{os.path.basename(video_path)}_{frame_id}_id{tid}.jpg"
                cv2.imwrite(event_img_path, display_frame)
    
    # Đóng video
    video_writer.release()
    print(f"Video saved to: {output_video_path}")
    
    # In thống kê
    stats = camera.get_statistics()
    print("\n===== PROCESSING STATISTICS =====")
    print(f"Total frames processed: {stats['total_frames']}")
    print(f"Total detections: {stats['total_detections']}")
    print(f"Open count: {stats['open_count']}")
    print(f"Close count: {stats['close_count']}")
    print(f"Violations detected: {stats['violations']}")
    print("================================\n")
    
    cap.release()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="RSUS_OPEN")
    parser.add_argument("--model", type=str, required=False, default="/path/to/yolo.pt")
    parser.add_argument("--classifier_model", type=str, required=False, default="/path/to/resnet50_best.pth")
    parser.add_argument("--video_url", type=str, required=True)
    parser.add_argument("--cam_id", type=str, required=False, default="cam1")
    parser.add_argument(
        "--save_video_dir",
        type=str,
        default="./inferences/rsus_open",
    )
    parser.add_argument("--line_json", type=str, required=False, default=None, help="Path to line config json")
    args = parser.parse_args()
    
    # Chuẩn bị các đường dẫn
    video_path = args.video_url
    cam_name = os.path.basename(video_path).split(".")[0]
    
    # Cấu hình
    config = {
        "max_miss": 40,
        "cam_resolution": [1920, 1080],
        "confidence_threshold": 0.6,
        "debounce_frames": 30,
        "consistency_percentage": 0.88,
        "classifier_confidence_threshold": 0.85,
        "line": [(1765, 136), (1746, 1065)],
        "target_class": ["waste"],  # Thêm target_class
    }
    
    # Tải cấu hình line từ file nếu có
    if args.line_json:
        config["line"] = load_line(args.line_json)
        
    # Khởi tạo các thư mục đầu ra
    save_frame_dir = f"{args.save_video_dir}/event_frames"
    save_video_dir = f"{args.save_video_dir}/event_videos"
    os.makedirs(save_frame_dir, exist_ok=True)
    os.makedirs(save_video_dir, exist_ok=True)
    
    # Tải các mô hình
    print(f"Loading YOLO model: {args.model}")
    yolo = YOLO(args.model)
    
    print(f"Loading classifier model: {args.classifier_model}")
    classifier = ONNXClassifier(args.classifier_model)
    
    # Khởi tạo camera
    cam_id = args.cam_id
    camera = Camera(cam_id=cam_id, config=config)
    
    # Xử lý video
    if args.video_url:
        process_video(video_path, yolo, classifier, cam_id, save_frame_dir, save_video_dir, camera, config)