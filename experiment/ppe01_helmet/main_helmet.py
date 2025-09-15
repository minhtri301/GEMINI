import os
import cv2
import sys
import json
import argparse
import torch
import torchvision.transforms as transforms
from PIL import Image
import supervision as sv
from ultralytics import YOLO
from datetime import datetime
sys.path.append("./")
from cloud_app.internal.controller.ppe01_helmet import Camera
from cloud_app.internal.controller.ppe01_helmet.detection import Detection
from cloud_app.internal.controller.ppe01_helmet.track import Track
from cloud_app.internal.pkg.box import draw_bb, draw_box_simple
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

config_map = {
    "default": {
        "max_miss": 40,            
        "cam_resolution": [1920, 1080], 
        "confidence_threshold": 0.7,
        "target_class": ["person"],
        "threshold": 0.9,        
        "violent_count": 0
    },
}

res_viz = {}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cpu":
    print("WARNING: Running on CPU. This will be much slower than GPU.")
    print("Consider using GPU for faster inference if available.")
else:
    print(f"GPU detected: {torch.cuda.get_device_name(0)}")
    print(f"CUDA version: {torch.version.cuda}")
    
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

ppe_labels = ["Wearing Hat"]

def process_video(video_path, yolo_model, resnet_model, cam_id, save_video_dir, camera, config, save_raw_video_dir):
    frame_id = 0
    cap = cv2.VideoCapture(video_path)
    size = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print("Input video url: {}".format(video_path))
    print(f"Video FPS: {fps}")
    video_name = os.path.basename(video_path).split(".")[0]
    cam_name = os.path.basename(os.path.dirname(video_path))
    
    # Tạo thư mục cần thiết cho video
    save_video_dir = os.path.join("./events", "helmet_detection", "event_videos")
    os.makedirs(save_video_dir, exist_ok=True)
    
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_video_path = f"{save_video_dir}/{cam_name}_{video_name}_helmet_output.mp4"
    output_video_writer = cv2.VideoWriter(
        output_video_path,
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (size[0], size[1])
    )
    
    violation_count = 0
    last_violation_time = 0
    non_violation_interval = 10
    
    # --- Buffer frame để lưu lại các frame trước sự kiện ---
    from collections import deque
    buffer_seconds = 5  # Số giây buffer trước sự kiện
    event_seconds = 5   # Số giây lưu sau sự kiện
    buffer_limit = int(fps * buffer_seconds)
    event_limit = int(fps * event_seconds)
    frame_buffer = deque(maxlen=buffer_limit)
    event_writers = {}  # track_id -> (writer, remaining_frames)
    event_active = {}   # track_id -> bool
    event_dir = os.path.join(save_video_dir, "event_clips")
    os.makedirs(event_dir, exist_ok=True)

    tracker = sv.ByteTrack()

    while cap.isOpened():
        frame_id += 1
        ret, frame = cap.read()
        if not ret:
            break
        
        h, w, _ = frame.shape
        frame_buffer.append(frame.copy())
        
        results = yolo_model(frame, verbose=False)[0]
        sv_detections = sv.Detections.from_ultralytics(results)
        person_mask = sv_detections.class_id == 1  # 1 là class_id của person trong COCO
        sv_detections = sv_detections[person_mask]

        if hasattr(tracker, 'update_with_detections'):
            tracked_sv_detections = tracker.update_with_detections(sv_detections)
        else:
            tracked_sv_detections = tracker.update(sv_detections)

        print("DEBUG - tracker_id list:", getattr(tracked_sv_detections, "tracker_id", None))

        xyxy_list = tracked_sv_detections.xyxy.tolist()
        confidence_scores = tracked_sv_detections.confidence.tolist()
        class_ids = tracked_sv_detections.class_id.tolist()
        class_names = tracked_sv_detections.data["class_name"].tolist() if "class_name" in tracked_sv_detections.data else ["person"] * len(class_ids)
        track_ids = tracked_sv_detections.tracker_id.tolist() if hasattr(tracked_sv_detections, 'tracker_id') else [-1] * len(class_ids)

        detection_data = []  # Sửa lỗi: phải khởi tạo trước khi dùng

        for i in range(len(xyxy_list)):
            try:
                # Lấy thông tin bounding box
                x1, y1, x2, y2 = map(int, xyxy_list[i])
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                # Cắt ảnh người phát hiện được
                person_crop = frame[y1:y2, x1:x2]
                if person_crop.size == 0:
                    continue
                
                # Chuyển đổi ảnh để đưa vào ResNet
                person_crop_rgb = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
                person_pil = Image.fromarray(person_crop_rgb)
                input_tensor = transform(person_pil).unsqueeze(0).to(device)
                
                # Dự đoán chỉ mũ bảo hiểm
                with torch.no_grad():
                    output = resnet_model(input_tensor)
                    probs = torch.sigmoid(output)[0].cpu().numpy()
                
                # Lấy kết quả từ model - chỉ lấy điểm mũ bảo hiểm
                wearing_helmet_score = float(probs[0])
                
                # Thêm vào detection_data, thêm track_id
                detection_data.append({
                    "xyxy": xyxy_list[i],
                    "confidence": confidence_scores[i],
                    "class_id": class_ids[i],
                    "class_name": class_names[i].lower().replace(" ", "_") if i < len(class_names) else "person",
                    "frame_id": frame_id,
                    "cam_id": cam_id,
                    "detect_time": frame_id,
                    "push_time": datetime.now().strftime("%d/%m/%y %H:%M:%S"),
                    "video_url": video_path,
                    "helmet_score": wearing_helmet_score,
                    "track_id": int(track_ids[i]) if i < len(track_ids) else -1
                })
                
            except Exception as e:
                print(f"Error processing detection: {e}")
                continue
        
        # Tạo Detection objects và cập nhật tracks (truyền track_id vào msg)
        detections = [Detection(msg=det, frame_id=frame_id, cam_id=cam_id, video_url=video_path) 
                     for det in detection_data]
        
        # Cập nhật tracks với detections mới
        frame_with_boxes = camera.update_tracks(
            detections=detections,
            frame_id=frame_id,
            video_url=video_path,
            frame=frame.copy(),
            draw_tracks=False
        )
        
        # Lấy các vi phạm từ camera.event_checking() - đã xử lý logic vi phạm ở đó
        violation_detections, _, _ = camera.event_checking(frame_id=frame_id, frame=frame_with_boxes)
        
        # Biến để theo dõi nếu có vi phạm trong frame này
        has_violation_in_frame = len(violation_detections) > 0
        
        # Tạo frame để ghi vào video đầu ra (luôn tạo cho mọi frame)
        output_frame = frame.copy()
        
        # Thêm timestamp vào góc trên bên trái cho tất cả các frame
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(output_frame, f"Time: {timestamp} | Frame: {frame_id}", 
                  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Xử lý từng vi phạm
        if has_violation_in_frame:
            event_time = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Vẽ mỗi vi phạm (event_checking đã lọc chỉ trả về các vi phạm)
            for violation in violation_detections:
                # Lấy track_id
                track_id = violation.track_id if hasattr(violation, 'track_id') else None
                if track_id is None:
                    continue
                    
                # Lấy original track ID để hiển thị
                original_track_id = track_id
                
                # Vẽ bounding box
                x1, y1, x2, y2 = map(int, violation.bbox)
                
                # Vẽ box màu đỏ
                cv2.rectangle(output_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                
                # Tạo text hiển thị trạng thái với ID
                status_text = f"No Wearing Helmet"
                
                # Vẽ text
                cv2.putText(output_frame, status_text, (x1, y1-20), 
                          cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
                
                # Tăng số đếm vi phạm
                violation_count += 1

                # --- Bắt đầu lưu video sự kiện cho track_id này nếu chưa có ---
                if track_id not in event_writers or event_writers[track_id][0] is None:
                    event_filename = f"event_{event_time}_track_{track_id}_frame_{frame_id}.mp4"
                    event_path = os.path.join(event_dir, event_filename)
                    event_writer = cv2.VideoWriter(event_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                    # Ghi các frame từ buffer trước sự kiện
                    for bf in frame_buffer:
                        event_writer.write(bf)
                    event_writers[track_id] = (event_writer, event_limit)
                    event_active[track_id] = True
                else:
                    # Nếu đã có writer, chỉ cần reset bộ đếm frame sau sự kiện
                    event_writers[track_id] = (event_writers[track_id][0], event_limit)
                    event_active[track_id] = True

        # --- Nếu đang lưu sự kiện cho track_id nào thì tiếp tục ghi các frame sau sự kiện ---
        for track_id in list(event_writers.keys()):
            writer, remaining = event_writers[track_id]
            if writer is not None and event_active.get(track_id, False):
                writer.write(output_frame)
                event_writers[track_id] = (writer, remaining - 1)
                # Khi đã đủ số frame sau sự kiện thì đóng writer
                if event_writers[track_id][1] <= 0:
                    writer.release()
                    event_writers[track_id] = (None, 0)
                    event_active[track_id] = False

        
        # Ghi frame vào video đầu ra (luôn ghi, bất kể có vi phạm hay không)
        output_video_writer.write(output_frame)
    
    # Đóng video writer
    output_video_writer.release()
    
    # Hiển thị thống kê
    print(f"Processing completed. Total helmet violations detected: {violation_count}")
    print(f"Output video saved to: {output_video_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="PPE01-Helmet-Detection")
    parser.add_argument("--yolo_model", type=str, default="./cloud_app/internal/model/best.pt", 
                      help="Path to YOLOv8 model for person detection")
    parser.add_argument("--resnet_model", type=str, default="./cloud_app/internal/model/resnet50_par_82.84.pth", 
                      help="Path to ResNet50 model for helmet detection")
    parser.add_argument("--video_url", type=str, required=True, 
                      help="Path to video file")
    parser.add_argument("--cam_id", type=str, default="test_camera", 
                      help="Camera ID")
    parser.add_argument("--save_video_dir", type=str, default="./events/helmet_detection", 
                      help="Directory to save event videos and frames")

    args = parser.parse_args()
    
    # Load YOLO model
    print(f"Loading YOLOv8 model from {args.yolo_model}")
    yolo = YOLO(args.yolo_model)
    
    # Load ResNet model
    print(f"Loading ResNet model from {args.resnet_model}")
    from cloud_app.internal.model.model import ResNet
    resnet_model = ResNet(num_classes=2).to(device)  # Vẫn giữ 2 lớp vì model được train với 2 lớp
    resnet_model.load_state_dict(torch.load(args.resnet_model, map_location=device))
    resnet_model.eval()
    
    # Setup directories
    video_path = args.video_url
    cam_name = os.path.basename(os.path.dirname(video_path))
    
    # Default to first config if camera name not found
    config = config_map.get(cam_name, config_map["default"])
    cam_id = args.cam_id
    
    # Initialize camera controller
    camera = Camera(cam_id=cam_id, config=config)
    
    # Setup save directories - chỉ cần thư mục video
    save_video_dir = f"{args.save_video_dir}/event_videos"
    save_raw_video_dir = f"{args.save_video_dir}/raw_videos/{cam_name}"
    
    os.makedirs(save_video_dir, exist_ok=True)
    os.makedirs(save_raw_video_dir, exist_ok=True)
    
    # Process video
    process_video(
        video_path=video_path,
        yolo_model=yolo,
        resnet_model=resnet_model,
        cam_id=cam_id,
        save_video_dir=save_video_dir,
        camera=camera,
        config=config,
        save_raw_video_dir=save_raw_video_dir
    )