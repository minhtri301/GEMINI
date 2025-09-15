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
from cloud_app.internal.controller.ppe import Camera, Track, Detection
from cloud_app.internal.pkg.box import draw_bb, draw_box_simple
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
config_map = {
    "linfox_DCBD-192_168_253_9": {
        "max_miss": 40, 
        "cam_resolution": [1920, 1080], 
        "confidence_threshold": 0.2,
        "target_class": ["person"],
        "threshold": 0.25,
        "violent_count": 0
    },
    # Cấu hình mặc định cho tất cả các camera
    "default": {
        "max_miss": 40, 
        "cam_resolution": [1920, 1080], 
        "confidence_threshold": 0.2,
        "target_class": ["person"],
        "threshold": 0.25,
        "violent_count": 0
    }
}
res_viz = {}

# Thiết lập device và các thông số cho model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cpu":
    print("WARNING: Running on CPU. This will be much slower than GPU.")
    print("Consider using GPU for faster inference if available.")
else:
    print(f"GPU detected: {torch.cuda.get_device_name(0)}")
    print(f"CUDA version: {torch.version.cuda}")
    
# Cập nhật labels phù hợp với model đã train
ppe_labels = ["Wearing Hat", "Wearing Vest"]

# Thiết lập transform cho model ResNet50
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def process_video(video_path, yolo_model, resnet_model, cam_id, save_frame_dir, save_video_dir, camera, config, save_raw_video_dir):
    frame_id = 0
    cap = cv2.VideoCapture(video_path)
    size = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    
    # Dictionary để lưu video writer cho từng track_id
    video_writers = {}
    # Dictionary để lưu frame list cho từng track_id
    frame_lists = {}
    # Dictionary để đánh dấu thời điểm bắt đầu vi phạm của từng track_id
    violation_start_times = {}
    
    print("Input video url: {}".format(video_path))
    video_name = os.path.basename(video_path).split(".")[0]
    
    while cap.isOpened():
        frame_id += 1
        ret, frame = cap.read()
        if not ret:
            break
            
        h, w, _ = frame.shape
        
        # YOLO phát hiện người
        results = yolo_model(frame, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)
        
        # Lọc chỉ giữ lại detections của người
        person_mask = detections.class_id == 0  # 0 là class_id của person
        detections = detections[person_mask]
        
        detection_data = []
        xyxy_list = detections.xyxy.tolist()
        confidence_scores = detections.confidence.tolist()
        class_ids = detections.class_id.tolist()
        class_names = detections.data["class_name"].tolist()
    
        # Xử lý từng phát hiện từ YOLO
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
                
                # Dự đoán mũ bảo hiểm và áo phản quang
                with torch.no_grad():
                    output = resnet_model(input_tensor)
                    probs = torch.sigmoid(output)[0].cpu().numpy()
                
                # Lấy kết quả từ model
                wearing_helmet_score = float(probs[0])
                wearing_vest_score = float(probs[1])
                
                # In ra thông tin để debug
                print(f"Person {i}: Helmet score={wearing_helmet_score:.2f}, Vest score={wearing_vest_score:.2f}")
                
                # Thêm vào detection_data
                detection_data.append({
                    "xyxy": xyxy_list[i],
                    "confidence": confidence_scores[i],
                    "class_id": class_ids[i],
                    "class_name": class_names[i].lower().replace(" ", "_"),
                    "frame_id": frame_id,
                    "cam_id": cam_id,
                    "detect_time": frame_id,
                    "push_time": datetime.now().strftime("%d/%m/%y %H:%M:%S"),
                    "video_url": video_path,
                    # Add attributes in the format expected by the PPE module
                    "par_attributes": {
                        "wearing_hat": wearing_helmet_score > config.get("threshold", 0.25),
                        "wearing_vest": wearing_vest_score > config.get("threshold", 0.25)
                    },
                    "wearing_helmet_scores": wearing_helmet_score,
                    "wearing_vest_scores": wearing_vest_score
                })
                
            except Exception as e:
                continue
        
        # Tạo Detection objects và cập nhật tracks
        detections = [Detection(msg=det, frame_id=frame_id, cam_id=cam_id, video_url=video_path) 
                     for det in detection_data]
        
        # Cập nhật tracks với detections mới
        frame_with_boxes = camera.update_tracks(
            detections=detections,
            frame_id=frame_id,
            video_url=video_path,
            frame=frame.copy()
        )
        
        # Kiểm tra sự kiện
        event_detections, event_conf, _ = camera.event_checking(frame_id=frame_id, frame=frame_with_boxes)
        
        # In thông tin về số lượng vi phạm phát hiện được
        if len(event_detections) > 0:
            print(f"Frame {frame_id}: Phát hiện {len(event_detections)} vi phạm!")
            # Debug: xem thuộc tính của camera và tracked_objects
            print(f"Camera has {len(camera.tracked_objects)} tracked objects")
            print(f"Camera ignored track IDs: {camera.ignore_track_ids}")
            print(f"Camera warned track IDs: {camera.warned_track_ids}")
            
            for i, track in enumerate(camera.tracked_objects):
                if hasattr(track, 'not_wearing_helmet') and track.not_wearing_helmet:
                    print(f"Track {track.track_id}: not wearing helmet")
                if hasattr(track, 'not_wearing_vest') and track.not_wearing_vest:  
                    print(f"Track {track.track_id}: not wearing vest")
                if hasattr(track, 'violent_count'):
                    print(f"Track {track.track_id}: violent_count = {track.violent_count}")
        
        # Xử lý từng vi phạm
        if len(event_detections):
            event_time = datetime.now().strftime("%Y%m%d_%H%M%S")
            cam_name = os.path.basename(os.path.dirname(video_path))
            
            for ed in event_detections:
                # Lấy track_id từ detection
                track_id = None
                
                # In ra thông tin vi phạm để debug
                print(f"Vi phạm: bbox={ed.bbox}, helmet_score={ed.get_helmet_score()}, vest_score={ed.get_vest_score()}")
                
                # Kiểm tra xem detection có thuộc tính track_id không
                if hasattr(ed, 'track_id') and ed.track_id is not None:
                    track_id = ed.track_id
                elif hasattr(ed, 'msg') and 'track_id' in ed.msg:
                    track_id = ed.msg['track_id']
                
                if track_id is None:
                    print("Không tìm thấy track_id trong detection")
                    continue
                
                # Sử dụng track_id trực tiếp
                original_track_id = int(track_id)
                
                # Tạo frame riêng cho vi phạm này
                frame_with_violation = frame.copy()
                
                # Vẽ bounding box
                x1, y1, x2, y2 = map(int, ed.bbox)
                cv2.rectangle(frame_with_violation, (x1, y1), (x2, y2), (0, 0, 255), 2)
                
                # Thêm thông tin về loại vi phạm
                helmet_score = ed.get_helmet_score()
                vest_score = ed.get_vest_score()
                
                # Tạo text hiển thị trạng thái
                status_parts = []
                threshold = config.get("threshold", 0.25)
                if helmet_score <= threshold:
                    status_parts.append("Not Wearing Hat")
                if vest_score <= threshold:
                    status_parts.append("Not Wearing Vest")
                
                if status_parts:
                    status_text = " and ".join(status_parts)
                else:
                    status_text = "Wearing All PPE"
                    
                # Vẽ text và score
                cv2.putText(frame_with_violation, status_text, (x1, y1-15), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.putText(frame_with_violation, f"Hat: {helmet_score:.2f}, Vest: {vest_score:.2f}", (x1, y1-40), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                
                # Lưu frame có vi phạm
                event_frame_path = f"{save_frame_dir}/{cam_name}_{video_name}_violation_{original_track_id}_{event_time}_{frame_id}.jpg"
                cv2.imwrite(event_frame_path, frame_with_violation)
                print(f"Đã lưu frame vi phạm tại: {event_frame_path}")
                
                # Khởi tạo video writer nếu chưa có
                if original_track_id not in video_writers:
                    video_path = f"{save_video_dir}/{cam_name}_{video_name}_violation_{original_track_id}.mp4"
                    video_writers[original_track_id] = cv2.VideoWriter(
                        video_path,
                        cv2.VideoWriter_fourcc(*"MP4V"),
                        25,
                        size,
                    )
                    frame_lists[original_track_id] = []
                    violation_start_times[original_track_id] = frame_id
                    print(f"Tạo video writer cho track_id {original_track_id} tại: {video_path}")
                
                # Thêm frame vào danh sách
                frame_lists[original_track_id].append(frame_with_violation)
        
        # Hiển thị frame
        cv2.imshow("PPE Detection", frame)
        if cv2.waitKey(1) == ord('q'):
            break
    
    # Đóng video writers và lưu video
    for track_id, writer in video_writers.items():
        if writer is not None:
            frame_list = frame_lists[track_id]
            for frame in frame_list:
                writer.write(frame)
            writer.release()
    
    # Lưu raw video nếu không có vi phạm nào được phát hiện
    if not video_writers:
        print("Không có vi phạm PPE nào được phát hiện, lưu video gốc...")
        raw_video_path = f"{save_raw_video_dir}/{os.path.basename(video_path)}"
        cap = cv2.VideoCapture(video_path)
        video_writer = cv2.VideoWriter(
            raw_video_path,
            cv2.VideoWriter_fourcc(*"MP4V"),
            25,
            size,
        )
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Đặt lại vị trí đọc từ đầu
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            video_writer.write(frame)
        video_writer.release()
        cap.release()
        print(f"Đã lưu video gốc tại: {raw_video_path}")
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="PPE-Detection")
    parser.add_argument("--yolo_model", type=str, default="./cloud_app/internal/model/yolov10m.pt", 
                      help="Path to YOLOv8 model for person detection")
    parser.add_argument("--resnet_model", type=str, default="./cloud_app/internal/model/resnet50_best_91.37.pth", 
                      help="Path to ResNet50 model for PPE detection")
    parser.add_argument("--video_url", type=str, required=True, 
                      help="Path to video file")
    parser.add_argument("--cam_id", type=str, default="test_camera", 
                      help="Camera ID")
    parser.add_argument("--save_video_dir", type=str, default="./events/ppe", 
                      help="Directory to save event videos and frames")

    args = parser.parse_args()
    
    # Load YOLO model
    print(f"Loading YOLOv8 model from {args.yolo_model}")
    yolo = YOLO(args.yolo_model)
    
    # Load ResNet model
    print(f"Loading ResNet model from {args.resnet_model}")
    from cloud_app.internal.model.model import ResNet
    resnet_model = ResNet(num_classes=2).to(device)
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
    
    # Setup save directories
    save_frame_dir = f"{args.save_video_dir}/event_frames"
    save_video_dir = f"{args.save_video_dir}/event_videos"
    save_raw_video_dir = f"{args.save_video_dir}/raw_videos/{cam_name}"
    
    os.makedirs(save_frame_dir, exist_ok=True)
    os.makedirs(save_video_dir, exist_ok=True)
    os.makedirs(save_raw_video_dir, exist_ok=True)
    
    # Process video
    process_video(
        video_path=video_path,
        yolo_model=yolo,
        resnet_model=resnet_model,
        cam_id=cam_id,
        save_frame_dir=save_frame_dir,
        save_video_dir=save_video_dir,
        camera=camera,
        config=config,
        save_raw_video_dir=save_raw_video_dir
    )
  