import os
import cv2
import sys
import json
import argparse
import numpy as np
import supervision as sv
from ultralytics import YOLO
from datetime import datetime
import torch

import os.path
ews_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print(f"EWS root dir: {ews_root}")
sys.path.insert(0, ews_root)

from cloud_app.internal.controller.veh04 import Camera, Track, Detection
from cloud_app.internal.pkg.box import draw_bb, draw_box_simple
from tqdm import tqdm
from collections import defaultdict

config_map = {
    "linfox_DCBD-192_168_253_9": {
        "max_miss": 40, 
        "cam_resolution": [1920, 1080], 
        "confidence_threshold": 0.6,
        "target_class": ["truck", "crane", "forklift"],  
        "min_frames_for_activity": 30,    
        "motion_threshold": 5.0,        
        "stop_threshold": 1.0,           
        "inactivity_frames": 40,         
    }, 
}

def draw_single_track(frame, detection, status):
    display_frame = frame.copy()
    box_color = (0, 255, 0)
    box = detection.bbox
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(display_frame, (x1, y1), (x2, y2), box_color, 2)
    status_text = f"{detection.class_name}    {status}"
    cv2.putText(display_frame, status_text, 
              (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
              0.9, box_color, 2)
    return display_frame

def save_event_frame(frame, track_id, frame_id, save_dir, video_name):
    os.makedirs(save_dir, exist_ok=True)
    frame_path = os.path.join(save_dir, f"{video_name}_track{track_id}_moving_frame{frame_id}.jpg")
    cv2.imwrite(frame_path, frame)
    return frame_path

def process_video(video_path, yolo, cam_id, save_frame_dir, save_video_dir, camera, config):
    frame_id = 0
    event_count = 0
    
    track_videos = {} 
    track_detections = {}  
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Không thể mở video: {video_path}")
        return
        
    size = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    
    original_fps = int(cap.get(cv2.CAP_PROP_FPS))
    print(f"Original video FPS: {original_fps}")
    print(f"Processing: {video_path}")
    video_name = os.path.basename(video_path).split(".")[0]
    
    # Buffer frames để lưu lại một số frame trước đó
    context_frames = []
    max_context_frames = 30
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print(f"Hết video sau {frame_id} frames")
            break
            
        frame_id += 1
        
        # Lưu frame vào context buffer
        context_frames.append(frame.copy())
        if len(context_frames) > max_context_frames:
            context_frames = context_frames[-max_context_frames:]
        
        results = yolo(frame, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)
        
        vehicle_mask = []
        for class_id in detections.class_id:
            class_name = results.names[int(class_id)].lower()
            is_vehicle_class = any(t in class_name for t in ["truck", "crane", "forklift"])
            vehicle_mask.append(is_vehicle_class)
        
        # Chuyển sang numpy array và lọc
        vehicle_mask = np.array(vehicle_mask)
        if len(vehicle_mask) > 0:
            # Filter chỉ lấy những đối tượng xe
            vehicle_detections = detections[vehicle_mask]
        else:
            vehicle_detections = sv.Detections.empty()
            
        # Chuẩn bị dữ liệu detection
        detection_data = []
        if len(vehicle_detections) > 0:
            xyxy_list = vehicle_detections.xyxy.tolist()
            confidence_scores = vehicle_detections.confidence.tolist()
            class_ids = vehicle_detections.class_id.tolist()
            # Chuyển class_ids sang class_names
            class_names = [results.names[int(i)].lower().replace(" ", "_") for i in class_ids]
            
            # Tạo detections cho detection_data
            for i in range(len(xyxy_list)):
                detection_data.append(
                    {
                        "xyxy": xyxy_list[i],
                        "confidence": confidence_scores[i],
                        "class_id": class_ids[i],
                        "class_name": class_names[i],
                        "frame_id": frame_id,
                        "cam_id": cam_id,
                        "detect_time": frame_id,
                        "push_time": datetime.now().strftime(
                            "%d/%m/%y %H:%M:%S"
                        ),
                        "video_url": video_path,
                    }
                )
                    
        # Xử lý detections
        if not detection_data:
            # Nếu không có detection, cập nhật với frame trống
            detections_obj = []
        else:
            detections_obj = [
                Detection(
                    msg=det, frame_id=frame_id, cam_id=cam_id, video_url=video_path
                )
                for det in detection_data
            ]
            
        # Lưu danh sách track_id trước khi cập nhật
        previous_track_ids = {track.track_id for track in camera.tracked_objects}
        
        # Update tracks
        camera.update_tracks(
            detections=detections_obj, 
            frame_id=frame_id, 
            video_url=video_path,
            frame=None, 
            testing=False
        )
        
        # Lấy danh sách track_id hiện tại
        current_track_ids = {track.track_id for track in camera.tracked_objects}
        
        # Kiểm tra các track_id đã biến mất
        disappeared_track_ids = previous_track_ids - current_track_ids
        
        # Đóng video cho các track đã biến mất
        for track_id in disappeared_track_ids:
            if track_id in track_videos and track_videos[track_id].isOpened():
                track_videos[track_id].release()
                print(f"Xe (ID: {track_id}) đã biến mất khỏi khung hình tại frame {frame_id}")
                print(f"Đóng video track {track_id}")
                del track_videos[track_id]
        
        event_detections, event_confs, _ = camera.event_checking(frame_id=frame_id, frame=frame)
        
        if event_detections:
            # Xử lý từng sự kiện
            for detections in event_detections:
                # detections là list các detection gần nhất (tối đa 50)
                detection = detections[-1]  # lấy detection mới nhất để lấy bbox, track_id, ...
                track_id = detection.track_id
                track_detections[track_id] = detections
                
                if track_id not in track_videos:
                    event_count += 1
                    # Vẽ frame với chuỗi detection (có thể vẽ nhiều bbox hoặc chỉ bbox cuối cùng)
                    single_track_frame = draw_single_track(frame, detection, "moving")
                    event_frame_path = save_event_frame(
                        single_track_frame, 
                        track_id,
                        frame_id,
                        save_frame_dir, 
                        f"{cam_id}_{video_name}"
                    )
                    print(f"Phát hiện xe mới (ID: {track_id}) di chuyển tại frame {frame_id}")
                    print(f"Đã lưu event frame: {event_frame_path}")
                    track_video_path = os.path.join(
                        save_video_dir, 
                        f"{cam_id}_{video_name}_track{track_id}.mp4"
                    )
                    track_videos[track_id] = cv2.VideoWriter(
                        track_video_path,
                        cv2.VideoWriter_fourcc(*"MP4V"),
                        original_fps,
                        size
                    )
                    for ctx_frame in context_frames:
                        track_videos[track_id].write(ctx_frame)
                    print(f"Tạo video theo dõi xe {track_id}: {track_video_path}")
        
        # Cập nhật video theo dõi các xe đang hoạt động
        for track_id in list(track_videos.keys()):
            if track_id not in current_track_ids:
                if track_videos[track_id].isOpened():
                    track_videos[track_id].release()
                    print(f"Xe (ID: {track_id}) đã biến mất khỏi khung hình tại frame {frame_id}")
                    print(f"Đóng video track {track_id}")
                    del track_videos[track_id]
                continue
            # Xử lý track đang active và có detection cập nhật
            if track_id in track_detections:
                detections = track_detections[track_id]
                detection = detections[-1]
                single_track_frame = draw_single_track(frame, detection, "moving")
                if track_videos[track_id].isOpened():
                    track_videos[track_id].write(single_track_frame)
    
    # Đóng tất cả video writers còn mở
    for track_id, video_writer in track_videos.items():
        if video_writer.isOpened():
            video_writer.release()
            print(f"Đóng video track {track_id} (chưa kết thúc)")
            
    cap.release()
        
    print(f"Hoàn thành xử lý video. Đã xử lý {frame_id} frames.")
    print(f"Phát hiện {event_count} sự kiện xe di chuyển.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="RainScale")
    parser.add_argument("--model", type=str, required=False, default="best.pt")
    parser.add_argument("--video_url", type=str, required=True)
    parser.add_argument("--cam_id", type=str, required=False)
    parser.add_argument(
        "--save_video_dir",
        type=str,
        default="events/vehicle2",
    )
    args = parser.parse_args()
    video_path = args.video_url
    dir_name = os.path.dirname(video_path)
    cam_name = os.path.basename(dir_name) if dir_name else "linfox_DCBD-192_168_253_9"
    
    config = config_map.get(cam_name, config_map["linfox_DCBD-192_168_253_9"])
    cam_id = args.cam_id if args.cam_id else cam_name
    
    model_path = args.model
    yolo = YOLO(model_path)
    camera = Camera(cam_id=cam_id, config=config)
    save_frame_dir = f"{args.save_video_dir}/event_frames"
    save_video_dir = f"{args.save_video_dir}/event_videos"
    os.makedirs(save_frame_dir, exist_ok=True)
    os.makedirs(save_video_dir, exist_ok=True)
    if args.video_url:
        video_path = args.video_url
        process_video(video_path, yolo, cam_id, save_frame_dir, save_video_dir, camera, config)
  