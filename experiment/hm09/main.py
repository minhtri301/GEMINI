import os
import cv2
import sys
import json
import argparse
import supervision as sv
from ultralytics import YOLO
from datetime import datetime
from loguru import logger
import numpy as np
from tqdm import tqdm

import os.path
ews_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print(f"EWS root dir: {ews_root}")
sys.path.insert(0, ews_root)

from cloud_app.internal.controller.hm09.test import Camera
from cloud_app.internal.controller.hm09.track import Track
from cloud_app.internal.controller.hm09.detection import Detection
from cloud_app.internal.pkg.box import draw_bb, draw_box_simple

config_map = {
    "default": {
        "max_miss": 40,  
        "cam_resolution": [1920, 1080], 
        "confidence_threshold": 0.6,
        "min_track_length": 40,
        "target_class": ["person"],
    }
}

def draw_persons(frame, detections, confidences):
    """Vẽ tất cả người được phát hiện lên frame"""
    display_frame = frame.copy()
    for detection in detections:
        x1, y1, x2, y2 = map(int, detection.bbox)
        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        conf = confidences[detections.index(detection)] if detections.index(detection) < len(confidences) else 0.0
        # cv2.putText(display_frame, f"Person {detection.track_id} {conf:.2f}", 
        cv2.putText(display_frame, f"Person", 
                  (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                      0.8, (0, 255, 0), 2)
    
    # # Hiển thị tổng số người được phát hiện
    # cv2.putText(display_frame, f"Total persons: {len(detections)}", 
    #           (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 
    #           1.0, (0, 0, 255), 2)
    
    return display_frame

def process_video(video_path, yolo, cam_id, save_frame_dir, save_video_dir, camera, config):
    frame_id = 0
    event_count = 0
    event_in_progress = False
    event_video_writer = None
    
    cap = cv2.VideoCapture(video_path)
    size = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    original_fps = int(cap.get(cv2.CAP_PROP_FPS))
    video_name = os.path.basename(video_path).split(".")[0]
    
    # Buffer lưu frame trước khi có event
    context_frames = []
    max_context_frames = 30  # Lưu khoảng 1 giây với fps = 30
    
    # Buffer đếm số frame liên tục không có người trước khi kết thúc video
    no_person_buffer = 0
    buffer_frames = 60  # Đợi 2 giây không có người mới kết thúc video
    
    # Tạo thư mục lưu output
    os.makedirs(save_frame_dir, exist_ok=True)
    os.makedirs(save_video_dir, exist_ok=True)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_id += 1
        
        # Lưu frame vào buffer
        context_frames.append(frame.copy())
        if len(context_frames) > max_context_frames:
            context_frames = context_frames[-max_context_frames:]
        
        # Phát hiện đối tượng với YOLO
        results = yolo(frame, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)
        
        # Lọc chỉ lấy người
        person_mask = []
        for class_id in detections.class_id:
            class_name = results.names[int(class_id)].lower()
            is_person = class_name == "person"
            person_mask.append(is_person)
        
        person_mask = np.array(person_mask)
        if len(person_mask) > 0:
            person_detections = detections[person_mask]
        else:
            person_detections = sv.Detections.empty()
        
        # Chuyển đổi sang định dạng Detection của hệ thống
        detection_data = []
        if len(person_detections) > 0:
            xyxy_list = person_detections.xyxy.tolist()
            confidence_scores = person_detections.confidence.tolist()
            class_ids = person_detections.class_id.tolist()
            class_names = [results.names[int(i)].lower() for i in class_ids]
            
            for i in range(len(xyxy_list)):
                try:
                    detection_data.append(
                        {
                            "xyxy": xyxy_list[i],
                            "confidence": confidence_scores[i],
                            "class_id": class_ids[i],
                            "class_name": class_names[i],
                            "frame_id": frame_id,
                            "cam_id": cam_id,
                            "detect_time": frame_id,
                            "push_time": datetime.now().strftime("%d/%m/%y %H:%M:%S"),
                            "video_url": video_path,
                        }
                    )
                except Exception as e:
                    print(e)
        
        if not detection_data:
            detections_obj = []
        else:
            detections_obj = [
                Detection(
                    msg=det, frame_id=frame_id, cam_id=cam_id, video_url=video_path
                )
                for det in detection_data
            ]
        
        # Tạo biến chứa tất cả người có confidence >= 0.5, để vẽ bbox liên tục
        all_person_detections = []
        all_person_confs = []
        for det in detections_obj:
            if det.class_name == "person" and det.confidence >= 0.5:
                all_person_detections.append(det)
                all_person_confs.append(det.confidence)
        
        # Cập nhật tracks
        camera.update_tracks(
            detections=detections_obj, frame_id=frame_id, frame=frame.copy(), testing=False
        )
        
        # Kiểm tra event
        event_detections, event_confs, frame_with_event = camera.event_checking(frame_id=frame_id, frame=frame.copy())
        
        # Vẽ tất cả người lên frame, bất kể có phải event hay không
        display_frame = draw_persons(frame, all_person_detections, all_person_confs)
        
        # Nếu có event (có người)
        if len(event_detections) > 0:
            # Reset buffer đếm số frame không có người
            no_person_buffer = 0
            
            # Nếu chưa có event nào đang xử lý, tạo video mới
            if not event_in_progress:
                event_count += 1
                event_in_progress = True
                    
                # Tạo tên file video
                video_name_prefix = f"{cam_id}_{video_name}"
                event_video_path = os.path.join(
                        save_video_dir, 
                    f"{video_name_prefix}_event{event_count}.mp4"
                    )
                
                # Tạo video writer
                event_video_writer = cv2.VideoWriter(
                    event_video_path,
                        cv2.VideoWriter_fourcc(*"MP4V"),
                        original_fps,
                        size
                    )
                    
                # Lưu các frame trong buffer vào video (context trước khi có người)
                for ctx_frame in context_frames:
                    event_video_writer.write(ctx_frame)
                    
                logger.info(f"Created new event video: {event_video_path}")
            
            # Chỉ lưu ảnh cho frame đầu tiên của mỗi event
            if not event_in_progress or event_count == 1:
                video_name_prefix = f"{cam_id}_{video_name}"
                frame_path = os.path.join(save_frame_dir, f"{video_name_prefix}_event{event_count}_frame{frame_id}.jpg")
                cv2.imwrite(frame_path, display_frame)
                logger.info(f"Saved event frame: {frame_path}")
            
            # Ghi frame vào video
            if event_video_writer and event_video_writer.isOpened():
                event_video_writer.write(display_frame)
                
            logger.info(f"Event {event_count} ongoing at frame {frame_id} with {len(event_detections)} people")
        else:
            # Nếu không có event (không có người trong event_detection)
            if event_in_progress:
                # Tăng bộ đếm frame không có người
                no_person_buffer += 1
                
                # Nếu đã đủ số frame không có người, đóng video
                if no_person_buffer >= buffer_frames:
                    if event_video_writer and event_video_writer.isOpened():
                        # Đóng video vì không còn người trong thời gian đủ dài
                        event_video_writer.release()
                        event_in_progress = False
                        logger.info(f"Closed event video {event_count} - no more people detected for {buffer_frames} frames")
                else:
                    # Vẫn tiếp tục ghi frame vào video để tạo buffer sau khi không còn người
                    if event_video_writer and event_video_writer.isOpened():
                        # Ghi frame có vẽ bbox (nếu có người) hoặc frame gốc
                        if len(all_person_detections) > 0:
                            event_video_writer.write(display_frame)
                        else:
                            event_video_writer.write(frame)
    
    # Giải phóng tài nguyên
    cap.release()
    
    # Đóng video nếu còn mở
    if event_in_progress and event_video_writer and event_video_writer.isOpened():
        event_video_writer.release()
        logger.info(f"Closed unfinished event video {event_count}")
    
    logger.info(f"Finished processing video: {video_path}")
    logger.info(f"Detected {event_count} person events.")

def main():
    # Tạo parser argument
    parser = argparse.ArgumentParser(description="Human Movement Detection (HM09)")
    parser.add_argument("--model", type=str, required=False, default="best.pt",
                       help="Path to YOLO model")
    parser.add_argument("--video_url", type=str, required=True,
                       help="Path to input video")
    parser.add_argument("--cam_id", type=str, required=False, default="default",
                       help="Camera ID")
    parser.add_argument("--save_video_dir", type=str, default="events/human",
                       help="Directory to save event videos")
    
    args = parser.parse_args()
    
    video_path = args.video_url
    cam_name = os.path.basename(os.path.dirname(video_path))
    config = config_map.get(cam_name, config_map["default"])
    cam_id = args.cam_id if args.cam_id != "default" else cam_name
    logger.info(f"Loading YOLO model from {args.model}")
    yolo = YOLO(args.model)
    camera = Camera(cam_id=cam_id, config=config)
    save_frame_dir = f"{args.save_video_dir}/event_frames"
    save_video_dir = f"{args.save_video_dir}/event_videos"
    os.makedirs(save_frame_dir, exist_ok=True)
    os.makedirs(save_video_dir, exist_ok=True)
    logger.info(f"Saving frames to {save_frame_dir}")
    logger.info(f"Saving videos to {save_video_dir}")
    process_video(video_path, yolo, cam_id, save_frame_dir, save_video_dir, camera, config)

if __name__ == "__main__":
    main()
