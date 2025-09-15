"""
Test cmd/nomeeting/main.py with video file using camera5.py
"""

import os
import cv2
import time
import argparse
import sys
from ultralytics import YOLO
from supervision import Detections

# Add EWS root to path
ews_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ews_root)

from cloud_app.internal.controller.nomeeting.camera5 import Camera
from cloud_app.internal.controller.nomeeting.detection import Detection
from cloud_app.internal.controller.nomeeting.track import Track

def test_camera5_with_video(video_path, model_path):
    """Test camera5.py algorithm with video file"""
    
    # Load YOLO model
    model = YOLO(model_path)
    class_name_to_id = {v: k for k, v in model.names.items()}
    person_class_id = class_name_to_id.get("person", 0)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video file {video_path}")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    
    # Camera config similar to cmd/main.py pattern
    cam_config = {
        "max_miss": 40,
        "confidence_threshold": 0.7,
        "cam_resolution": size,
        "target_class": ["person"],
        "polygon": [(998, 911), (1433, 684), (1754, 736), (1303, 1067), (1006, 922)],
        "min_meeting_time": 120,
        "intersect_threshold": 50,
        "meeting_tolerance": 60,
        "meeting_distance": 100,
        "track_history_length": 10,
        "core_threshold": 0.6,
        "matching_threshold": 0.3,
    }
    
    # Initialize camera with camera5 algorithm
    camera = Camera(cam_id="test_cam", config=cam_config)
    
    frame_id = 0
    safety_meeting_count = 0
    no_safety_meeting_count = 0
    
    print(f"🎬 Testing camera5.py with video: {video_path}")
    print(f"📊 Camera config: {cam_config}")
    print("="*60)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_id += 1
        
        # Run YOLO inference
        result = model(frame)[0]
        detections = Detections.from_ultralytics(result)
        
        # Convert to Detection objects (similar to cmd/main.py)
        detection_objs = []
        for i in range(len(detections.xyxy)):
            class_id = detections.class_id[i]
            if class_id != person_class_id:
                continue
                
            detection_msg = {
                "xyxy": detections.xyxy[i].tolist(),
                "confidence": float(detections.confidence[i]),
                "class_id": class_id,
                "class_name": model.names[class_id],
                "detect_time": int(time.time()),
                "track_id": -1
            }
            
            det_obj = Detection(
                msg=detection_msg,
                frame_id=frame_id,
                cam_id="test_cam",
                video_url=video_path,
                image_size=size,
                extra_information={}
            )
            detection_objs.append(det_obj)
        
        # Update tracks (same as cmd/main.py)
        camera.update_tracks(
            detections=detection_objs, 
            frame_id=frame_id, 
            video_url=video_path
        )
        
        # Event checking (same as cmd/main.py)
        event_detections, event_confs, _ = camera.event_checking(frame_id=frame_id)
        
        # Process events (same as cmd/main.py logic)
        if event_detections:
            for event_detection, event_conf in zip(event_detections, event_confs):
                event_type = event_detection.extra_information.get("event_type", "UNKNOWN")
                
                if event_type == "SAFETY_MEETING":
                    safety_meeting_count += 1
                    duration = event_detection.extra_information.get("meeting_duration", 0)
                    participants = event_detection.extra_information.get("meeting_participants", 0)
                    session_id = event_detection.extra_information.get("meeting_session_id", "unknown")
                    track_ids = event_detection.extra_information.get("participant_track_ids", [])
                    
                    print(f"✅ DETECTED EVENT SAFETY_MEETING at frame {frame_id} cam test_cam video {video_path}")
                    print(f"   Duration: {duration:.1f}s, Participants: {participants}, Track IDs: {track_ids}, Session: {session_id}")
                    
                elif event_type == "NO_SAFETY_MEETING":
                    no_safety_meeting_count += 1
                    duration = event_detection.extra_information.get("meeting_duration", 0)
                    remaining = event_detection.extra_information.get("remaining_persons", 0)
                    session_id = event_detection.extra_information.get("meeting_session_id", "unknown")
                    track_ids = event_detection.extra_information.get("participant_track_ids", [])
                    
                    print(f"⚠️ DETECTED EVENT NO_SAFETY_MEETING at frame {frame_id} cam test_cam video {video_path}")
                    print(f"   Duration: {duration:.1f}s, Remaining: {remaining}, Track IDs: {track_ids}, Session: {session_id}")
        
        # Show progress every 100 frames
        if frame_id % 100 == 0:
            print(f"📍 Processing frame {frame_id}... Active meetings: {len(camera.active_meetings)}")
    
    cap.release()
    
    print("="*60)
    print(f"✅ Test completed!")
    print(f"🟢 Total SAFETY_MEETING events: {safety_meeting_count}")
    print(f"🔴 Total NO_SAFETY_MEETING events: {no_safety_meeting_count}")
    print(f"📊 Total frames processed: {frame_id}")
    print("="*60)

def main():
    parser = argparse.ArgumentParser(description="Test cmd/nomeeting/main.py with video using camera5.py")
    parser.add_argument('--video', type=str, required=True, help="Path to video file")
    parser.add_argument('--model', type=str, default="cloud_app/internal/model/best.pt", help="Path to YOLO model")
    args = parser.parse_args()
    
    test_camera5_with_video(args.video, args.model)

if __name__ == "__main__":
    main()