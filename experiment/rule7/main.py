import os
import cv2
import time
import argparse
import numpy as np
from collections import deque
from ultralytics import YOLO
import sys

# Thêm đường dẫn EWS root vào sys.path
ews_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print(f"EWS root dir: {ews_root}")
sys.path.insert(0, ews_root)

from cloud_app.internal.controller.rule7.camera import Camera
from cloud_app.internal.controller.rule7.detection import Detection
from cloud_app.internal.controller.rule7.track import Track
from supervision import Detections
from draw import draw_bb  # Import draw_bb từ draw.py

def main():
 
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default="F:\\DOCK\\EWS DEFAULT\\EWS\\EWS\\cloud_app\\internal\\model\\forklift_fine_tune.pt")
    parser.add_argument('--video', type=str, required=True)
    args = parser.parse_args()

    model = YOLO(args.model)
    class_name_to_id = {v: k for k, v in model.names.items()}
    forklift_class_id = class_name_to_id.get("forklift", 0)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Error: Cannot open video file {args.video}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if size[0] <= 0 or size[1] <= 0:
        print(f"Error: Invalid video size {size}")
        return

    video_name = os.path.basename(args.video).split('.')[0]
    events_dir = os.path.join(ews_root, "events", "rule7", video_name)
    os.makedirs(events_dir, exist_ok=True)
    
    cam_config = {
        "max_miss": 20,
        "cam_resolution": [1920, 1080], 
        "confidence_threshold": 0.5,
        "min_track_length": 10,
        "fps": fps,
        # "main_line": [(436, 6), (455, 476)],
        # "sub_line": [[(291, 31), (308, 468)],[(549, 23), (571, 462)]],
        # cam 1 
        # "main_line": [(471, 105), (478, 477)],
        # "sub_line": [[(323, 109) , (327, 336)],  [(600, 127) , (606, 476)]],
        # cam 4
        # "main_line": [(481, 38), (474, 477)],
        # "sub_line": [(321, 137) , (314, 433)],
        # cam 2
        "main_line": [[(337, 127), (334, 415)], [(26, 378), (292, 394)]],
        "sub_line": [[(511, 138), (524, 435)],[(193, 89), (195, 395) ], [(23, 250), (270, 321)]],
         # cam 3
        # "main_line": [[(787, 745), (1062, 755)]],
        # "sub_line": [[(803, 588) , (1084, 595)] ],
        #  cam 5
        # "main_line": [[(440, 2), (459, 476)]],
        # "sub_line": [[(246, 0), (265, 472)]],
        # cam 7
        "stop_duration_threshold":1, 
        "stop_speed_threshold": 0.3,   
        "target_class": ["forklift"],
    }

    camera = Camera(cam_id="forklift_cam", config=cam_config)

    output_path = os.path.join(events_dir, "forklift_stop_rule_output.mp4")
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    if not writer.isOpened():
        print(f"[ERROR] Cannot open writer for {output_path}")
        return

    frame_id = 0
    buffer_limit = int(fps * 10)
    frame_buffer = deque(maxlen=buffer_limit)
    saving_after_event = {}  # track_id -> (writer, remaining_frames)
    violation_tracks = set()  # Tập hợp track_id đã vi phạm
    violation_types = {}  # Lưu loại vi phạm cho mỗi track

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            print("Error: Cannot read frame")
            break

        frame_id += 1
        frame_buffer.append(frame.copy())
        display_frame = frame.copy()

        if display_frame is None or display_frame.size == 0:
            print(f"Error: Invalid frame at frame_id {frame_id}")
            continue

        result = model(frame)[0]
        detections = Detections.from_ultralytics(result)

        detection_objs = []
        for i in range(len(detections.xyxy)):
            class_id = detections.class_id[i]
            if model.names[class_id] != "forklift":
                continue

            detection_msg = {
                "xyxy": detections.xyxy[i].tolist(),
                "confidence": float(detections.confidence[i]),
                "class_id": class_id,
                "class_name": model.names[class_id],
                "detect_time": int(time.time())
            }

            det_obj = Detection(
                msg=detection_msg,
                frame_id=frame_id,
                cam_id="forklift_cam",
                video_url=args.video,
                extra_information={"start_time": int(time.time())}
            )
            detection_objs.append(det_obj)

        camera.update_tracks(
            detections=detection_objs,
            frame_id=frame_id,
            frame=frame,
            DetectionType=Detection,
            TrackType=Track
        )

        event_detections, event_confs, frame_1 = camera.event_checking(frame_id=frame_id, frame=display_frame)
        
        # Xử lý vi phạm mới và lưu video
        for event in event_detections:
            track_id = event.extra_information.get("track_id")
            violation_type = event.extra_information.get("violation_type", "unknown")
            
            # Thêm debug log để in ra giá trị bbox
            print(f"[DEBUG] Violation bbox for track {track_id}: {event.bbox}")
            
            # Nếu là vi phạm mới (chưa có trong violation_tracks), lưu video
            if track_id not in violation_tracks:
                violation_tracks.add(track_id)
                
                # Log thông tin vi phạm mới
                print(f"🚨 Vi phạm mới: Forklift {track_id} - {violation_type}")
                
                # Lưu event riêng cho vi phạm mới
                event_output_path = os.path.join(events_dir, f"violation_forklift_{track_id}.mp4")
                event_writer = cv2.VideoWriter(event_output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
                
                # Ghi lại 5 giây trước vi phạm
                for f in list(frame_buffer)[-int(fps * 5):]:
                    if f is not None and f.size > 0:
                        event_writer.write(f)
                    
                # Bắt đầu ghi thêm 5 giây sau vi phạm
                saving_after_event[track_id] = (event_writer, int(fps * 5))
            
            # Vẽ bbox đỏ cho tất cả vi phạm (cả mới và cũ)
            bbox = event.bbox
            
            # Sử dụng format cố định cho label
            fixed_label = f"Id: {track_id} violation: No Stopped"
                
            # Vẽ bbox với màu đỏ cho vi phạm
            display_frame = draw_bb(display_frame, bbox, color=(0, 0, 255), 
                                  label=fixed_label)

        # Ghi tiếp 5s sau vi phạm
        for tid in list(saving_after_event.keys()):
            event_writer, remaining = saving_after_event[tid]
            if display_frame is not None and display_frame.size > 0:
                event_writer.write(display_frame)
            saving_after_event[tid] = (event_writer, remaining - 1)

            if remaining - 1 <= 0:
                event_writer.release()
                del saving_after_event[tid]
                
        # Ghi frame vào video output
        if display_frame is not None and display_frame.size > 0:
            writer.write(display_frame)
        
        # Hiển thị frame
        try:
            if display_frame is not None and display_frame.size > 0:
                cv2.imshow("Rule 7 - Forklift Stop Rule", display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        except cv2.error as e:
            print(f"Error displaying frame: {e}")
            continue

    # Kết thúc
    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    
    print("\n" + "="*50)
    print(f"✅ Đã lưu video kết quả vào: {output_path}")
    print(f"✅ Đã lưu events vào: {events_dir}")
    print(f"🚨 Tổng số vi phạm xe nâng: {len(violation_tracks)}")
    print(f"🚨 Track ID vi phạm: {list(violation_tracks)}")
  

if __name__ == "__main__":
    main()
