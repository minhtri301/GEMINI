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

from cloud_app.internal.controller.rule5 import Camera
from cloud_app.internal.controller.rule5.detection import Detection
from cloud_app.internal.controller.rule5.track import Track
from supervision import Detections
from draw import draw_bb
from cloud_app.internal.pkg.box import get_box_center_bottom

def main():
 
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default="F:\\DOCK\\EWS DEFAULT\\EWS\\EWS\\cloud_app\\internal\\model\\yolov10m.pt")
    parser.add_argument('--video', type=str, required=True)
    args = parser.parse_args()

    model = YOLO(args.model)
    class_name_to_id = {v: k for k, v in model.names.items()}
    person_class_id = class_name_to_id.get("person", 0)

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
    events_dir = os.path.join(ews_root, "events", "rule5", video_name)
    os.makedirs(events_dir, exist_ok=True)
   
    cam_config = {
        "max_miss": 40,
        "cam_resolution": [1920, 1080], 
        "confidence_threshold": 0.3,
        "min_track_length": 10,
        "direction_window_size": 5,
        "direction_stability_threshold": 3,
        "min_violation_confidence": 0.7,
        "target_class": ["person"],
        "stair_polygon": [(187, 206), (270, 186), (332, 234), (189, 272)],
        "stair_divider_line": [(237, 204), (267, 250)],
    }

    camera = Camera(cam_id="stair_cam", config=cam_config)

    output_path = os.path.join(events_dir, "stair_direction_output.mp4")
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    if not writer.isOpened():
        print(f"[ERROR] Cannot open writer for {output_path}")
        return

    frame_id = 0
    buffer_limit = int(fps * 10)
    frame_buffer = deque(maxlen=buffer_limit)
    saving_after_event = {}  # track_id -> (writer, remaining_frames)
    violation_tracks = set()  # Tập hợp track_id đã vi phạm

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            print("Error: Cannot read frame")
            break

        frame_id += 1
        frame_buffer.append(frame.copy())
        display_frame = frame.copy()

        # Kiểm tra frame hợp lệ
        if display_frame is None or display_frame.size == 0:
            print(f"Error: Invalid frame at frame_id {frame_id}")
            continue

        result = model(frame)[0]
        detections = Detections.from_ultralytics(result)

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
                "detect_time": int(time.time())
            }

            det_obj = Detection(
                msg=detection_msg,
                frame_id=frame_id,
                cam_id="stair_cam",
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
        
        # Vẽ các track lên frame
        for track in camera.tracked_objects:
            bbox = track.detections[-1].bbox
            track_id = track.track_id
            current_center = get_box_center_bottom(bbox)
            
            # Kiểm tra nếu người đã ra khỏi khu vực cầu thang
            if not camera._is_in_stair_area(current_center):
                # Nếu người đã vi phạm trước đó, reset trạng thái vi phạm
                if track_id in violation_tracks:
                    violation_tracks.remove(track_id)
                continue
            
            # Kiểm tra xem track có trong event_detections không (vi phạm mới)
            is_violating = any(event_list[0].track_id == track_id for event_list in event_detections)
            
            if is_violating:
                # Nếu có vi phạm mới, thêm vào set vi phạm
                violation_tracks.add(track_id)
            
            # Vẽ bounding box dựa trên trạng thái vi phạm
            if track_id in violation_tracks:
                # Nếu đang vi phạm, vẽ với màu đỏ
                display_frame = draw_bb(display_frame, bbox, color=(0, 0, 255), 
                                    label=f"ID: {track_id}")

        # ------------------------
        # 8. Xử lý vi phạm và lưu video
        # ------------------------
        for event_list in event_detections:
            event = event_list[0]  # Lấy Detection đầu tiên từ list
            track_id = event.track_id
            
            # Lấy thông tin vi phạm từ detection
            violation_info = event.extra_information
            direction = violation_info.get("direction", "unknown")
            side = violation_info.get("side", "unknown")
            confidence = violation_info.get("confidence", 0)
            
            # Highlight vi phạm trên frame
            bbox = event.bbox
            display_frame = draw_bb(display_frame, bbox, color=(0, 0, 255), 
                                   label=f"Wrong direction: {direction} on {side}")
            
            # Log thông tin vi phạm
            print(f"⚠️ Vi phạm: Track {track_id} đi {direction} ở phía {side} với độ tin cậy {confidence:.2f}")
            
            # Lưu event riêng
            event_output_path = os.path.join(events_dir, f"violation_{track_id}.mp4")
            event_writer = cv2.VideoWriter(event_output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
            
            # Ghi lại 5 giây trước vi phạm
            for f in list(frame_buffer)[-int(fps * 5):]:
                if f is not None and f.size > 0:
                    event_writer.write(f)
                
            # Bắt đầu ghi thêm 5 giây sau vi phạm
            saving_after_event[track_id] = (event_writer, int(fps * 5))

        # ------------------------
        # 9. Ghi tiếp 5s sau vi phạm
        # ------------------------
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
                cv2.imshow("Rule 5 - Stair Direction", display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        except cv2.error as e:
            print(f"Error displaying frame: {e}")
            continue

    # ------------------------
    # 10. Kết thúc
    # ------------------------
    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    
    print("\n" + "="*50)
    print(f"✅ Đã lưu video kết quả vào: {output_path}")
    print(f"✅ Đã lưu events vào: {events_dir}")
    print(f"🚶 Tổng số vi phạm đi sai hướng: {len(violation_tracks)}")
    print(f"🚶 Track ID vi phạm: {list(violation_tracks)}")
    print("="*50)

if __name__ == "__main__":
    main()
