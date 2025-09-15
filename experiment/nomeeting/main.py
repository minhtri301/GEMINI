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

# Import camera1.py (thuật toán mới)
from cloud_app.internal.controller.nomeeting.camera_not_spam import Camera
from cloud_app.internal.controller.nomeeting.detection import Detection
from cloud_app.internal.controller.nomeeting.track import Track
from cloud_app.internal.pkg.box import draw_bb_delete_line_label, draw_box_simple
from cloud_app.internal.pkg.geometry import is_point_inside_polygon
from cloud_app.internal.pkg.box import get_box_center_bottom, is_two_boxs_intersecting
from shapely.geometry import Point, Polygon
from supervision import Detections

def main():
    parser = argparse.ArgumentParser(description="Simplified Safety Meeting Detection")
    parser.add_argument('--model', type=str, default="F:/RAINSCALES/DOCK/EWS DEFAULT/EWS/EWS/cloud_app/internal/model/best.pt")
    parser.add_argument('--video', type=str, required=True)
    parser.add_argument('--polygon', type=str, default=None, help="Comma separated polygon points: x1,y1,x2,y2,...")
    parser.add_argument('--min_meeting_time', type=int, default=120, help="Minimum meeting duration in seconds")
    parser.add_argument('--intersect_threshold', type=int, default=50, help="Number of consecutive intersection frames required")
    parser.add_argument('--meeting_tolerance', type=int, default=10, 
                      help="Tolerance frames for meeting noise")
    args = parser.parse_args()

    # Tải mô hình YOLO
    model = YOLO(args.model)
    class_name_to_id = {v: k for k, v in model.names.items()}
    person_class_id = class_name_to_id.get("person", 0)

    # Mở video
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Error: Cannot open video file {args.video}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if size[0] <= 0 or size[1] <= 0:
        print(f"Error: Invalid video size {size}")
        return

    # Tạo thư mục đầu ra
    video_name = os.path.basename(args.video).split('.')[0]
    events_dir = os.path.join(ews_root, "events", "meeting", video_name)
    os.makedirs(events_dir, exist_ok=True)

    # Cấu hình polygon khu vực họp
    meeting_polygon = None
    if args.polygon:
        points = list(map(int, args.polygon.split(',')))
        meeting_polygon = [(points[i], points[i+1]) for i in range(0, len(points), 2)]
    else:
        # Polygon mặc định
        meeting_polygon = [(1099, 931), (1474, 725), (1728, 769), (1315, 1060), (1094, 932)]
        # meeting_polygon = [(1205, 751), (1478, 693), (1630, 751), (1397, 869), (1198, 756)]
    # Tạo cấu hình camera - Đơn giản hóa
    cam_config = {
        "max_miss": 40,
        "confidence_threshold": 0.7,
        "cam_resolution": size,
        "target_class": ["person"],
        "polygon": meeting_polygon,
        "min_meeting_time": args.min_meeting_time,  # Configurable meeting time
        "intersect_threshold": args.intersect_threshold,  # Configurable intersection threshold
        "meeting_tolerance": args.meeting_tolerance,  # Tolerance frames
        "meeting_distance": 100,  # Distance threshold (pixels)
        "safety_meeting_cooldown": 900,  # 15 phút cooldown để tránh spam
        "tenant_id": "default",
        "area_name": "meeting_area"
    }

    # Khởi tạo camera controller với thuật toán mới
    camera = Camera(cam_id="meeting_cam", config=cam_config)

    # Tạo writer để lưu video output
    output_path = os.path.join(events_dir, "safety_meeting_output.mp4")
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    if not writer.isOpened():
        print(f"[ERROR] Cannot open writer for {output_path}")
        return

    # Biến để theo dõi frame và buffer cho sự kiện - Đơn giản hóa
    frame_id = 0
    buffer_limit = int(fps * 10)  # Buffer 10 giây
    frame_buffer = deque(maxlen=buffer_limit)
    
    # Đơn giản hóa event tracking - Không cần track individual IDs
    event_count = 0  # Global event counter
    safety_meeting_count = 0
    no_safety_meeting_count = 0
    
    # Event saving state
    saving_event_frames = 0  # Số frames còn lại để ghi sau event
    current_event_writer = None

    print(f"Starting video processing with polygon: {meeting_polygon}")
    print(f"Minimum meeting time: {args.min_meeting_time} seconds")
    print(f"Intersection threshold: {args.intersect_threshold} consecutive frames")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            print("End of video or error reading frame")
            break

        frame_id += 1
        frame_buffer.append(frame.copy())
        display_frame = frame.copy()

        # Kiểm tra frame hợp lệ
        if display_frame is None or display_frame.size == 0:
            print(f"Error: Invalid frame at frame_id {frame_id}")
            continue

        # Chạy inference với mô hình YOLO
        result = model(frame)[0]
        detections = Detections.from_ultralytics(result)

        # Chuyển đổi detections sang định dạng phù hợp cho camera controller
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
                "track_id": -1  # Sẽ được cập nhật trong camera.update_tracks
            }

            det_obj = Detection(
                msg=detection_msg,
                frame_id=frame_id,
                cam_id="meeting_cam",
                video_url=args.video,
                extra_information={}
            )
            detection_objs.append(det_obj)

        # Cập nhật tracks với các detection mới
        camera.update_tracks(
            detections=detection_objs,
            frame_id=frame_id,
            frame=frame,
            DetectionType=Detection,
            TrackType=Track
        )

        # Kiểm tra sự kiện từ camera controller
        event_detections, event_confs, event_types, extra_info = camera.event_checking(
            frame_id=frame_id, 
            frame=display_frame
        )

        # Vẽ khu vực họp (polygon)
        polygon_points = extra_info["polygon"]
        # cv2.polylines(display_frame, [np.array(polygon_points)], True, (0, 255, 0), 2)
        
        # Vẽ thông tin trạng thái - Đơn giản hóa
        meeting_status = "ACTIVE" if extra_info["meeting_active"] else "INACTIVE"
        cv2.putText(display_frame, f"Meeting: {meeting_status}", 
                  (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        # cv2.putText(display_frame, f"Persons in area: {extra_info['persons_in_area']}", 
        #           (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Hiển thị thời gian meeting hiện tại
        if extra_info["meeting_duration"] > 0:
            cv2.putText(display_frame, f"Meeting time: {extra_info['meeting_duration']:.1f}s / {args.min_meeting_time}s", 
                      (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Hiển thị cooldown status
        cooldown_remaining = extra_info.get("cooldown_remaining", 0)
        if cooldown_remaining > 0:
            cv2.putText(display_frame, f"Cooldown: {cooldown_remaining:.0f}s remaining", 
                      (50, 300), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
        else:
            cv2.putText(display_frame, "Cooldown: Ready", 
                      (50, 300), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Hiển thị statistics
        cv2.putText(display_frame, f"Safety Meetings: {safety_meeting_count}", 
                  (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(display_frame, f"No Safety Meetings:: {no_safety_meeting_count}", 
                  (50, 250), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Xử lý các sự kiện - Đơn giản hóa
        for i, detection in enumerate(event_detections):
            event_type = event_types[i] if i < len(event_types) else "UNKNOWN"
            event_count += 1
            
            # Xử lý dựa trên loại sự kiện
            if event_type == "SAFETY_MEETING":
                safety_meeting_count += 1
                event_output_path = os.path.join(events_dir, f"safety_meeting_{event_count}_{frame_id}.mp4")
                
                # Log thông tin
                duration = detection.extra_information.get("meeting_duration", 0)
                participants = detection.extra_information.get("meeting_participants", 0)
                print(f"✅ Safety Meeting #{safety_meeting_count}: Duration: {duration:.1f}s, Participants: {participants}")
                
            elif event_type == "NO_SAFETY_MEETING":
                no_safety_meeting_count += 1
                event_output_path = os.path.join(events_dir, f"no_safety_meeting_{event_count}_{frame_id}.mp4")
                
                # Log thông tin
                duration = detection.extra_information.get("meeting_duration", 0)
                remaining = detection.extra_information.get("remaining_persons", 0)
                print(f"⚠️ No Safety Meeting Violation #{no_safety_meeting_count}: Duration: {duration:.1f}s, Remaining: {remaining}")
            
            else:
                continue
            
            # Tạo event video clip
            event_writer = cv2.VideoWriter(event_output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
            
            # Ghi lại 5 giây trước sự kiện từ buffer
            for f in list(frame_buffer)[-int(fps * 5):]:
                if f is not None and f.size > 0:
                    event_writer.write(f)
            
            # Setup để ghi thêm 5 giây sau sự kiện
            if current_event_writer is not None:
                current_event_writer.release()  # Close previous event if any
            
            current_event_writer = event_writer
            saving_event_frames = int(fps * 5)

        # Vẽ các track lên frame - Đơn giản hóa
        for track in camera.tracked_objects:
            if track.class_name.lower() != "person":
                continue
                
            bbox = track.detections[-1].bbox
            track_id = track.track_id
            
            # Kiểm tra nếu trong polygon
            bottom_center = get_box_center_bottom(bbox)
            person_point = Point(bottom_center)
            in_polygon = is_point_inside_polygon(person_point, Polygon(meeting_polygon))
            
            if in_polygon:
                # Màu xanh cho người trong vùng
                # display_frame = draw_bb(display_frame, bbox, color=(0, 255, 0), 
                #                       label=f"ID: {track_id}")
                display_frame = draw_bb_delete_line_label(display_frame, bbox, color=(0, 255, 0))
            # else:
            #     # Màu vàng cho người ngoài vùng
            #     display_frame = draw_box_simple(display_frame, bbox, color=(255, 255, 0), 
            #                                 label=f"ID: {track_id}")

        # Ghi frame vào event clip nếu đang trong quá trình lưu
        if current_event_writer is not None and saving_event_frames > 0:
            current_event_writer.write(display_frame)
            saving_event_frames -= 1
            
            if saving_event_frames <= 0:
                current_event_writer.release()
                current_event_writer = None

        # Ghi frame vào video output chính
        if display_frame is not None and display_frame.size > 0:
            writer.write(display_frame)

        # Hiển thị frame
        try:
            if display_frame is not None and display_frame.size > 0:
                cv2.imshow("Simplified Safety Meeting Detection", display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        except cv2.error as e:
            print(f"Error displaying frame: {e}")
            continue

    # Cleanup
    if current_event_writer is not None:
        current_event_writer.release()
    
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    # Kết quả tổng hợp
    print("\n" + "="*50)
    print(f"✅ Video processing completed!")
    print(f"✅ Main video saved to: {output_path}")
    print(f"✅ Events saved to: {events_dir}")
    print(f"🟢 Total Safety Meetings detected: {safety_meeting_count}")
    print(f"🔴 Total No Safety Meeting violations: {no_safety_meeting_count}")
    print(f"📊 Total events: {event_count}")
    print("="*50)


if __name__ == "__main__":
    main()
