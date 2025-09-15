import os
import cv2
import time
import argparse
import numpy as np
from collections import deque
from ultralytics import YOLO
import sys
from supervision import Detections

# Thêm đường dẫn EWS root vào sys.path
ews_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print(f"EWS root dir: {ews_root}")
sys.path.insert(0, ews_root)

# Import camera1.py (thuật toán mới)
from cloud_app.internal.controller.nomeeting.camera5 import Camera
from cloud_app.internal.controller.nomeeting.detection import Detection
from cloud_app.internal.controller.nomeeting.track import Track
from cloud_app.internal.pkg.box import draw_bb_delete_line_label, draw_box_simple
from cloud_app.internal.pkg.geometry import is_point_inside_polygon
from cloud_app.internal.pkg.box import get_box_center_bottom, is_two_boxs_intersecting
from shapely.geometry import Point, Polygon

def draw_info_overlay_top_left(img, info_dict, title="EME Platform Information",
                                      font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=0.7, text_color=(255, 255, 255),
                                      bg_color=(0, 0, 0), thickness=1, padding=10, line_spacing=6, margin_top=20,
                                      margin_left=20, transparency=0.7,  
                                      violation_status=None  
                                      ):
        lines = [title] + [f"{key}: {value}" for key, value in info_dict.items()]
        sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
        max_width = max(w for w, h in sizes)
        line_height = sizes[0][1]
        total_height = len(lines) * line_height + (len(lines) - 1) * line_spacing

        x = margin_left
        y = margin_top
        top_left = (x - padding, y - padding)
        bottom_right = (x + max_width + padding, y + total_height + padding)

        overlay = img.copy()
        cv2.rectangle(overlay, top_left, bottom_right, bg_color, -1)
        cv2.addWeighted(overlay, transparency, img, 1 - transparency, 0, img)

        current_y = y + line_height
        for line in lines:
            current_color = text_color
            
            if "Violation status:" in line and violation_status:
                if "Undetermined" in line:
                    current_color = (0, 255, 255)  
                elif "No violation" in line:
                    current_color = (0, 255, 0)   
                elif "Violation" in line and "No violation" not in line:
                    current_color = (0, 0, 255)    
            
            cv2.putText(img, line, (x, current_y), font, font_scale, current_color, thickness, cv2.LINE_AA)
            current_y += (line_height + line_spacing)

def main():
    parser = argparse.ArgumentParser(description="Enhanced Multi-Meeting Safety Detection with Track ID History")
    parser.add_argument('--model', type=str, default="F:/RAINSCALES/DOCK/EWS DEFAULT/EWS/EWS/cloud_app/internal/model/best.pt")
    parser.add_argument('--video', type=str, required=True)
    parser.add_argument('--polygon', type=str, default=None, help="Comma separated polygon points: x1,y1,x2,y2,...")
    parser.add_argument('--min_meeting_time', type=int, default=120, help="Minimum meeting duration in seconds")
    parser.add_argument('--intersect_threshold', type=int, default=50, help="Number of consecutive intersection frames required")
    parser.add_argument('--meeting_tolerance', type=int, default=60, help="Tolerance frames for meeting noise")
    parser.add_argument('--track_history_length', type=int, default=10, help="Number of frames to keep in track ID history")
    parser.add_argument('--core_threshold', type=float, default=0.6, help="Threshold for core participant identification (0-1)")
    parser.add_argument('--matching_threshold', type=float, default=0.3, help="Minimum score threshold for meeting matching (0-1)")
    parser.add_argument('--meeting_distance', type=int, default=100, help="Distance threshold for meeting detection (pixels)")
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
    # Tạo cấu hình camera - Enhanced với track_id settings
    cam_config = {
        "max_miss": 40,
        "confidence_threshold": 0.7,
        "cam_resolution": size,
        "target_class": ["person"],
        "polygon": meeting_polygon,
        "min_meeting_time": args.min_meeting_time,  # Configurable meeting time
        "intersect_threshold": args.intersect_threshold,  # Configurable intersection threshold
        "tenant_id": "default",
        "area_name": "meeting_area",
        "meeting_tolerance": args.meeting_tolerance,
        # Enhanced track_id algorithm settings (configurable)
        "track_history_length": args.track_history_length,
        "core_threshold": args.core_threshold,
        "matching_threshold": args.matching_threshold,
        "meeting_distance": args.meeting_distance,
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
    
    # Trạng thái vi phạm
    violation_status = "Undetermined"  # Undetermined / No violation / Violation
    
    # Event saving state
    saving_event_frames = 0  # Số frames còn lại để ghi sau event
    current_event_writer = None

    print(f"Starting Enhanced Multi-Meeting Detection:")
    print(f"  Polygon: {meeting_polygon}")
    print(f"  Minimum meeting time: {args.min_meeting_time} seconds")
    print(f"  Intersection threshold: {args.intersect_threshold} consecutive frames")
    print(f"  Meeting tolerance: {args.meeting_tolerance} frames")
    print(f"  Track history length: {args.track_history_length} frames")
    print(f"  Core participant threshold: {args.core_threshold}")
    print(f"  Meeting matching threshold: {args.matching_threshold}")
    print(f"  Meeting distance threshold: {args.meeting_distance} pixels")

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
        event_detections, event_confs, _ = camera.event_checking(
            frame_id=frame_id, 
            frame=display_frame
        )

        # Vẽ khu vực họp (polygon)
        polygon_points = meeting_polygon
        # cv2.polylines(display_frame, [np.array(polygon_points)], True, (0, 255, 0), 2)
        
        # Cập nhật trạng thái vi phạm dựa trên active meetings
        meeting_active = len(camera.active_meetings) > 0
        meeting_times_info = []
        
        if meeting_active:
            # Tính duration cho từng meeting riêng biệt
            for meeting_id, meeting_state in camera.active_meetings.items():
                current_duration = time.time() - meeting_state['start_time']
                meeting_short_id = meeting_id[-4:]  # Lấy 4 ký tự cuối của meeting ID
                participants_count = len(meeting_state['persons'])
                progress_percent = min(100, (current_duration / args.min_meeting_time) * 100)
                
                # Thêm status indicator
                if meeting_state['meeting_confirmed']:
                    status_indicator = "✓"
                elif current_duration >= args.min_meeting_time:
                    status_indicator = "!"  # Đủ thời gian nhưng chưa confirm
                else:
                    status_indicator = f"{progress_percent:.0f}%"
                
                meeting_times_info.append(f"M{meeting_short_id}({participants_count}p): {current_duration:.1f}s [{status_indicator}]")
            
            if violation_status not in ["No violation", "Violation"]:
                violation_status = "Undetermined"
        
        # Tạo dictionary thông tin để hiển thị với overlay - Meeting Times cho từng meeting
        if meeting_times_info:
            meeting_time_display = " | ".join(meeting_times_info)
        else:
            meeting_time_display = f"0s / {args.min_meeting_time}s"
        
        # Thêm thông tin về active meetings - chi tiết hơn
        if camera.active_meetings:
            total_participants = sum(len(state['persons']) for state in camera.active_meetings.values())
            confirmed_meetings = sum(1 for state in camera.active_meetings.values() if state['meeting_confirmed'])
            active_meetings_info = f"{len(camera.active_meetings)} active, {total_participants} people, {confirmed_meetings} confirmed"
        else:
            active_meetings_info = "0 active"
        
        info_dict = {
            "Meeting Time": meeting_time_display,
            "Active Meetings": active_meetings_info,
            "Violation status": violation_status
        }
        
        # Sử dụng overlay để hiển thị thông tin ở góc trái trên
        draw_info_overlay_top_left(
            display_frame, 
            info_dict, 
            title="Safety Meeting Detection",
            violation_status=violation_status
        )

        # Xử lý các sự kiện - Enhanced với track_id support
        for i, detection_list in enumerate(event_detections):
            if not detection_list:
                continue
                
            detection = detection_list[0]  # Get first detection from list
            event_type = detection.extra_information.get("event_type", "UNKNOWN")
            event_count += 1
            
            # Xử lý dựa trên loại sự kiện
            if event_type == "SAFETY_MEETING":
                safety_meeting_count += 1
                violation_status = "No violation"  # Cập nhật trạng thái
                event_output_path = os.path.join(events_dir, f"safety_meeting_{event_count}_{frame_id}.mp4")
                
                # Log thông tin với track_ids
                duration = detection.extra_information.get("meeting_duration", 0)
                participants = detection.extra_information.get("meeting_participants", 0)
                track_ids = detection.extra_information.get("participant_track_ids", [])
                session_id = detection.extra_information.get("meeting_session_id", "unknown")
                print(f"✅ Safety Meeting #{safety_meeting_count}: Duration: {duration:.1f}s, Participants: {participants}, Track IDs: {track_ids}, Session: {session_id}")
                
            elif event_type == "NO_SAFETY_MEETING":
                no_safety_meeting_count += 1
                violation_status = "Violation"  # Cập nhật trạng thái
                event_output_path = os.path.join(events_dir, f"no_safety_meeting_{event_count}_{frame_id}.mp4")
                
                # Log thông tin với track_ids
                duration = detection.extra_information.get("meeting_duration", 0)
                remaining = detection.extra_information.get("remaining_persons", 0)
                track_ids = detection.extra_information.get("participant_track_ids", [])
                session_id = detection.extra_information.get("meeting_session_id", "unknown")
                print(f"⚠️ No Safety Meeting Violation #{no_safety_meeting_count}: Duration: {duration:.1f}s, Remaining: {remaining}, Track IDs: {track_ids}, Session: {session_id}")
            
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

        # Vẽ các track lên frame - Enhanced với meeting visualization
        meeting_colors = {}  # Dict để lưu màu cho từng meeting
        color_palette = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
        
        # Assign colors to active meetings
        for idx, (meeting_id, meeting_state) in enumerate(camera.active_meetings.items()):
            meeting_colors[meeting_id] = color_palette[idx % len(color_palette)]
        
        # Vẽ tracks cho từng meeting với màu riêng
        for meeting_id, meeting_state in camera.active_meetings.items():
            meeting_color = meeting_colors[meeting_id]
            for person in meeting_state['persons']:
                bbox = person.detections[-1].bbox
                track_id = person.track_id
                
                # Vẽ bbox với màu của meeting
                display_frame = draw_bb_delete_line_label(display_frame, bbox, color=meeting_color)
                
                # Thêm label với meeting info và progress
                x1, y1, x2, y2 = [int(coord) for coord in bbox]
                duration = time.time() - meeting_state['start_time']
                is_core = track_id in meeting_state.get('core_participants', set())
                core_indicator = "★" if is_core else ""
                progress_percent = min(100, (duration / args.min_meeting_time) * 100)
                
                # Status indicator
                if meeting_state['meeting_confirmed']:
                    status_indicator = "✓"
                elif duration >= args.min_meeting_time:
                    status_indicator = "!"
                else:
                    status_indicator = f"{progress_percent:.0f}%"
                
                meeting_label = f"M{meeting_id[-4:]} ID:{track_id}{core_indicator} {duration:.0f}s [{status_indicator}]"
                
                cv2.putText(display_frame, meeting_label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, meeting_color, 2)
        
        # Vẽ các track khác (không trong meeting) với màu xám
        for track in camera.tracked_objects:
            if track.class_name.lower() != "person":
                continue
                
            # Kiểm tra nếu track này không thuộc meeting nào
            in_any_meeting = False
            for meeting_state in camera.active_meetings.values():
                if any(p.track_id == track.track_id for p in meeting_state['persons']):
                    in_any_meeting = True
                    break
            
            if not in_any_meeting:
                bbox = track.detections[-1].bbox
                track_id = track.track_id
                
                # Kiểm tra nếu trong polygon
                bottom_center = get_box_center_bottom(bbox)
                person_point = Point(bottom_center)
                in_polygon = is_point_inside_polygon(person_point, Polygon(meeting_polygon))
                
                if in_polygon:
                    # Màu xám cho người trong vùng nhưng không họp
                    display_frame = draw_bb_delete_line_label(display_frame, bbox, color=(128, 128, 128))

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
