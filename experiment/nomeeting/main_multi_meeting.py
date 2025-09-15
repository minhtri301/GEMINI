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

# Import camera controller mới cho đa cuộc họp
from cloud_app.internal.controller.nomeeting.camera_not_spam import Camera
from cloud_app.internal.controller.nomeeting.detection import Detection
from cloud_app.internal.controller.nomeeting.track import Track
from cloud_app.internal.pkg.box import draw_bb_delete_line_label, draw_box_simple
from cloud_app.internal.pkg.geometry import is_point_inside_polygon
from cloud_app.internal.pkg.box import get_box_center_bottom, is_two_boxs_intersecting
from shapely.geometry import Point, Polygon

def draw_info_overlay_top_left(img, info_dict, title="EME Platform Information",
                                      font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=0.6, text_color=(255, 255, 255),
                                      bg_color=(0, 0, 0), thickness=1, padding=10, line_spacing=6, margin_top=20,
                                      margin_left=20, transparency=0.5,  # 0.0: fully transparent, 1.0: fully opaque
                                      violation_status=None  # Thêm parameter để xác định màu
                                      ):
        """
        Draw an overlay box with title and key-value information at top-left of the image.

        Args:
            img: Input image (modified in-place)
            info_dict: Dictionary of info, e.g. {"Time": "...", "Object count": "..."}
            title: Title text
            font: Font used for text
            font_scale: Size of font
            text_color: BGR color of text
            bg_color: BGR color of background
            thickness: Text thickness
            padding: Padding inside the overlay box
            line_spacing: Spacing between lines
            margin_top: Margin from top of image
            margin_left: Margin from left of image
            transparency: 0.0 to 1.0, for background box
        """
        lines = [title] + [f"{key}: {value}" for key, value in info_dict.items()]
        sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
        max_width = max(w for w, h in sizes)
        line_height = sizes[0][1]
        total_height = len(lines) * line_height + (len(lines) - 1) * line_spacing

        # Calculate box position - top-left
        x = margin_left
        y = margin_top
        top_left = (x - padding, y - padding)
        bottom_right = (x + max_width + padding, y + total_height + padding)

        # Create overlay and blend with background
        overlay = img.copy()
        cv2.rectangle(overlay, top_left, bottom_right, bg_color, -1)
        cv2.addWeighted(overlay, transparency, img, 1 - transparency, 0, img)

        # Draw text - top to bottom
        current_y = y + line_height
        for line in lines:
            # Xác định màu cho từng dòng
            current_color = text_color
            
            # Nếu là dòng Violation status, thay đổi màu dựa trên trạng thái
            if "Violation status:" in line and violation_status:
                if "Undetermined" in line:
                    current_color = (0, 255, 255)  # Vàng
                elif "No violation" in line:
                    current_color = (0, 255, 0)    # Xanh lá
                elif "Violation" in line and "No violation" not in line:
                    current_color = (0, 0, 255)    # Đỏ
            
            cv2.putText(img, line, (x, current_y), font, font_scale, current_color, thickness, cv2.LINE_AA)
            current_y += (line_height + line_spacing)

# Thêm hàm mới để hiển thị thông tin nhiều cuộc họp
def draw_active_meetings_info(img, active_meetings, min_meeting_time,
                             font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=0.5, 
                             margin_top=150, margin_left=20, line_spacing=5):
    """
    Hiển thị thông tin về các cuộc họp đang active
    """
    if not active_meetings:
        return img
    
    # Vẽ tiêu đề
    cv2.putText(img, f"Active Meetings: {len(active_meetings)}", 
               (margin_left, margin_top), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    
    y_offset = margin_top + 25
    
    # Vẽ thông tin từng cuộc họp
    for i, meeting in enumerate(active_meetings):
        meeting_id = meeting["meeting_id"]
        participants = meeting["participants"]
        duration = meeting["duration"]
        confirmed = meeting["confirmed"]
        
        # Xác định màu dựa trên trạng thái xác nhận
        if confirmed:
            status_color = (0, 255, 0)  # Xanh lá - đã xác nhận
            status_text = "Confirmed"
        else:
            # Chưa xác nhận - màu dựa theo thời gian
            if duration >= min_meeting_time:
                status_color = (0, 255, 255)  # Vàng - đủ thời gian nhưng chưa xác nhận
                status_text = "Ready"
            else:
                progress = min(1.0, duration / min_meeting_time)
                # Từ đỏ (0,0,255) đến vàng (0,255,255) dựa vào progress
                g_value = int(255 * progress)
                status_color = (0, g_value, 255)
                status_text = f"In Progress"
        
        # Định dạng thời gian
        if duration < 60:
            time_str = f"{duration:.1f}s"
        else:
            minutes = int(duration // 60)
            seconds = int(duration % 60)
            time_str = f"{minutes}m:{seconds:02d}s"
        
        # Vẽ thông tin cuộc họp
        meeting_info = f"Meeting #{i+1}: {participants} persons, {time_str}, {status_text}"
        cv2.putText(img, meeting_info, (margin_left, y_offset), 
                   font, font_scale, status_color, 1, cv2.LINE_AA)
        y_offset += 20 + line_spacing
    
    return img

def main():
    parser = argparse.ArgumentParser(description="Multi-Meeting Detection")
    parser.add_argument('--model', type=str, default="F:/RAINSCALES/DOCK/EWS DEFAULT/EWS/EWS/cloud_app/internal/model/best.pt")
    parser.add_argument('--video', type=str, required=True)
    parser.add_argument('--polygon', type=str, default=None, help="Comma separated polygon points: x1,y1,x2,y2,...")
    parser.add_argument('--min_meeting_time', type=int, default=120, help="Minimum meeting duration in seconds")
    parser.add_argument('--intersect_threshold', type=int, default=80, help="Number of consecutive intersection frames required")
    parser.add_argument('--meeting_tolerance', type=int, default=10, 
                      help="Tolerance frames for meeting noise")
    parser.add_argument('--cooldown', type=int, default=900,
                      help="Cooldown period between events in seconds (15 minutes default)")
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
    
    # Tạo cấu hình camera - Hỗ trợ đa cuộc họp
    cam_config = {
        "max_miss": 40,
        "confidence_threshold": 0.7,
        "cam_resolution": size,
        "target_class": ["person"],
        "polygon": meeting_polygon,
        "min_meeting_time": args.min_meeting_time,      # Configurable meeting time
        "intersect_threshold": args.intersect_threshold, # Configurable intersection threshold
        "meeting_tolerance": args.meeting_tolerance,     # Configurable tolerance
        "event_cooldown": args.cooldown,                # Thời gian cooldown giữa các events
        "tenant_id": "default",
        "area_name": "meeting_area",
    }

    # Khởi tạo camera controller
    camera = Camera(cam_id="meeting_cam", config=cam_config)

    # Tạo writer để lưu video output
    output_path = os.path.join(events_dir, "multi_meeting_output.mp4")
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    if not writer.isOpened():
        print(f"[ERROR] Cannot open writer for {output_path}")
        return

    # Biến để theo dõi frame và buffer cho sự kiện
    frame_id = 0
    buffer_limit = int(fps * 10)  # Buffer 10 giây
    frame_buffer = deque(maxlen=buffer_limit)
    
    # Tracking events
    event_count = 0
    safety_meeting_count = 0
    no_safety_meeting_count = 0
    
    # Trạng thái vi phạm tổng quan 
    violation_status = "Undetermined"  # Undetermined / No violation / Violation
    
    # Event saving state
    saving_event_frames = 0
    current_event_writer = None

    print(f"Starting video processing with polygon: {meeting_polygon}")
    print(f"Minimum meeting time: {args.min_meeting_time} seconds")
    print(f"Intersection threshold: {args.intersect_threshold} consecutive frames")
    print(f"Cooldown period between events: {args.cooldown} seconds")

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
        cv2.polylines(display_frame, [np.array(polygon_points)], True, (0, 255, 0), 2)
        
        # Cập nhật trạng thái vi phạm tổng quan dựa trên số lượng cuộc họp active đã xác nhận
        active_meetings = extra_info.get("active_meetings", [])
        confirmed_meetings = sum(1 for meeting in active_meetings if meeting.get("confirmed", False))
        
        if confirmed_meetings > 0:
            violation_status = "No violation"  # Có ít nhất 1 cuộc họp đã xác nhận
        elif len(active_meetings) == 0:
            violation_status = "Undetermined"  # Không có cuộc họp nào
        
        # Tạo dictionary thông tin để hiển thị với overlay
        info_dict = {
            "Active meetings": f"{len(active_meetings)} ({confirmed_meetings} confirmed)",
            "Violation status": violation_status
        }
        
        # Sử dụng overlay để hiển thị thông tin ở góc trái trên
        draw_info_overlay_top_left(
            display_frame, 
            info_dict, 
            title="Multi-Meeting Detection",
            font_scale=0.7,
            transparency=0.7,
            violation_status=violation_status
        )
        
        # Hiển thị thông tin chi tiết về các cuộc họp active
        display_frame = draw_active_meetings_info(
            display_frame,
            active_meetings,
            args.min_meeting_time,
            margin_top=120
        )

        # Xử lý các sự kiện
        for i, detection in enumerate(event_detections):
            event_type = event_types[i] if i < len(event_types) else "UNKNOWN"
            event_count += 1
            
            # Lấy session_id từ extra information
            session_id = detection.extra_information.get("meeting_session_id", "unknown")
            
            # Xử lý dựa trên loại sự kiện
            if event_type == "SAFETY_MEETING":
                safety_meeting_count += 1
                # Đặt event output path có chứa session_id
                event_output_path = os.path.join(events_dir, f"safety_meeting_{event_count}_{session_id}_{frame_id}.mp4")
                
                # Log thông tin
                duration = detection.extra_information.get("meeting_duration", 0)
                participants = detection.extra_information.get("meeting_participants", 0)
                print(f"✅ Safety Meeting #{safety_meeting_count}: Duration: {duration:.1f}s, Participants: {participants}, Session: {session_id}")
                
            elif event_type == "NO_SAFETY_MEETING":
                no_safety_meeting_count += 1
                event_output_path = os.path.join(events_dir, f"no_safety_meeting_{event_count}_{session_id}_{frame_id}.mp4")
                
                # Log thông tin
                duration = detection.extra_information.get("meeting_duration", 0)
                remaining = detection.extra_information.get("remaining_persons", 0)
                print(f"⚠️ No Safety Meeting Violation #{no_safety_meeting_count}: Duration: {duration:.1f}s, Session: {session_id}")
            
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

        # Vẽ các track lên frame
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
                display_frame = draw_box_simple(display_frame, bbox, color=(0, 255, 0), 
                                            label=f"ID: {track_id}")
            else:
                # Màu vàng cho người ngoài vùng
                display_frame = draw_box_simple(display_frame, bbox, color=(255, 255, 0), 
                                            label=f"ID: {track_id}")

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
                cv2.imshow("Multi-Meeting Detection", display_frame)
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