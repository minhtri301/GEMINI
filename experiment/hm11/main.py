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
from cloud_app.internal.controller.nomeeting.camera4 import Camera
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
            
            # Kiểm tra màu cho status_indicator trong Meeting Time
            if "Meeting Time:" in line:
                if "Valid Meeting" in line:
                    current_color = (0, 255, 0)   # Màu xanh cho Valid Meeting
                elif "Invalid Meeting" in line:
                    current_color = (0, 0, 255)   # Màu đỏ cho Invalid Meeting
            
            cv2.putText(img, line, (x, current_y), font, font_scale, current_color, thickness, cv2.LINE_AA)
            current_y += (line_height + line_spacing)

def main():
    parser = argparse.ArgumentParser(description="Enhanced Multi-Meeting Safety Detection with Track ID History")
    parser.add_argument('--model', type=str, default="F:/RAINSCALES/DOCK/EWS DEFAULT/EWS/EWS/cloud_app/internal/model/best.pt")
    parser.add_argument('--video', type=str, required=True)
    parser.add_argument('--polygon', type=str, default=None, help="Comma separated polygon points: x1,y1,x2,y2,...")
    parser.add_argument('--min_meeting_time', type=int, default=110, help="Minimum meeting duration in seconds")
    parser.add_argument('--intersect_threshold', type=int, default=120, help="Number of consecutive intersection frames required (meeting will only start if a group is stable for this many frames)")
    parser.add_argument('--meeting_tolerance', type=int, default=60, help="Tolerance frames for meeting noise (frames allowed for a meeting to be inactive before ending)")
    parser.add_argument('--track_history_length', type=int, default=10, help="Number of frames to keep in track ID history")
    parser.add_argument('--core_threshold', type=float, default=0.6, help="Threshold for core participant identification (0-1)")
    parser.add_argument('--matching_threshold', type=float, default=0.3, help="Minimum score threshold for meeting matching (0-1)")
    parser.add_argument('--meeting_distance', type=int, default=100, help="Distance threshold for meeting detection (pixels)")
    parser.add_argument('--cluster_tolerance_max', type=int, default=50, help="Max frames a group can be unstable (missing) and still be considered the same cluster")
    args = parser.parse_args()

    # Tải mô hình YOLO
    model = YOLO(args.model, verbose=False)
    class_name_to_id = {v: k for k, v in model.names.items()}
    person_class_id = class_name_to_id.get("person", 3)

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
        meeting_polygon = [(998, 911), (1433, 684), (1754, 736), (1303, 1067), (1006, 922)]
    
    # Tạo cấu hình camera - Enhanced với track_id settings
    cam_config = {
        "max_miss": 60,
        "confidence_threshold": 0.3,
        "cam_resolution": [1920, 1080],
        "target_class": ["person"],
        "min_meeting_time": 110,
        "min_persons_for_meeting": 2, 
        "intersect_threshold": 300,
        "meeting_tolerance": 90,
        "meeting_distance": 80,
        "track_history_length": 10,
        "core_threshold": 0.6,
        "matching_threshold": 0.3,
        "cluster_tolerance_max": 50,
        "meeting_zone_radius": 140,  
        "vector_threshold": 2,       
        "zone_exit_threshold": 3,    
        "join_confirm_frames": 5,   
        "min_join_stay_time": 5,    
        "min_stay_before_leave_check": 4,  
        "min_approach_frames": 2,     
        "zone_margin": 10,
        "late_join_iou_threshold": 0.05,
        "zone_assignment": "nearest",
    } 

    # Khởi tạo camera contưroller với thuật toán mới
    camera = Camera(cam_id="meeting_cam", config=cam_config)

    # Tạo writer để lưu video output
    output_path = os.path.join(events_dir, "safety_meeting_output.mp4")
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    if not writer.isOpened():
        print(f"[ERROR] Cannot open writer for {output_path}")
        return

    # Biến để theo dõi frame và buffer cho sự kiện
    frame_id = 0
    buffer_limit = int(fps * 10)  # Buffer 10 giây
    frame_buffer = deque(maxlen=buffer_limit)
    
    # Event tracking
    event_count = 0
    safety_meeting_count = 0
    no_safety_meeting_count = 0
    comprehensive_meeting_count = 0
    
    # 🔧 FIX: Track violation status per meeting instead of globally
    meeting_violation_status = {}  # meeting_id -> "Valid"/"Invalid"/"Undetermined"
    
    # 🔧 NEW: Track ended invalid meetings with their specific info
    ended_invalid_meetings = {}  # {session_id: {"end_frame": frame_id, "track_ids": [], "meeting_info": {}}}
    invalid_display_duration = int(fps * 3)  # Display Invalid Meeting for 3 seconds
    
    # Event saving state
    saving_event_frames = 0
    current_event_writer = None

    print(f"Starting Enhanced Multi-Meeting Detection:")
    print(f"  Polygon: {meeting_polygon}")
    print(f"  Minimum meeting time: {args.min_meeting_time} seconds")
    print(f"  Intersection threshold: {args.intersect_threshold} consecutive frames (group must be stable this long)")
    print(f"  Meeting tolerance: {args.meeting_tolerance} frames (meeting can be inactive this long before ending)")
    print(f"  Cluster tolerance max: {args.cluster_tolerance_max} frames (group can be unstable this long and still be counted)")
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
        result = model(frame, verbose=False)[0]
        detections = Detections.from_ultralytics(result)

        # Chuyển đổi detections sang định dạng phù hợp cho camera controller
        detection_objs = []
        confidence_threshold = cam_config.get("confidence_threshold", 0.6)  # Lấy từ config
        
        for i in range(len(detections.xyxy)):
            class_id = detections.class_id[i]
            confidence = float(detections.confidence[i])
            
            # Filter theo class và confidence
            if class_id != person_class_id or confidence < confidence_threshold:
                continue

            detection_msg = {
                "xyxy": detections.xyxy[i].tolist(),
                "confidence": confidence,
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
        event_detections, event_conf, processed_frame = camera.event_checking(
            frame_id=frame_id, 
            frame=display_frame
        )
        
        # 🔍 DEBUG: Print detailed event information
        if event_detections:
            print(f"\n📋 FRAME {frame_id} - EVENTS DETECTED ({len(event_detections)}):")
            for i, event in enumerate(event_detections):
                print(f"  Event {i+1}:")
                print(f"    Class Name: {event.class_name}")
                print(f"    Confidence: {event_conf[i] if i < len(event_conf) else 'N/A'}")
                print(f"    Detect Time: {event.detect_time}")
                print(f"    Camera ID: {event.cam_id}")
                print(f"    Track ID: {event.track_id}")
                print(f"    BBox: {event.bbox}")
                if hasattr(event, 'extra_information') and event.extra_information:
                    print(f"    Extra Info:")
                    for key, value in event.extra_information.items():
                        print(f"      {key}: {value}")
                print()

        # 🔧 FIX: Clean up expired invalid meetings
        expired_sessions = []
        for session_id, info in ended_invalid_meetings.items():
            if frame_id - info["end_frame"] > invalid_display_duration:
                expired_sessions.append(session_id)
        
        for session_id in expired_sessions:
            del ended_invalid_meetings[session_id]

        # 🔧 FIX: Update meeting status tracking - remove global violation_status
        meeting_times_info = []
        violation_info_lines = []
        
        # Update meeting status per meeting
        for meeting_id, meeting_state in camera.active_meetings.items():
            current_duration = time.time() - meeting_state['start_time']
            meeting_short_id = meeting_id[-4:]
            participants_count = len(meeting_state['persons'])
            
            # Determine status per meeting
            if meeting_state['meeting_confirmed']:
                status_indicator = "Valid Meeting"
                meeting_violation_status[meeting_id] = "Valid"
            elif current_duration >= args.min_meeting_time:
                status_indicator = "READY"
                meeting_violation_status[meeting_id] = "Undetermined"
            else:
                status_indicator = f"{current_duration:.0f}s"
                meeting_violation_status[meeting_id] = "Undetermined"
            
            meeting_times_info.append(f"M{meeting_short_id}({participants_count}p): {status_indicator}")
            # Summarize violations for overlay
            v_counts = {}
            for log in meeting_state.get('violation_log', []):
                v_type = log['type']
                v_counts[v_type] = v_counts.get(v_type, 0) + 1
            if v_counts:
                v_summary = ", ".join([f"{k.split('_')[0]}:{v}" for k, v in v_counts.items()])
            else:
                v_summary = "None"
            violation_info_lines.append(f"M{meeting_short_id}: {v_summary}")

        # Clean up status for ended meetings
        active_meeting_ids = set(camera.active_meetings.keys())
        meeting_violation_status = {mid: status for mid, status in meeting_violation_status.items() 
                                  if mid in active_meeting_ids}
        
        # Display meeting information
        if meeting_times_info:
            meeting_time_display = " | ".join(meeting_times_info)
        else:
            meeting_time_display = ""
        
        violation_display = " | ".join(violation_info_lines)
        info_dict = {
            "Meeting Time": meeting_time_display,
            "Violations": violation_display
        }
        
        draw_info_overlay_top_left(
            display_frame, 
            info_dict, 
            title="Meeting Status Detection"
        )

        # 🔧 FIX: Enhanced event processing with per-meeting tracking
        for i, detection in enumerate(event_detections):
            if not detection:
                continue
                
            event_type = detection.extra_information.get("event_type", "UNKNOWN")
            session_id = detection.extra_information.get("meeting_session_id", "unknown")
            event_count += 1
            
            # 🔧 FIX: Find which meeting this event belongs to
            event_meeting_id = None
            for meeting_id, meeting_state in camera.active_meetings.items():
                if meeting_state['session_id'] == session_id:
                    event_meeting_id = meeting_id
                    break
            
            # Process events
            if event_type == "SAFETY_MEETING":
                safety_meeting_count += 1
                # 🔧 FIX: Update status for specific meeting only
                if event_meeting_id:
                    meeting_violation_status[event_meeting_id] = "Valid"
                
                event_output_path = os.path.join(events_dir, f"safety_meeting_{event_count}_{frame_id}.mp4")
                
                duration = detection.extra_information.get("meeting_duration", 0)
                participants = detection.extra_information.get("meeting_participants", 0)
                track_ids = detection.extra_information.get("participant_track_ids", [])
                print(f"✅ Valid Meeting #{safety_meeting_count}: Duration: {duration:.1f}s, Participants: {participants}, Track IDs: {track_ids}, Session: {session_id}")
                
            elif event_type == "COMPREHENSIVE_MEETING":
                comprehensive_meeting_count += 1
                
                event_output_path = os.path.join(events_dir, f"comprehensive_meeting_{event_count}_{frame_id}.mp4")
                
                duration = detection.extra_information.get("meeting_duration", 0)
                remaining = detection.extra_information.get("remaining_participants", 0)
                track_ids = detection.extra_information.get("participant_track_ids", [])
                violation_log = detection.extra_information.get("violation_log", [])
                initial_participants = detection.extra_information.get("initial_participants", [])
                all_participants = detection.extra_information.get("all_participants_ever", [])
                
                print(f"\n🔍 COMPREHENSIVE Meeting Report #{comprehensive_meeting_count}")
                print(f"   Session: {session_id}")
                print(f"   Duration: {duration:.1f}s")
                print(f"   Initial Participants: {len(initial_participants)}")
                print(f"   Total Participants Ever: {len(all_participants)}")
                print(f"   Remaining at End: {remaining}")
                print(f"   Final Track IDs: {track_ids}")
                
                # Analyze violations
                violations = [log for log in violation_log if 'VIOLATION' in log['type']]
                valid_actions = [log for log in violation_log if 'VALID' in log['type'] or 'REACHED' in log['type']]
                
                print(f"   📊 Violations Found: {len(violations)}")
                for i, violation in enumerate(violations, 1):
                    if violation['type'] == 'LATE_JOIN_VIOLATION':
                        print(f"      {i}. ⚠️ Late Join: Track {violation['track_id']} joined after threshold at {violation['meeting_duration']:.1f}s")
                    elif violation['type'] == 'EARLY_LEAVE_VIOLATION':
                        print(f"      {i}. ⚠️ Early Leave: Track {violation['track_id']} left before min time at {violation['meeting_duration']:.1f}s")
                    elif violation['type'] == 'INSUFFICIENT_MEETING_DURATION':
                        print(f"      {i}. ⚠️ Insufficient Duration: Meeting ended at {violation['meeting_duration']:.1f}s with {violation['remaining_participants']} participants")
                
                print(f"   ✅ Valid Actions: {len(valid_actions)}")
                for i, action in enumerate(valid_actions, 1):
                    if action['type'] == 'VALID_MEETING_REACHED':
                        print(f"      {i}. ✅ Valid Meeting: Reached min time at {action['meeting_duration']:.1f}s with {action['participants']} participants")
                
                # Determine overall meeting status
                has_violations = len(violations) > 0
                reached_min_time = any(action['type'] == 'VALID_MEETING_REACHED' for action in valid_actions)
                
                if reached_min_time and not has_violations:
                    overall_status = "FULLY_VALID"
                    safety_meeting_count += 1
                elif reached_min_time and has_violations:
                    overall_status = "VALID_WITH_VIOLATIONS"
                    safety_meeting_count += 1
                else:
                    overall_status = "INVALID"
                    no_safety_meeting_count += 1
                
                print(f"   🎯 Overall Status: {overall_status}")
                
                # Update meeting status
                if event_meeting_id:
                    if overall_status == "FULLY_VALID":
                        meeting_violation_status[event_meeting_id] = "Valid"
                    elif overall_status == "VALID_WITH_VIOLATIONS":
                        meeting_violation_status[event_meeting_id] = "Valid (with violations)"
                    else:
                        meeting_violation_status[event_meeting_id] = "Invalid"
                
            elif event_type == "NO_SAFETY_MEETING":
                no_safety_meeting_count += 1
                # 🔧 FIX: Update status for specific meeting only
                if event_meeting_id:
                    meeting_violation_status[event_meeting_id] = "Invalid"
                
                event_output_path = os.path.join(events_dir, f"no_safety_meeting_{event_count}_{frame_id}.mp4")
                
                duration = detection.extra_information.get("meeting_duration", 0)
                remaining = detection.extra_information.get("remaining_persons", 0)
                track_ids = detection.extra_information.get("participant_track_ids", [])
                print(f"⚠️ Invalid Meeting Violation #{no_safety_meeting_count}: Duration: {duration:.1f}s, Remaining: {remaining}, Track IDs: {track_ids}, Session: {session_id}")
                
                # 🔧 FIX: Store ended invalid meeting info để hiển thị riêng biệt
                ended_invalid_meetings[session_id] = {
                    "end_frame": frame_id,
                    "track_ids": track_ids,
                    "meeting_info": {
                        "duration": duration,
                        "participants": remaining,
                        "session_id": session_id
                    }
                }
            
            else:
                continue
            
            # Create event video clip
            event_writer = cv2.VideoWriter(event_output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
            
            # Write 5 seconds before event from buffer
            for f in list(frame_buffer)[-int(fps * 5):]:
                if f is not None and f.size > 0:
                    event_writer.write(f)
            
            # Setup to write 5 seconds after event
            if current_event_writer is not None:
                current_event_writer.release()
            
            current_event_writer = event_writer
            saving_event_frames = int(fps * 5)

        # 🔧 FIX: Draw tracks with per-meeting status instead of global
        meeting_colors = {}
        color_palette = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
        
        for idx, (meeting_id, meeting_state) in enumerate(camera.active_meetings.items()):
            meeting_colors[meeting_id] = color_palette[idx % len(color_palette)]
        
        # Draw tracks for each meeting with individual status
        for meeting_id, meeting_state in camera.active_meetings.items():
            meeting_status = meeting_violation_status.get(meeting_id, "Undetermined")
            
            # Draw meeting zone circle on frame
            zone_center = meeting_state.get('meeting_zone_center', None)
            zone_radius = int(meeting_state.get('meeting_zone_radius', 0))
            if zone_center and zone_radius > 0:
                cv2.circle(display_frame, (int(zone_center[0]), int(zone_center[1])), zone_radius, meeting_colors.get(meeting_id, (255,255,255)), 2)
            for person in meeting_state['persons']:
                bbox = person.detections[-1].bbox
                track_id = person.track_id
                
                x1, y1, x2, y2 = [int(coord) for coord in bbox]
                duration = time.time() - meeting_state['start_time']
                
                # 🔧 FIX: Determine color and label based on individual meeting status
                if meeting_status == "Invalid":
                    bbox_color = (0, 0, 255)  # Red for invalid
                    meeting_label = "Invalid Meeting"
                elif meeting_status == "Valid":
                    bbox_color = (0, 255, 0)  # Green for valid
                    meeting_label = "Valid Meeting"
                elif meeting_state['meeting_confirmed']:
                    bbox_color = (0, 255, 0)  # Green for confirmed
                    meeting_label = "Valid Meeting"
                elif duration >= args.min_meeting_time:
                    bbox_color = (0, 255, 255)  # Yellow for ready
                    meeting_label = ""
                else:
                    bbox_color = (0, 255, 255)  # Yellow for in progress
                    meeting_label = ""
                
                # Draw bbox with status-based color
                display_frame = draw_bb_delete_line_label(display_frame, bbox, color=bbox_color)
                
                # Add label only when there is a label with larger font
                if meeting_label:
                    cv2.putText(display_frame, meeting_label, (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, bbox_color, 2)

        # 🔧 FIX: Draw ended invalid meetings với bbox riêng biệt cho track_ids cụ thể
        for session_id, invalid_info in ended_invalid_meetings.items():
            invalid_track_ids = set(invalid_info["track_ids"])
            
            # Tìm và vẽ chỉ những track thuộc invalid meeting
            for track in camera.tracked_objects:
                if track.track_id in invalid_track_ids and len(track.detections) > 0:
                    bbox = track.detections[-1].bbox
                    x1, y1, x2, y2 = [int(coord) for coord in bbox]
                    
                    # Vẽ bbox màu đỏ chỉ cho những người trong invalid meeting
                    bbox_color = (0, 0, 255)  # Red for invalid meeting
                    meeting_label = "Invalid Meeting"
                    
                    display_frame = draw_bb_delete_line_label(display_frame, bbox, color=bbox_color)
                    
                    # Vẽ label "Invalid Meeting"
                    cv2.putText(display_frame, meeting_label, (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, bbox_color, 2)
        
        # Write frame to event clip if currently saving
        if current_event_writer is not None and saving_event_frames > 0:
            current_event_writer.write(display_frame)
            saving_event_frames -= 1
            
            if saving_event_frames <= 0:
                current_event_writer.release()
                current_event_writer = None

        # Write frame to main output video
        if display_frame is not None and display_frame.size > 0:
            writer.write(display_frame)

        # Display frame
        try:
            if display_frame is not None and display_frame.size > 0:
                cv2.imshow("Enhanced Meeting Status Detection", display_frame)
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

    # Final results
    print("\n" + "="*50)
    print(f"✅ Video processing completed!")
    print(f"✅ Main video saved to: {output_path}")
    print(f"✅ Events saved to: {events_dir}")
    print(f"🟢 Total Valid Meetings detected: {safety_meeting_count}")
    print(f"🔴 Total Invalid Meeting violations: {no_safety_meeting_count}")
    print(f"🔍 Total Comprehensive Meeting Reports: {comprehensive_meeting_count}")
    print(f"📊 Total events: {event_count}")
    print("="*50)


if __name__ == "__main__":
    main() 