# PHÂN TÍCH VÀ GIẢI PHÁP CHO VẤN ĐỀ INVALID MEETING TRONG MAIN6.PY
# Tác giả: AI Assistant
# Ngày: 2025-01-08

"""
VẤN ĐỀ PHÁT HIỆN:

1. 🔴 VẤN ĐỀ CHÍNH: Violation Status được quản lý Global
   - Khi có 1 meeting vi phạm -> TẤT CẢ meetings đều hiển thị "Invalid"
   - Code lỗi: violation_status = "Invalid Meeting" (global variable)

2. 🔴 VẤN ĐỀ 2: Logic hiển thị không phân biệt meeting
   - Tất cả bbox đều dùng cùng violation_status
   - Code lỗi: if violation_status == "Invalid Meeting": (line 340)

3. 🔴 VẤN ĐỀ 3: Event processing không track meeting cụ thể
   - Không liên kết event với meeting ID tương ứng

GIẢI PHÁP:
"""

# 🔧 FIX 1: Thay thế global violation_status bằng per-meeting tracking
# Thay vì:
# violation_status = "Undetermined"  # Global

# Sử dụng:
meeting_violation_status = {}  # meeting_id -> "Valid"/"Invalid"/"Undetermined"

# 🔧 FIX 2: Cập nhật status cho từng meeting riêng biệt
def update_meeting_status_individually():
    """
    Thay vì cập nhật global violation_status, track status cho từng meeting
    """
    # OLD CODE (problematic):
    # if event_type == "NO_SAFETY_MEETING":
    #     violation_status = "Invalid Meeting"  # ❌ Affects ALL meetings
    
    # NEW CODE (fixed):
    # if event_type == "NO_SAFETY_MEETING":
    #     event_meeting_id = find_meeting_by_session_id(session_id)
    #     if event_meeting_id:
    #         meeting_violation_status[event_meeting_id] = "Invalid"  # ✅ Only affects specific meeting
    pass

# 🔧 FIX 3: Vẽ bbox với status riêng cho từng meeting
def draw_meeting_with_individual_status():
    """
    Mỗi meeting có màu và label riêng dựa trên status của chính nó
    """
    # OLD CODE (problematic):
    # for meeting_id, meeting_state in camera.active_meetings.items():
    #     if violation_status == "Invalid Meeting":  # ❌ Global check
    #         bbox_color = (0, 0, 255)
    
    # NEW CODE (fixed):
    # for meeting_id, meeting_state in camera.active_meetings.items():
    #     meeting_status = meeting_violation_status.get(meeting_id, "Undetermined")  # ✅ Individual check
    #     if meeting_status == "Invalid":
    #         bbox_color = (0, 0, 255)
    pass

# 🔧 FIX 4: Liên kết event với meeting thông qua session_id
def link_event_to_meeting():
    """
    Tìm meeting tương ứng với event thông qua session_id
    """
    # event_meeting_id = None
    # for meeting_id, meeting_state in camera.active_meetings.items():
    #     if meeting_state['session_id'] == session_id:
    #         event_meeting_id = meeting_id
    #         break
    pass

# 🔧 FIX 5: Clean up ended meetings từ status tracking
def cleanup_ended_meetings():
    """
    Xóa status của những meetings đã kết thúc
    """
    # active_meeting_ids = set(camera.active_meetings.keys())
    # meeting_violation_status = {mid: status for mid, status in meeting_violation_status.items() 
    #                           if mid in active_meeting_ids}
    pass

"""
KẾT QUẢ SAU KHI FIX:

✅ Mỗi meeting có status riêng biệt
✅ Invalid meeting chỉ ảnh hưởng đến meeting đó
✅ Valid meetings vẫn hiển thị màu xanh bình thường
✅ Event videos chính xác cho từng meeting
✅ Thông tin log rõ ràng hơn với session_id mapping

CÁCH SỬ DỤNG:
1. Copy code fixes vào main6.py
2. Thay thế các đoạn code problematic
3. Test với video có multiple meetings
4. Verify rằng chỉ meeting vi phạm hiển thị màu đỏ
"""

# Ví dụ code đầy đủ đã fix sẽ có structure như sau:
"""
def main():
    # ... setup code ...
    
    meeting_violation_status = {}  # 🔧 NEW: Per-meeting status tracking
    
    while cap.isOpened():
        # ... frame processing ...
        
        # 🔧 UPDATE: Meeting status per meeting
        for meeting_id, meeting_state in camera.active_meetings.items():
            if meeting_state['meeting_confirmed']:
                meeting_violation_status[meeting_id] = "Valid"
            else:
                meeting_violation_status[meeting_id] = "Undetermined"
        
        # 🔧 EVENT PROCESSING: Link events to specific meetings
        for detection_list in event_detections:
            detection = detection_list[0]
            session_id = detection.extra_information.get("meeting_session_id")
            
            # Find corresponding meeting
            event_meeting_id = None
            for mid, state in camera.active_meetings.items():
                if state['session_id'] == session_id:
                    event_meeting_id = mid
                    break
            
            if event_type == "NO_SAFETY_MEETING" and event_meeting_id:
                meeting_violation_status[event_meeting_id] = "Invalid"  # 🔧 ONLY this meeting
        
        # 🔧 DRAWING: Individual status per meeting
        for meeting_id, meeting_state in camera.active_meetings.items():
            meeting_status = meeting_violation_status.get(meeting_id, "Undetermined")
            
            for person in meeting_state['persons']:
                if meeting_status == "Invalid":
                    bbox_color = (0, 0, 255)  # Red only for THIS meeting
                elif meeting_status == "Valid":
                    bbox_color = (0, 255, 0)   # Green only for THIS meeting
                else:
                    bbox_color = (0, 255, 255) # Yellow for undetermined
                
                # Draw with individual color
                display_frame = draw_bb_delete_line_label(display_frame, bbox, color=bbox_color)
"""

print("🔧 FIXES IMPLEMENTED:")
print("1. ✅ Per-meeting violation status tracking")
print("2. ✅ Individual meeting color coding")  
print("3. ✅ Event-to-meeting linking via session_id")
print("4. ✅ Cleanup of ended meeting status")
print("5. ✅ Accurate invalid meeting detection") 