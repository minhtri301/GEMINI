import supervision as sv
from shapely.geometry import Point, Polygon
import time
import math
from loguru import logger
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.nomeeting.track import Track
from cloud_app.internal.controller.nomeeting.detection import Detection
from cloud_app.internal.pkg.box import get_box_center_bottom, is_two_boxs_intersecting
from cloud_app.internal.pkg.geometry import is_point_inside_polygon

class Camera(BaseCamera):
    """
    Simplified Meeting Detection Algorithm
    Focus on global meeting state, not individual tracking
    """
    
    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        
        # Configuration
        self.polygon = config.get("polygon", [(1205, 751), (1478, 693), (1630, 751), (1397, 869), (1198, 756)])
        self.min_meeting_time = config.get("min_meeting_time", 120)  # 2 minutes
        self.min_persons_for_meeting = 2
        
        # Thêm configuration cho số frame giao nhau liên tục cần thiết để kích hoạt meeting
        self.intersect_frame_threshold = config.get("intersect_threshold", 30)  # 30 frames default
        
        # Thêm tolerance buffer để tránh violation do nhiễu khi meeting đã active
        self.meeting_tolerance_frames = config.get("meeting_tolerance", 30)  # 30 frames tolerance
        
        # Thêm khoảng cách tối đa để xác định người đang họp (pixels)
        self.meeting_distance_threshold = config.get("meeting_distance", 100)  # 100 pixels default
        
        # Simplified State với frame counting
        self.meeting_active = False
        self.meeting_start_time = None
        self.last_event_time = 0  # Tránh spam events
        self.meeting_confirmed = False  # Đánh dấu cuộc họp đã được xác nhận (SAFETY_MEETING)
        
        # Counter cho frame giao nhau liên tục
        self.consecutive_intersection_frames = 0
        
        # Buffer cho tolerance khi meeting active
        self.frames_without_intersection = 0  # Đếm frame không giao nhau khi meeting active
        
        # Pre-compute polygon for performance
        self._meeting_polygon = Polygon(self.polygon)

    def update_tracks(self, detections: list[Detection], frame_id: int, 
                     TrackType=Track, DetectionType=Detection, 
                     video_url: str = None, frame=None, testing=False):
        """Delegate to parent - không thay đổi"""
        return super().update_tracks(
            detections=detections, frame_id=frame_id, video_url=video_url,
            TrackType=TrackType, DetectionType=DetectionType, 
            frame=frame, testing=testing
        )

    def event_checking(self, frame_id: int, frame=None):
        """
        THUẬT TOÁN CHÍNH - Simplified Meeting Detection
        """
        current_time = time.time()
        
        # Step 1: Đếm số người trong polygon
        persons_in_area = self._count_persons_in_area()
        
        # Step 2: Kiểm tra meeting condition (intersection OR distance) nếu có ≥2 người
        has_meeting_condition = self._check_meeting_condition(persons_in_area) if len(persons_in_area) >= 2 else False
        
        # Step 3: Cập nhật bộ đếm frame meeting liên tục với tolerance
        self._update_meeting_counter_with_tolerance(has_meeting_condition)
        
        # Step 4: Logic state machine
        events = self._process_meeting_state(
            persons_count=len(persons_in_area),
            has_meeting_condition=has_meeting_condition,
            current_time=current_time
        )
        
        # Step 5: Format output
        return self._format_output(events, persons_in_area, current_time)
    
    def _update_meeting_counter_with_tolerance(self, has_current_meeting):
        """
        Cập nhật bộ đếm frame meeting liên tục với tolerance buffer
        """
        if has_current_meeting:
            # Nếu frame hiện tại có meeting condition
            self.consecutive_intersection_frames += 1
            self.frames_without_intersection = 0  # Reset counter không meeting
            logger.debug(f"Meeting condition detected - consecutive frames: {self.consecutive_intersection_frames}/{self.intersect_frame_threshold}")
        else:
            # Nếu không có meeting condition
            if self.meeting_active:
                # Khi meeting đang active, sử dụng tolerance buffer
                self.frames_without_intersection += 1
                logger.debug(f"No meeting condition during active meeting - tolerance: {self.frames_without_intersection}/{self.meeting_tolerance_frames}")
                
                # Chỉ reset consecutive_intersection_frames nếu vượt quá tolerance
                if self.frames_without_intersection > self.meeting_tolerance_frames:
                    logger.debug(f"Tolerance exceeded - resetting meeting counter after {self.consecutive_intersection_frames} frames")
                    self.consecutive_intersection_frames = 0
                # Ngược lại, giữ nguyên consecutive_intersection_frames để tránh reset do nhiễu
            else:
                # Khi meeting chưa active, reset ngay lập tức
                if self.consecutive_intersection_frames > 0:
                    logger.debug(f"Meeting condition lost after {self.consecutive_intersection_frames} frames (meeting not active)")
                self.consecutive_intersection_frames = 0
                self.frames_without_intersection = 0

    def _count_persons_in_area(self):
        """
        Đếm số người trong polygon - không cần track ID
        Return: List[Track] - danh sách người trong vùng
        """
        persons_in_area = []
        
        for track in self.tracked_objects:
            if track.class_name.lower() != "person":
                continue
            
            # Lấy điểm đáy giữa bbox
            bottom_center = get_box_center_bottom(track.detections[-1].bbox)
            
            # Kiểm tra trong polygon
            if self._meeting_polygon.contains(Point(bottom_center)):
                persons_in_area.append(track)
        
        return persons_in_area

    def _check_meeting_condition(self, persons_in_area):
        """
        Kiểm tra điều kiện meeting: bbox giao nhau HOẶC khoảng cách gần nhau
        Return: bool
        """
        if len(persons_in_area) < 2:
            return False
        
        # Tối ưu: chỉ cần tìm 1 cặp thỏa mãn điều kiện là đủ
        for i in range(len(persons_in_area)):
            for j in range(i + 1, len(persons_in_area)):
                person1 = persons_in_area[i]
                person2 = persons_in_area[j]
                
                # Điều kiện 1: Bbox giao nhau (logic cũ)
                if is_two_boxs_intersecting(
                    person1.detections[-1].bbox,
                    person2.detections[-1].bbox
                ):
                    logger.debug(f"Meeting condition: bbox intersection between track {person1.track_id} and {person2.track_id}")
                    return True
                
                # Điều kiện 2: Khoảng cách gần nhau (logic mới)
                if self._are_persons_close(person1, person2):
                    logger.debug(f"Meeting condition: close distance between track {person1.track_id} and {person2.track_id}")
                    return True
        
        return False

    def _are_persons_close(self, person1, person2):
        """
        Kiểm tra 2 người có đứng gần nhau không dựa vào khoảng cách
        """
        # Lấy tọa độ center bottom của 2 người
        center1 = get_box_center_bottom(person1.detections[-1].bbox)
        center2 = get_box_center_bottom(person2.detections[-1].bbox)
        
        # Tính khoảng cách Euclidean
        distance = math.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
        
        # So sánh với threshold
        is_close = distance <= self.meeting_distance_threshold
        
        if is_close:
            logger.debug(f"Distance: {distance:.1f} pixels <= {self.meeting_distance_threshold} (close)")
        
        return is_close

    def _process_meeting_state(self, persons_count, has_meeting_condition, current_time):
        """
        CORE LOGIC - State Machine cho Meeting Detection với tolerance
        """
        events = []
        
        # Điều kiện bắt đầu meeting: ≥2 người + đủ số frame meeting liên tục (30 frames)
        has_sufficient_meeting = self.consecutive_intersection_frames >= self.intersect_frame_threshold
        meeting_should_be_active = (persons_count >= self.min_persons_for_meeting and has_sufficient_meeting)
        
        if meeting_should_be_active:
            if not self.meeting_active:
                # Bắt đầu meeting mới
                self.meeting_active = True
                self.meeting_start_time = current_time
                self.frames_without_intersection = 0  # Reset tolerance counter
                logger.info(f"Meeting started with {persons_count} persons after {self.consecutive_intersection_frames} consecutive meeting frames")
            
            # Kiểm tra đã đủ 2 phút chưa (chỉ nếu chưa được xác nhận)
            if not self.meeting_confirmed:
                meeting_duration = current_time - self.meeting_start_time
                if meeting_duration >= self.min_meeting_time:
                    # Đủ 2 phút → SAFETY_MEETING (chỉ tạo 1 lần)
                    events.append(self._create_safety_meeting_event(meeting_duration, persons_count))
                    self.meeting_confirmed = True  # Đánh dấu đã xác nhận
                    logger.info(f"Meeting confirmed as SAFETY_MEETING - no more events for this session")
        
        else:
            # Không đủ điều kiện meeting
            if self.meeting_active:
                # Kiểm tra điều kiện ngắt meeting - chỉ ngắt nếu:
                # 1. Không đủ người trong area HOẶC
                # 2. Đã vượt quá tolerance frames (consecutive_intersection_frames đã bị reset)
                should_interrupt = (
                    persons_count < self.min_persons_for_meeting or 
                    self.consecutive_intersection_frames == 0
                )
                
                if should_interrupt:
                    # Meeting đang active nhưng bị interrupt thực sự
                    meeting_duration = current_time - self.meeting_start_time
                    
                    # Chỉ tạo NO_SAFETY_MEETING nếu chưa được xác nhận và chưa đủ thời gian
                    if not self.meeting_confirmed and meeting_duration < self.min_meeting_time:
                        # Chưa đủ 2 phút → NO_SAFETY_MEETING
                        events.append(self._create_violation_event(meeting_duration, persons_count))
                    
                    # Reset state
                    self._reset_meeting_state()
                else:
                    # Meeting vẫn active, chỉ đang trong tolerance period
                    logger.debug(f"Meeting still active - in tolerance period ({self.frames_without_intersection}/{self.meeting_tolerance_frames})")
        
        return events

    def _create_safety_meeting_event(self, duration, participants):
        """Tạo SAFETY_MEETING event"""
        current_time = time.time()
        
        # Tránh spam events (chỉ tạo event mỗi 5 giây)
        if current_time - self.last_event_time < 5:
            return None
        
        self.last_event_time = current_time
        
        # Tạo dummy detection cho event (vì không track individual IDs)
        event_detection = self._create_dummy_detection()
        event_detection.extra_information.update({
            "event_type": "SAFETY_MEETING",
            "meeting_duration": duration,
            "meeting_participants": participants
        })
        
        logger.info(f"✅ SAFETY_MEETING: Duration {duration:.1f}s, Participants: {participants}")
        
        return {
            'detection': event_detection,
            'confidence': 1.0,
            'type': "SAFETY_MEETING"
        }

    def _create_violation_event(self, duration, remaining_persons):
        """Tạo NO_SAFETY_MEETING event"""
        current_time = time.time()
        
        # Tránh spam events
        if current_time - self.last_event_time < 5:
            return None
        
        self.last_event_time = current_time
        
        event_detection = self._create_dummy_detection()
        event_detection.extra_information.update({
            "event_type": "NO_SAFETY_MEETING", 
            "meeting_duration": duration,
            "remaining_persons": remaining_persons
        })
        
        logger.warning(f"⚠️ NO_SAFETY_MEETING: Meeting interrupted after {duration:.1f}s")
        
        return {
            'detection': event_detection,
            'confidence': 1.0,
            'type': "NO_SAFETY_MEETING"
        }

    def _create_dummy_detection(self):
        """
        Tạo dummy detection object cho event
        Vì không track individual IDs nữa
        """
        dummy_bbox = [0, 0, 100, 100]  # Dummy bbox
        
        return Detection(
            msg={
                "xyxy": dummy_bbox,
                "confidence": 1.0,
                "class_id": 0,
                "class_name": "person",
                "track_id": -1,  # No specific track
                "detect_time": int(time.time())
            },
            frame_id=-1,
            cam_id=self.cam_id,
            video_url="",
            extra_information={}
        )

    def _reset_meeting_state(self):
        """Reset meeting state"""
        if self.meeting_active:
            logger.info("Meeting state reset")
        
        self.meeting_active = False
        self.meeting_start_time = None
        self.meeting_confirmed = False  # Reset cờ xác nhận khi meeting kết thúc
        self.frames_without_intersection = 0
        # Không reset consecutive_intersection_frames ở đây để có thể tiếp tục meeting mới

    def _format_output(self, events, persons_in_area, current_time):
        """Format output tương thích với main.py"""
        # Filter None events
        valid_events = [event for event in events if event is not None]
        
        event_detections = [event['detection'] for event in valid_events]
        event_confs = [event['confidence'] for event in valid_events] 
        event_types = [event['type'] for event in valid_events]
        
        # Extra info cho visualization - thêm thông tin về meeting condition và tolerance
        extra_info = {
            "polygon": self.polygon,
            "meeting_active": self.meeting_active,
            "persons_in_area": len(persons_in_area),
            "meeting_duration": (
                current_time - self.meeting_start_time 
                if self.meeting_active and self.meeting_start_time 
                else 0
            ),
            "meeting_count_frames": self.consecutive_intersection_frames,
            "meeting_count_threshold": self.intersect_frame_threshold,
            "intersect_frame_count": self.consecutive_intersection_frames,
            "intersect_threshold": self.intersect_frame_threshold,
            "tolerance_frames": self.frames_without_intersection,
            "tolerance_threshold": self.meeting_tolerance_frames,
            "distance_threshold": self.meeting_distance_threshold,
            "entry_candidates": len(persons_in_area),
            "exit_candidates": 0
        }
        
        return event_detections, event_confs, event_types, extra_info