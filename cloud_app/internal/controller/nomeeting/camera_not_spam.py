import supervision as sv
from shapely.geometry import Point, Polygon
import time
import math
import uuid
from loguru import logger
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.nomeeting.track import Track
from cloud_app.internal.controller.nomeeting.detection import Detection
from cloud_app.internal.pkg.box import get_box_center_bottom, is_two_boxs_intersecting
from cloud_app.internal.pkg.geometry import is_point_inside_polygon

class Camera(BaseCamera):
    """
    Multi-Meeting Detection Algorithm
    Supports detection of multiple concurrent meetings
    """
    
    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        
        # Configuration
        self.polygon = config.get("polygon", [(1205, 751), (1478, 693), (1630, 751), (1397, 869), (1198, 756)])
        self.min_meeting_time = config.get("min_meeting_time", 120)  # 2 minutes
        self.min_persons_for_meeting = 2
        
        # Thêm configuration cho số frame giao nhau liên tục cần thiết để kích hoạt meeting
        self.intersect_frame_threshold = config.get("intersect_threshold", 80)  # 30 frames default
        
        # Thêm tolerance buffer để tránh violation do nhiễu khi meeting đã active
        self.meeting_tolerance_frames = config.get("meeting_tolerance", 30)  # 30 frames tolerance
        
        # Thêm khoảng cách tối đa để xác định người đang họp (pixels)
        self.meeting_distance_threshold = config.get("meeting_distance", 100)  # 100 pixels default
        
        # Thêm thời gian cooldown giữa các events (tránh spam) - 15 phút mặc định
        self.event_cooldown_time = config.get("event_cooldown", 900)  # 15 minutes
        
        # Multi-Meeting Support: lưu trữ thông tin về nhiều cuộc họp
        self.active_meetings = {}  # Dict[meeting_id: MeetingState]
        
        # Anti-spam mechanism: theo dõi session đã phát event
        self.meeting_sessions_with_events = {}  # Dict[session_id: last_event_time]
        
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
        THUẬT TOÁN CHÍNH - Multi-Meeting Detection
        """
        current_time = time.time()
        events = []
        
        # Step 1: Đếm số người trong polygon
        persons_in_area = self._count_persons_in_area()
        
        # Step 2: Phân cụm người thành các nhóm họp (clustering)
        meeting_clusters = self._cluster_people_into_meetings(persons_in_area)
        
        # Step 3: Cập nhật trạng thái từng cuộc họp
        updated_meetings = {}
        
        # Đầu tiên, xử lý các meeting hiện có
        for cluster_id, persons in meeting_clusters.items():
            # Kiểm tra nếu cluster này map với một cuộc họp đang active
            matched_meeting_id = self._find_matching_meeting(persons)
            
            if matched_meeting_id:
                # Cập nhật meeting hiện có
                meeting_state = self.active_meetings[matched_meeting_id]
                meeting_state['persons'] = persons
                meeting_state['last_seen'] = current_time
                meeting_state['frames_without_intersection'] = 0  # Reset tolerance counter
                
                # Kiểm tra đủ thời gian chưa
                if not meeting_state['meeting_confirmed']:
                    meeting_duration = current_time - meeting_state['start_time']
                    if meeting_duration >= self.min_meeting_time:
                        # Đủ thời gian -> tạo SAFETY_MEETING event nếu không trong cooldown
                        session_id = meeting_state['session_id']
                        last_event_time = self.meeting_sessions_with_events.get(session_id, 0)
                        
                        # Chỉ tạo event mới nếu đã hết cooldown period
                        if current_time - last_event_time > self.event_cooldown_time:
                            event = self._create_safety_meeting_event(
                                meeting_duration, 
                                len(persons),
                                meeting_state['session_id']
                            )
                            if event:
                                events.append(event)
                                meeting_state['meeting_confirmed'] = True
                                # Cập nhật thời gian event cuối cùng
                                self.meeting_sessions_with_events[session_id] = current_time
                
                updated_meetings[matched_meeting_id] = meeting_state
                
            else:
                # Meeting mới - nếu đủ người
                if len(persons) >= self.min_persons_for_meeting:
                    meeting_id = f"meeting_{uuid.uuid4().hex[:8]}"
                    session_id = f"session_{uuid.uuid4().hex[:8]}"
                    
                    updated_meetings[meeting_id] = {
                        'start_time': current_time,
                        'persons': persons,
                        'meeting_confirmed': False,
                        'frames_without_intersection': 0,
                        'last_seen': current_time,
                        'session_id': session_id
                    }
                    
                    logger.info(f"New meeting cluster started: {meeting_id} with {len(persons)} persons")
        
        # Step 4: Kiểm tra meetings không còn active nữa
        for meeting_id, state in self.active_meetings.items():
            if meeting_id not in updated_meetings:
                # Meeting không còn match với cluster nào
                state['frames_without_intersection'] += 1
                
                # Nếu vượt quá tolerance -> kết thúc meeting
                if state['frames_without_intersection'] > self.meeting_tolerance_frames:
                    meeting_duration = state['last_seen'] - state['start_time']
                    
                    # Tạo NO_SAFETY_MEETING nếu chưa được confirm và chưa đủ thời gian
                    if not state['meeting_confirmed'] and meeting_duration < self.min_meeting_time:
                        event = self._create_violation_event(
                            meeting_duration, 
                            len(state['persons']),
                            state['session_id']
                        )
                        if event:
                            events.append(event)
                    
                    logger.info(f"Meeting ended: {meeting_id}, duration: {meeting_duration:.1f}s, confirmed: {state['meeting_confirmed']}")
                else:
                    # Vẫn trong tolerance period -> giữ lại
                    updated_meetings[meeting_id] = state
        
        # Cập nhật trạng thái meetings
        self.active_meetings = updated_meetings
        
        # Step 5: Format output
        return self._format_output(events, persons_in_area, meeting_clusters, current_time)
    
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
    
    def _cluster_people_into_meetings(self, persons_in_area):
        """
        Phân nhóm người thành các nhóm họp dựa trên khoảng cách
        Return: Dict[cluster_id: List[Person]]
        """
        if not persons_in_area:
            return {}
        
        # Khởi tạo các cluster
        clusters = {}
        next_cluster_id = 0
        
        # Bắt đầu với mỗi người là 1 cluster
        person_to_cluster = {}
        
        # Tìm các cặp người đứng gần nhau
        for i in range(len(persons_in_area)):
            for j in range(i + 1, len(persons_in_area)):
                person1 = persons_in_area[i]
                person2 = persons_in_area[j]
                
                # Kiểm tra điều kiện meeting (intersection hoặc khoảng cách)
                is_meeting = False
                
                # Điều kiện 1: Bbox giao nhau
                if is_two_boxs_intersecting(
                    person1.detections[-1].bbox,
                    person2.detections[-1].bbox
                ):
                    is_meeting = True
                
                # Điều kiện 2: Khoảng cách gần nhau
                if not is_meeting and self._are_persons_close(person1, person2):
                    is_meeting = True
                
                if is_meeting:
                    # Nếu cả hai người đã thuộc cluster
                    if person1 in person_to_cluster and person2 in person_to_cluster:
                        # Merge clusters nếu khác nhau
                        cluster1 = person_to_cluster[person1]
                        cluster2 = person_to_cluster[person2]
                        
                        if cluster1 != cluster2:
                            # Merge cluster2 vào cluster1
                            for p in clusters[cluster2]:
                                person_to_cluster[p] = cluster1
                            
                            clusters[cluster1].extend(clusters[cluster2])
                            del clusters[cluster2]
                    
                    # Nếu chỉ person1 thuộc cluster
                    elif person1 in person_to_cluster:
                        cluster_id = person_to_cluster[person1]
                        clusters[cluster_id].append(person2)
                        person_to_cluster[person2] = cluster_id
                    
                    # Nếu chỉ person2 thuộc cluster
                    elif person2 in person_to_cluster:
                        cluster_id = person_to_cluster[person2]
                        clusters[cluster_id].append(person1)
                        person_to_cluster[person1] = cluster_id
                    
                    # Nếu cả hai người chưa thuộc cluster nào
                    else:
                        # Tạo cluster mới
                        cluster_id = f"cluster_{next_cluster_id}"
                        next_cluster_id += 1
                        
                        clusters[cluster_id] = [person1, person2]
                        person_to_cluster[person1] = cluster_id
                        person_to_cluster[person2] = cluster_id
        
        # Xử lý những người không được gom vào cluster nào
        for person in persons_in_area:
            if person not in person_to_cluster:
                # Người này đang đứng một mình (không họp)
                # Không tạo cluster mới vì meeting cần ít nhất 2 người
                pass
        
        # Chỉ giữ lại các cluster có ≥ 2 người
        final_clusters = {cid: persons for cid, persons in clusters.items() 
                        if len(persons) >= self.min_persons_for_meeting}
        
        return final_clusters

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
        
        return is_close
    
    def _find_matching_meeting(self, persons):
        """
        Tìm meeting hiện có mà match với cluster mới
        Dựa vào sự chồng lấp giữa các track IDs
        """
        for meeting_id, state in self.active_meetings.items():
            existing_persons = state['persons']
            
            # Tính tỷ lệ overlap giữa 2 tập người
            existing_ids = set(p.track_id for p in existing_persons)
            current_ids = set(p.track_id for p in persons)
            
            # Tính intersection và union của 2 tập
            intersection = len(existing_ids.intersection(current_ids))
            union = len(existing_ids.union(current_ids))
            
            if union > 0 and intersection / union >= 0.5:  # 50% overlap threshold
                return meeting_id
        
        return None

    def _create_safety_meeting_event(self, duration, participants, session_id):
        """Tạo SAFETY_MEETING event"""
        # Tạo dummy detection cho event (vì không track individual IDs)
        event_detection = self._create_dummy_detection()
        event_detection.extra_information.update({
            "event_type": "SAFETY_MEETING",
            "meeting_duration": duration,
            "meeting_participants": participants,
            "meeting_session_id": session_id
        })
        
        logger.info(f"✅ SAFETY_MEETING: Session {session_id}, Duration {duration:.1f}s, Participants: {participants}")
        
        return {
            'detection': event_detection,
            'confidence': 1.0,
            'type': "SAFETY_MEETING"
        }

    def _create_violation_event(self, duration, remaining_persons, session_id):
        """Tạo NO_SAFETY_MEETING event"""
        event_detection = self._create_dummy_detection()
        event_detection.extra_information.update({
            "event_type": "NO_SAFETY_MEETING", 
            "meeting_duration": duration,
            "remaining_persons": remaining_persons,
            "meeting_session_id": session_id
        })
        
        logger.warning(f"⚠️ NO_SAFETY_MEETING: Session {session_id}, Meeting interrupted after {duration:.1f}s")
        
        return {
            'detection': event_detection,
            'confidence': 1.0,
            'type': "NO_SAFETY_MEETING"
        }

    def _create_dummy_detection(self):
        """
        Tạo dummy detection object cho event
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

    def _format_output(self, events, persons_in_area, meeting_clusters, current_time):
        """Format output tương thích với main.py"""
        # Filter None events
        valid_events = [event for event in events if event is not None]
        
        event_detections = [event['detection'] for event in valid_events]
        event_confs = [event['confidence'] for event in valid_events] 
        event_types = [event['type'] for event in valid_events]
        
        # Extra info cho visualization
        active_meetings_data = []
        for meeting_id, state in self.active_meetings.items():
            meeting_duration = current_time - state['start_time'] if state['start_time'] else 0
            active_meetings_data.append({
                "meeting_id": meeting_id,
                "participants": len(state['persons']),
                "duration": meeting_duration,
                "confirmed": state['meeting_confirmed']
            })
        
        extra_info = {
            "polygon": self.polygon,
            "active_meetings_count": len(self.active_meetings),
            "active_meetings": active_meetings_data,
            "persons_in_area": len(persons_in_area),
            "meeting_clusters": len(meeting_clusters),
            "distance_threshold": self.meeting_distance_threshold,
            "entry_candidates": len(persons_in_area),
            "exit_candidates": 0
        }
        
        return event_detections, event_confs, event_types, extra_info