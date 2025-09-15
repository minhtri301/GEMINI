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
from cloud_app.common.config import cfg

class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)

        self.polygon = config.get("polygon", [(1205, 751), (1478, 693), (1630, 751), (1397, 869), (1198, 756)])
        self.min_meeting_time = config.get("min_meeting_time", 120) 
        self.min_persons_for_meeting = 2
        self.intersect_frame_threshold = config.get("intersect_threshold", 50)  
        self.meeting_tolerance_frames = config.get("meeting_tolerance",60) 
        self.meeting_distance_threshold = config.get("meeting_distance", 100)  
        self.active_meetings = {} 
        self._meeting_polygon = Polygon(self.polygon)
        self.track_id_history_length = config.get("track_history_length", 10)  # Keep last 10 frames
        self.core_participant_threshold = config.get("core_threshold", 0.6)   # 60% appearance = core
        self.matching_score_threshold = config.get("matching_threshold", 0.3) # Minimum score to match
        self.consecutive_cluster_frames = 0  # Đếm số frame liên tiếp có cluster
        self.frames_without_cluster = 0     # Đếm frame không có cluster (cho tolerance)
        
    def update_tracks(
        self,
        detections: list[Detection],
        frame_id: int,
        TrackType=Track,
        DetectionType=Detection,
        video_url: str = None,
        frame=None,  
        testing=False,
    ):
        return super().update_tracks(
            detections=detections,
            frame_id=frame_id,
            video_url=video_url,
            TrackType=TrackType,
            DetectionType=DetectionType,
            frame=frame,
            testing=testing,
        )

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        current_time = time.time()
        event_detections = []
        event_confs = []
        
        persons_in_area = self._count_persons_in_area()
        meeting_clusters = self._cluster_people_into_meetings(persons_in_area)
        
        # THÊM CONSECUTIVE FRAME LOGIC VÀO CLUSTER ALGORITHM
        # Cập nhật bộ đếm frame cluster liên tục với tolerance
        self._update_cluster_counter_with_tolerance(bool(meeting_clusters))
        
        # Chỉ cho phép tạo meeting mới nếu đã đủ số frame cluster liên tục
        has_sufficient_cluster_frames = self.consecutive_cluster_frames >= self.intersect_frame_threshold
        
        updated_meetings = {}
        
        # Xử lý các cluster hiện tại (CHỈ khi đã đủ frame)
        if has_sufficient_cluster_frames:
            for cluster_id, persons in meeting_clusters.items():
                matched_meeting_id = self._find_matching_meeting_enhanced(persons)
                
                if matched_meeting_id:
                    # Cập nhật meeting có sẵn
                    meeting_state = self.active_meetings[matched_meeting_id]
                    meeting_state['persons'] = persons
                    meeting_state['last_seen'] = current_time
                    meeting_state['frames_without_intersection'] = 0  
                    
                    # Update track_id history for this meeting
                    current_track_ids = [p.track_id for p in persons]
                    self._update_track_id_history(meeting_state, current_track_ids)
                    
                    if not meeting_state['meeting_confirmed']:
                        meeting_duration = current_time - meeting_state['start_time']
                        if meeting_duration >= self.min_meeting_time:
                            # Create SAFETY_MEETING event immediately (no cooldown)
                            event_detection, event_conf = self._create_safety_meeting_event(
                                meeting_duration, 
                                len(persons),
                                meeting_state['session_id'],
                                current_track_ids
                            )
                            if event_detection:
                                event_detections.append([event_detection])
                                event_confs.append(event_conf)
                                meeting_state['meeting_confirmed'] = True
                    
                    updated_meetings[matched_meeting_id] = meeting_state
                    
                else:
                    # Tạo meeting mới CHỈ KHI đã đủ số frame cluster liên tục
                    if len(persons) >= self.min_persons_for_meeting:
                        meeting_id = f"meeting_{uuid.uuid4().hex[:8]}"
                        session_id = f"session_{uuid.uuid4().hex[:8]}"
                        current_track_ids = [p.track_id for p in persons]
                        
                        updated_meetings[meeting_id] = {
                            'start_time': current_time,
                            'persons': persons,
                            'meeting_confirmed': False,
                            'frames_without_intersection': 0,
                            'last_seen': current_time,
                            'session_id': session_id,
                            'track_id_history': [current_track_ids],  # Track ID history
                            'core_participants': set(current_track_ids)  # Core members of this meeting
                        }
                        
                        logger.info(f"✅ New meeting cluster started AFTER {self.consecutive_cluster_frames} consecutive frames: {meeting_id} with {len(persons)} persons, track_ids: {current_track_ids}")
        
        # Xử lý các meeting không còn cluster (tolerance logic)
        for meeting_id, state in self.active_meetings.items():
            if meeting_id not in updated_meetings:
                state['frames_without_intersection'] += 1
                
                if state['frames_without_intersection'] > self.meeting_tolerance_frames:
                    meeting_duration = state['last_seen'] - state['start_time']
                    
                    if not state['meeting_confirmed'] and meeting_duration < self.min_meeting_time:
                        final_track_ids = [p.track_id for p in state['persons']]
                        event_detection, event_conf = self._create_violation_event(
                            meeting_duration, 
                            len(state['persons']),
                            state['session_id'],
                            final_track_ids
                        )
                        if event_detection:
                            event_detections.append([event_detection])
                            event_confs.append(event_conf)
                    
                    logger.info(f"Meeting ended: {meeting_id}, duration: {meeting_duration:.1f}s, confirmed: {state['meeting_confirmed']}")
                else:
                    updated_meetings[meeting_id] = state
        
        self.active_meetings = updated_meetings
        
        # Thêm thông tin cluster frames vào extra_info để debug
        extra_info = {
            "polygon": self.polygon,
            "active_meetings": len(self.active_meetings),
            "persons_in_area": len(persons_in_area),
            "meeting_clusters": len(meeting_clusters),
            "consecutive_cluster_frames": self.consecutive_cluster_frames,
            "cluster_frame_threshold": self.intersect_frame_threshold,
            "has_sufficient_frames": has_sufficient_cluster_frames,
            "frames_without_cluster": self.frames_without_cluster,
            "tolerance_threshold": self.meeting_tolerance_frames
        }
        
        return event_detections, event_confs, extra_info
    
    def _count_persons_in_area(self):
        """
        Count people in polygon
        Returns: List[Track] - list of people in area
        """
        persons_in_area = []
        
        for track in self.tracked_objects:
            if (
                track.track_id in self.ignore_track_ids
                or track.detections[-1].confidence < 0.5
            ):
                continue
                
            if track.class_name.lower() != "person":
                continue
            
            bottom_center = get_box_center_bottom(track.detections[-1].bbox)
            
            if self._meeting_polygon.contains(Point(bottom_center)):
                persons_in_area.append(track)
        
        return persons_in_area
    
    def _cluster_people_into_meetings(self, persons_in_area):
        """
        Group people into meeting clusters based on distance or intersection
        Returns: Dict[cluster_id: List[Person]]
        """
        if not persons_in_area:
            return {}
        
        clusters = {}
        next_cluster_id = 0
        person_to_cluster = {}
        
        for i in range(len(persons_in_area)):
            for j in range(i + 1, len(persons_in_area)):
                person1 = persons_in_area[i]
                person2 = persons_in_area[j]
                
                is_meeting = False
                
                if is_two_boxs_intersecting(
                    person1.detections[-1].bbox,
                    person2.detections[-1].bbox
                ):
                    is_meeting = True
                
                if not is_meeting and self._are_persons_close(person1, person2):
                    is_meeting = True
                
                if is_meeting:
                    if person1 in person_to_cluster and person2 in person_to_cluster:
                        cluster1 = person_to_cluster[person1]
                        cluster2 = person_to_cluster[person2]
                        
                        if cluster1 != cluster2:
                            for p in clusters[cluster2]:
                                person_to_cluster[p] = cluster1
                            
                            clusters[cluster1].extend(clusters[cluster2])
                            del clusters[cluster2]
                    
                    elif person1 in person_to_cluster:
                        cluster_id = person_to_cluster[person1]
                        clusters[cluster_id].append(person2)
                        person_to_cluster[person2] = cluster_id
                    
                    elif person2 in person_to_cluster:
                        cluster_id = person_to_cluster[person2]
                        clusters[cluster_id].append(person1)
                        person_to_cluster[person1] = cluster_id
                    
                    else:
                        cluster_id = f"cluster_{next_cluster_id}"
                        next_cluster_id += 1
                        
                        clusters[cluster_id] = [person1, person2]
                        person_to_cluster[person1] = cluster_id
                        person_to_cluster[person2] = cluster_id
        
        final_clusters = {cid: persons for cid, persons in clusters.items() 
                        if len(persons) >= self.min_persons_for_meeting}
        
        return final_clusters

    def _update_cluster_counter_with_tolerance(self, has_current_cluster: bool) -> None:
        """
        Cập nhật bộ đếm frame cluster liên tục với tolerance buffer
        Tương tự logic camera4.py nhưng áp dụng cho cluster detection
        """
        if has_current_cluster:
            # Nếu frame hiện tại có cluster condition
            self.consecutive_cluster_frames += 1
            self.frames_without_cluster = 0  # Reset counter không cluster
            logger.debug(f"Cluster detected - consecutive frames: {self.consecutive_cluster_frames}/{self.intersect_frame_threshold}")
        else:
            # Nếu không có cluster condition
            if self.active_meetings:
                # Khi có meeting đang active, sử dụng tolerance buffer
                self.frames_without_cluster += 1
                logger.debug(f"No cluster during active meetings - tolerance: {self.frames_without_cluster}/{self.meeting_tolerance_frames}")
                
                # Chỉ reset consecutive_cluster_frames nếu vượt quá tolerance
                if self.frames_without_cluster > self.meeting_tolerance_frames:
                    logger.debug(f"Tolerance exceeded - resetting cluster counter after {self.consecutive_cluster_frames} frames")
                    self.consecutive_cluster_frames = 0
                # Ngược lại, giữ nguyên consecutive_cluster_frames để tránh reset do nhiễu
            else:
                # Khi không có meeting active, reset ngay lập tức
                if self.consecutive_cluster_frames > 0:
                    logger.debug(f"Cluster condition lost after {self.consecutive_cluster_frames} frames (no active meetings)")
                self.consecutive_cluster_frames = 0
                self.frames_without_cluster = 0

    def _are_persons_close(self, person1, person2):
        """
        Check if 2 people are standing close to each other based on distance
        """
        center1 = get_box_center_bottom(person1.detections[-1].bbox)
        center2 = get_box_center_bottom(person2.detections[-1].bbox)
        
        distance = math.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
        
        return distance <= self.meeting_distance_threshold
    
    def _find_matching_meeting_enhanced(self, persons):
        """
        Enhanced meeting matching using track_id history and core participants
        """
        current_track_ids = set(p.track_id for p in persons)
        best_match = None
        best_score = 0
        
        for meeting_id, state in self.active_meetings.items():
            # Score 1: Overlap with core participants (weighted higher)
            core_overlap = len(current_track_ids.intersection(state['core_participants']))
            core_score = core_overlap / len(state['core_participants']) if state['core_participants'] else 0
            
            # Score 2: Historical track_id consistency
            history_score = self._calculate_history_score(current_track_ids, state['track_id_history'])
            
            # Score 3: Current overlap with last seen persons
            if state['persons']:
                existing_ids = set(p.track_id for p in state['persons'])
                current_overlap = len(current_track_ids.intersection(existing_ids))
                current_score = current_overlap / len(existing_ids) if existing_ids else 0
            else:
                current_score = 0
            
            # Combined weighted score
            total_score = (
                0.5 * core_score +           # 50% weight on core participants
                0.3 * history_score +        # 30% weight on history consistency  
                0.2 * current_score          # 20% weight on current overlap
            )
            
            # Must have at least 1 common track_id and minimum score
            if current_overlap > 0 and total_score > self.matching_score_threshold and total_score > best_score:
                best_score = total_score
                best_match = meeting_id
        
        return best_match
    
    def _calculate_history_score(self, current_track_ids, track_history):
        """
        Calculate how well current track_ids fit with historical patterns
        """
        if not track_history:
            return 0
        
        # Check consistency across recent history
        total_score = 0
        weight = 1.0
        
        for historical_ids in reversed(track_history[-5:]):  # Check last 5 frames
            historical_set = set(historical_ids)
            overlap = len(current_track_ids.intersection(historical_set))
            
            if historical_set:
                frame_score = overlap / len(historical_set)
                total_score += frame_score * weight
                weight *= 0.8  # Decrease weight for older frames
        
        return total_score / len(track_history[-5:]) if track_history else 0
    
    def _update_track_id_history(self, meeting_state, current_track_ids):
        """
        Update track_id history for a meeting and maintain core participants
        """
        # Add current track_ids to history
        meeting_state['track_id_history'].append(current_track_ids)
        
        # Keep only recent history
        if len(meeting_state['track_id_history']) > self.track_id_history_length:
            meeting_state['track_id_history'] = meeting_state['track_id_history'][-self.track_id_history_length:]
        
        # Update core participants (people who appear frequently)
        all_recent_ids = []
        for ids in meeting_state['track_id_history'][-5:]:  # Last 5 frames
            all_recent_ids.extend(ids)
        
        # Count frequency of each track_id
        id_counts = {}
        for track_id in all_recent_ids:
            id_counts[track_id] = id_counts.get(track_id, 0) + 1
        
        # Core participants = those who appear in >60% of recent frames
        min_appearances = len(meeting_state['track_id_history'][-5:]) * self.core_participant_threshold
        meeting_state['core_participants'] = {
            track_id for track_id, count in id_counts.items() 
            if count >= min_appearances
        }

    def _create_safety_meeting_event(self, duration, participants, session_id, track_ids):
        """Create SAFETY_MEETING event with track_id information"""
        event_detection = self._create_dummy_detection()
        event_detection.extra_information.update({
            "event_type": "SAFETY_MEETING",
            "meeting_duration": duration,
            "meeting_participants": participants,
            "meeting_session_id": session_id,
            "participant_track_ids": track_ids
        })
        
        event_conf = min(0.9, 0.5 + (duration / self.min_meeting_time) * 0.4)
        
        logger.info(f"✅ Safety Meeting Event: Duration: {duration:.1f}s, Participants: {participants}, Track IDs: {track_ids}, Session: {session_id}, Confidence: {event_conf:.2f}")
        
        return event_detection, event_conf

    def _create_violation_event(self, duration, remaining_persons, session_id, track_ids):
        """Create NO_SAFETY_MEETING event with track_id information"""
        event_detection = self._create_dummy_detection()
        event_detection.extra_information.update({
            "event_type": "NO_SAFETY_MEETING", 
            "meeting_duration": duration,
            "remaining_persons": remaining_persons,
            "meeting_session_id": session_id,
            "participant_track_ids": track_ids
        })
        
        event_conf = min(0.9, 0.6 + (duration / self.min_meeting_time) * 0.3)
        
        logger.warning(f"⚠️ No Safety Meeting Violation: Duration: {duration:.1f}s, Track IDs: {track_ids}, Session: {session_id}, Confidence: {event_conf:.2f}")
        
        return event_detection, event_conf

    def _create_dummy_detection(self):
        """
        Create dummy detection object for event
        """
        dummy_bbox = [0, 0, 100, 100]
        
        return Detection(
            msg={
                "xyxy": dummy_bbox,
                "confidence": 1.0,
                "class_id": 0,
                "class_name": "person",
                "track_id": -1,
                "detect_time": int(time.time())
            },
            frame_id=-1,
            cam_id=self.cam_id,
            video_url="",
            extra_information={}
        )