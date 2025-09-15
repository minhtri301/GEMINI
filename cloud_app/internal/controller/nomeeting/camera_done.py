import supervision as sv
from shapely.geometry import Point, Polygon
import time
import math
import uuid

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
        self.active_meetings = {} 
        self.consecutive_cluster_frames = 0 
        self.frames_without_cluster = 0    
        self.cluster_counters = {}  
        self.cluster_tolerance_counters = {}  
        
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

    def find_matching_cluster_key(self, current_ids, old_counters, overlap_threshold=0.8):
        for old_ids in old_counters:
            overlap = len(current_ids & old_ids) / max(len(current_ids), len(old_ids))
            if overlap >= overlap_threshold:
                return old_ids
        return None

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        current_time = time.time()
        event_detections = []
        event_conf = []
        
        persons_in_area = self._count_persons_in_area()
        meeting_clusters = self._cluster_people_into_meetings(persons_in_area)
        
        new_counters = {}
        new_tolerance = {}
        for cluster_id, persons in meeting_clusters.items():
            track_ids = frozenset(p.track_id for p in persons)
            match_key = self.find_matching_cluster_key(track_ids, self.cluster_counters)
            if match_key:
                prev = self.cluster_counters[match_key]
                new_counters[track_ids] = prev + 1
                new_tolerance[track_ids] = 0
            else:
                new_counters[track_ids] = 1
                new_tolerance[track_ids] = 0
        for old_ids in self.cluster_counters:
            if old_ids not in new_counters:
                prev_tol = self.cluster_tolerance_counters.get(old_ids, 0) + 1
                if prev_tol <= self.config.get("cluster_tolerance_max", 50):
                    new_counters[old_ids] = self.cluster_counters[old_ids]
                    new_tolerance[old_ids] = prev_tol
        self.cluster_counters = new_counters
        self.cluster_tolerance_counters = new_tolerance
        updated_meetings = {}
        
        for cluster_id, persons in meeting_clusters.items():
            track_ids = frozenset(p.track_id for p in persons)
            if len(persons) < self.config.get("min_persons_for_meeting", 2):
                continue
            matched_meeting_id = self._find_matching_meeting_enhanced(persons)
            if matched_meeting_id:
                meeting_state = self.active_meetings[matched_meeting_id]
                meeting_state['persons'] = persons
                meeting_state['last_seen'] = current_time
                meeting_state['frames_without_intersection'] = 0  
                current_track_ids = [p.track_id for p in persons]
                self._update_track_id_history(meeting_state, current_track_ids)
                if not meeting_state['meeting_confirmed']:
                    meeting_duration = current_time - meeting_state['start_time']
                    if meeting_duration >= self.config.get("min_meeting_time", 110):
                        event_detection, event_conf_score = self._create_safety_meeting_event(
                            meeting_duration, 
                            len(persons),
                            meeting_state['session_id'],
                            current_track_ids
                        )
                        if event_detection:
                            event_detections.append(event_detection)
                            event_conf.append(event_conf_score)
                            meeting_state['meeting_confirmed'] = True
                updated_meetings[matched_meeting_id] = meeting_state
            else:
                if self.cluster_counters.get(track_ids, 0) >= self.config.get("intersect_threshold", 120):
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
                        'track_id_history': [current_track_ids],  
                        'core_participants': set(current_track_ids)  
                    }
        for meeting_id, state in self.active_meetings.items():
            if meeting_id not in updated_meetings:
                state['frames_without_intersection'] += 1
                if state['frames_without_intersection'] > self.config.get("meeting_tolerance", 60):
                    meeting_duration = state['last_seen'] - state['start_time']
                    if not state['meeting_confirmed'] and meeting_duration < self.config.get("min_meeting_time", 110):
                        final_track_ids = [p.track_id for p in state['persons']]
                        event_detection, event_conf_score = self._create_violation_event(
                            meeting_duration, 
                            len(state['persons']),
                            state['session_id'],
                            final_track_ids
                        )
                        if event_detection:
                            event_detections.append(event_detection)
                            event_conf.append(event_conf_score)
                else:
                    updated_meetings[meeting_id] = state
        self.active_meetings = updated_meetings
        return event_detections, event_conf, frame

    def _count_persons_in_area(self):
        persons_in_area = []
        confidence_threshold = self.config.get("confidence_threshold", 0.6)  
        
        for track in self.tracked_objects:
            if (
                track.track_id in self.ignore_track_ids
                or track.detections[-1].confidence < confidence_threshold  
            ):
                continue
            if track.class_name.lower() != "person":
                continue
            persons_in_area.append(track)
        return persons_in_area
    
    def _cluster_people_into_meetings(self, persons_in_area):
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
                        if len(persons) >= self.config.get("min_persons_for_meeting", 2)}
        
        return final_clusters

    def _update_cluster_counter_with_tolerance(self, has_current_cluster: bool) -> None:
        if has_current_cluster:
            self.consecutive_cluster_frames += 1
            self.frames_without_cluster = 0
        else:
            if self.active_meetings:
                self.frames_without_cluster += 1
                
                if self.frames_without_cluster > self.config.get("meeting_tolerance", 60):
                    self.consecutive_cluster_frames = 0
            else:
                self.consecutive_cluster_frames = 0
                self.frames_without_cluster = 0

    def _are_persons_close(self, person1, person2):
        center1 = get_box_center_bottom(person1.detections[-1].bbox)
        center2 = get_box_center_bottom(person2.detections[-1].bbox)
        
        distance = math.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
        
        return distance <= self.config.get("meeting_distance", 70)
    
    def _find_matching_meeting_enhanced(self, persons):
        current_track_ids = set(p.track_id for p in persons)
        best_match = None
        best_score = 0
        
        for meeting_id, state in self.active_meetings.items():
            core_overlap = len(current_track_ids.intersection(state['core_participants']))
            core_score = core_overlap / len(state['core_participants']) if state['core_participants'] else 0
            
            history_score = self._calculate_history_score(current_track_ids, state['track_id_history'])
            
            if state['persons']:
                existing_ids = set(p.track_id for p in state['persons'])
                current_overlap = len(current_track_ids.intersection(existing_ids))
                current_score = current_overlap / len(existing_ids) if existing_ids else 0
            else:
                current_score = 0
            
            total_score = (
                0.5 * core_score +           
                0.3 * history_score +        
                0.2 * current_score         
            )
            
            if current_overlap > 0 and total_score > self.config.get("matching_threshold", 0.3) and total_score > best_score:
                best_score = total_score
                best_match = meeting_id
        
        return best_match
    
    def _calculate_history_score(self, current_track_ids, track_history):
        if not track_history:
            return 0
        total_score = 0
        weight = 1.0
        
        for historical_ids in reversed(track_history[-5:]): 
            historical_set = set(historical_ids)
            overlap = len(current_track_ids.intersection(historical_set))
            
            if historical_set:
                frame_score = overlap / len(historical_set)
                total_score += frame_score * weight
                weight *= 0.8 
        
        return total_score / len(track_history[-5:]) if track_history else 0
    
    def _update_track_id_history(self, meeting_state, current_track_ids):
        meeting_state['track_id_history'].append(current_track_ids)
        
        if len(meeting_state['track_id_history']) > self.config.get("track_history_length", 10):
            meeting_state['track_id_history'] = meeting_state['track_id_history'][-self.config.get("track_history_length", 10):]
        
        all_recent_ids = []
        for ids in meeting_state['track_id_history'][-5:]:  # Last 5 frames
            all_recent_ids.extend(ids)
        
        id_counts = {}
        for track_id in all_recent_ids:
            id_counts[track_id] = id_counts.get(track_id, 0) + 1
        
        min_appearances = len(meeting_state['track_id_history'][-5:]) * self.config.get("core_threshold", 0.6)
        meeting_state['core_participants'] = {
            track_id for track_id, count in id_counts.items() 
            if count >= min_appearances
        }

    def _create_safety_meeting_event(self, duration, participants, session_id, track_ids):
        event_detection = self._create_dummy_detection()
        event_detection.extra_information.update({
            "event_type": "SAFETY_MEETING",
            "meeting_duration": duration,
            "meeting_participants": participants,
            "meeting_session_id": session_id,
            "participant_track_ids": track_ids
        })
        
        event_conf = min(0.9, 0.5 + (duration / self.config.get("min_meeting_time", 110)) * 0.4)
        return event_detection, event_conf

    def _create_violation_event(self, duration, remaining_persons, session_id, track_ids):
        event_detection = self._create_dummy_detection()
        event_detection.extra_information.update({
            "event_type": "NO_SAFETY_MEETING", 
            "meeting_duration": duration,
            "remaining_persons": remaining_persons,
            "meeting_session_id": session_id,
            "participant_track_ids": track_ids
        })
        
        event_conf = min(0.9, 0.6 + (duration / self.config.get("min_meeting_time", 110)) * 0.3)
        return event_detection, event_conf

    def _create_dummy_detection(self):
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