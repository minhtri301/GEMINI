import supervision as sv
from shapely.geometry import Point, Polygon
import time
import math
import uuid
from cloud_app.internal.pkg.box import iou
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.nomeeting.track import Track
from cloud_app.internal.controller.nomeeting.detection import Detection
from cloud_app.internal.pkg.box import get_box_center_bottom, get_box_center, is_two_boxs_intersecting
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
            # --- Tính tâm cluster hiện tại để tránh ghép nhầm hai cuộc họp gần nhau ---
            cluster_center = None
            if persons:
                xs, ys = zip(*[get_box_center(p.bbox) for p in persons])
                cluster_center = (sum(xs)/len(xs), sum(ys)/len(ys))
            matched_meeting_id = self._find_matching_meeting_enhanced(persons)
            # Nếu ghép được nhưng tâm zone cách xa hơn ngưỡng, coi như không khớp
            if matched_meeting_id and cluster_center:
                existing_center = self.active_meetings[matched_meeting_id].get('meeting_zone_center')
                dist_thresh = self.config.get('meeting_distance', 60) * 1.5
                if existing_center and math.dist(cluster_center, existing_center) > dist_thresh:
                    matched_meeting_id = None
            if matched_meeting_id:
                meeting_state = self.active_meetings[matched_meeting_id]
                meeting_state['persons'] = persons
                meeting_state['last_seen'] = current_time
                meeting_state['frames_without_intersection'] = 0  
                current_track_ids = [p.track_id for p in persons]
                self._update_track_id_history(meeting_state, current_track_ids)
                
                # Check if intersect_threshold is established (use cluster counter instead of time)
                if not meeting_state['intersect_threshold_established']:
                    cluster_count = self.cluster_counters.get(track_ids, 0)
                    threshold = self.config.get("intersect_threshold", 120)
                    print(f"DEBUG: Meeting {matched_meeting_id[:8]} - cluster_count: {cluster_count}/{threshold}")
                    if cluster_count >= threshold:
                        meeting_state['intersect_threshold_established'] = True
                        print(f"DEBUG: Meeting {matched_meeting_id[:8]} - INTERSECT THRESHOLD ESTABLISHED!")
                
                # === Zone-based join/leave logic ===
                zone_center = meeting_state.get('meeting_zone_center', None)
                zone_radius = meeting_state.get('meeting_zone_radius', self.config.get("meeting_zone_radius", 150))
                assignment_mode = self.config.get("zone_assignment", "nearest")
                other_zone_centers = []
                if assignment_mode == "nearest":
                    other_zone_centers = [ms.get('meeting_zone_center') for ms in self.active_meetings.values()
                                            if ms is not meeting_state and ms.get('meeting_zone_center')]

                vector_threshold = self.config.get("vector_threshold", 3)
                exit_threshold = self.config.get("zone_exit_threshold", 5)
                # Update centroid history
                for p in meeting_state['persons']:
                    c = get_box_center(p.bbox)
                    if p.track_id not in meeting_state['track_centroid_history']:
                        meeting_state['track_centroid_history'][p.track_id] = []
                    meeting_state['track_centroid_history'][p.track_id].append(c)
                    # Giới hạn lịch sử
                    if len(meeting_state['track_centroid_history'][p.track_id]) > 15:
                        meeting_state['track_centroid_history'][p.track_id] = meeting_state['track_centroid_history'][p.track_id][-15:]
                # Kiểm tra join/leave theo zone
                current_ids = set(current_track_ids)
                # === Candidate joiners mechanism ===
                join_confirm_frames = self.config.get("join_confirm_frames", 15)
                if 'candidate_join_frames' not in meeting_state:
                    meeting_state['candidate_join_frames'] = {}
                # Track approach history - bbox must have been outside zone before entering
                if 'approach_history' not in meeting_state:
                    meeting_state['approach_history'] = {}  # track_id -> [was_outside_frames_count]
                # Late join check: only for new participants after meeting established
                if meeting_state['intersect_threshold_established']:
                    for p in meeting_state['persons']:
                        tid = p.track_id
                        is_initial = tid in meeting_state['initial_participants']
                        is_already_joined = tid in meeting_state['all_participants_ever']
                        # Skip debug for initial/already joined tracks
                        if is_initial or is_already_joined:
                            continue
                        
                        c = get_box_center(p.bbox)
                        zone_margin = self.config.get("zone_margin", 10)
                        dist_to_center = math.dist(c, zone_center) if zone_center else float('inf')
                        in_zone = zone_center and dist_to_center <= (zone_radius - zone_margin)
                        
                        # Track approach history - must have been outside zone before
                        if tid not in meeting_state['approach_history']:
                            meeting_state['approach_history'][tid] = 0
                        
                        if not in_zone:
                            # Track is outside zone - increment approach history
                            meeting_state['approach_history'][tid] += 1
                        elif meeting_state['approach_history'][tid] == 0:
                            # If track appears directly in zone without approach history, 
                            # it might be noise - give it minimal approach credit
                            meeting_state['approach_history'][tid] = 1
                        
                        # Only consider late join if track has approach history (was outside before)
                        min_approach_frames = self.config.get("min_approach_frames", 3)  # Must be outside for 3+ frames
                        has_approach_history = meeting_state['approach_history'][tid] >= min_approach_frames
                        
                        # Only log when track has potential for late join
                        if in_zone and has_approach_history:
                            print(f"DEBUG: Track {tid} - POTENTIAL LATE JOIN - distance: {dist_to_center:.1f}, approach: {meeting_state['approach_history'][tid]}")
                        
                        if in_zone and has_approach_history:
                            # Check IoU overlap with ONLY initial participants (not all joined)
                            overlap = False
                            for other in meeting_state['persons']:
                                if other.track_id == tid:
                                    continue
                                if other.track_id in meeting_state['initial_participants']:
                                    if iou(p.bbox, other.bbox) > self.config.get("late_join_iou_threshold", 0.1):
                                        overlap = True
                                        break
                            
                            if overlap and (assignment_mode != "nearest" or all(math.dist(c, zone_center) < math.dist(c, oc) for oc in other_zone_centers)):
                                cnt = meeting_state['candidate_join_frames'].get(tid, 0) + 1
                                meeting_state['candidate_join_frames'][tid] = cnt
                                if cnt >= join_confirm_frames - 1:  # Only log when close to confirmation
                                    print(f"DEBUG: Track {tid} - candidate frames: {cnt}/{join_confirm_frames} (overlap: {overlap})")
                                if cnt >= join_confirm_frames:
                                    # Mark as potential late joiner, but don't add to all_participants_ever yet
                                    if tid not in meeting_state.get('potential_late_joiners', set()):
                                        meeting_state.setdefault('potential_late_joiners', set()).add(tid)
                                        meeting_state.setdefault('potential_join_start_time', {})[tid] = current_time
                                        print(f"DEBUG: Track {tid} marked as POTENTIAL LATE JOINER - needs to stay {self.config.get('min_join_stay_time', 10)}s")
                                    del meeting_state['candidate_join_frames'][tid]
                            else:
                                meeting_state['candidate_join_frames'][tid] = 0
                        else:
                            meeting_state['candidate_join_frames'][tid] = 0
                # Confirm potential late joiners who stayed long enough
                min_join_stay_time = self.config.get('min_join_stay_time', 5)  # 10 seconds
                if 'potential_late_joiners' in meeting_state:
                    confirmed_joiners = set()
                    for tid in meeting_state['potential_late_joiners']:
                        if tid in meeting_state.get('potential_join_start_time', {}):
                            stay_time = current_time - meeting_state['potential_join_start_time'][tid]
                            if stay_time >= min_join_stay_time:
                                # Confirm as real late joiner
                                print(f"DEBUG: CONFIRMED LATE JOIN for track {tid}! Stayed {stay_time:.1f}s")
                                meeting_state['violation_log'].append({
                                    'type': 'LATE_JOIN_VIOLATION',
                                    'track_id': tid,
                                    'timestamp': meeting_state['potential_join_start_time'][tid],
                                    'meeting_duration': meeting_state['potential_join_start_time'][tid] - meeting_state['start_time']
                                })
                                meeting_state['all_participants_ever'].add(tid)
                                confirmed_joiners.add(tid)
                    # Remove confirmed joiners from potential list
                    for tid in confirmed_joiners:
                        meeting_state['potential_late_joiners'].discard(tid)
                        meeting_state.get('potential_join_start_time', {}).pop(tid, None)
                
                # Early leave check: only for initial participants or confirmed late joiners
                meeting_state.setdefault('zone_exit_counter', {})
                meeting_state.setdefault('join_timestamps', {})
                
                for p in meeting_state['persons']:
                    tid = p.track_id
                    c = get_box_center(p.bbox)
                    
                    # Track join time for new participants
                    if tid not in meeting_state['join_timestamps']:
                        meeting_state['join_timestamps'][tid] = current_time
                    
                    outside = zone_center and math.dist(c, zone_center) > zone_radius
                    meeting_state['zone_exit_counter'][tid] = (meeting_state['zone_exit_counter'].get(tid, 0) + 1) if outside else 0
                    if outside and meeting_state['zone_exit_counter'][tid] >= exit_threshold - 1:  # Only log when close to threshold
                        print(f"DEBUG: Track {tid} LEAVING - exit counter: {meeting_state['zone_exit_counter'][tid]}/{exit_threshold}")
                    
                    if meeting_state['zone_exit_counter'][tid] >= exit_threshold:
                        # Only check early leave for initial participants or those who joined early enough
                        time_in_meeting = current_time - meeting_state['join_timestamps'][tid]
                        is_initial = tid in meeting_state['initial_participants']
                        min_stay_time = self.config.get('min_stay_before_leave_check', 30)  # 30 seconds
                        
                        # Only check early leave for confirmed participants (initial or confirmed late joiners)
                        is_confirmed_participant = (is_initial or tid in meeting_state['all_participants_ever'])
                        if is_confirmed_participant:
                            print(f"DEBUG: Track {tid} EARLY LEAVE CHECK - time_in_meeting: {time_in_meeting:.1f}s, is_initial: {is_initial}")
                        
                        if is_confirmed_participant and (is_initial or time_in_meeting >= min_stay_time):
                            history = meeting_state['track_centroid_history'].get(tid, [])
                            if len(history) >= vector_threshold:
                                # Use recent history for better vector calculation
                                recent_pos = history[-vector_threshold]
                                vec = (c[0] - recent_pos[0], c[1] - recent_pos[1])
                                vec_center = (zone_center[0] - recent_pos[0], zone_center[1] - recent_pos[1])
                                if vec[0]*vec_center[0] + vec[1]*vec_center[1] < 0:  # moving away
                                    # Check not already logged
                                    if not any(log['type'] == 'EARLY_LEAVE_VIOLATION' and log['track_id'] == tid 
                                             for log in meeting_state['violation_log']):
                                        meeting_duration = current_time - meeting_state['start_time']
                                        print(f"DEBUG: EARLY LEAVE DETECTED for track {tid}! Meeting duration: {meeting_duration:.1f}s")
                                        meeting_state['violation_log'].append({
                                            'type': 'EARLY_LEAVE_VIOLATION',
                                            'track_id': tid,
                                            'timestamp': current_time,
                                            'meeting_duration': meeting_duration
                                        })
                                        meeting_state['zone_exit_counter'][tid] = 0  # Reset after logging
                
                # Track min_time reached (once)
                if not meeting_state['min_time_reached']:
                    meeting_duration = current_time - meeting_state['start_time']
                    if meeting_duration >= self.config.get("min_meeting_time", 110):
                        meeting_state['min_time_reached'] = True
                        meeting_state['violation_log'].append({
                            'type': 'VALID_MEETING_REACHED',
                            'timestamp': current_time,
                            'meeting_duration': meeting_duration,
                            'participants': len(current_track_ids)
                        })
                
                # Remove immediate event creation - will create comprehensive event when meeting ends
                updated_meetings[matched_meeting_id] = meeting_state
            else:
                if self.cluster_counters.get(track_ids, 0) >= self.config.get("intersect_threshold", 120):
                    meeting_id = f"meeting_{uuid.uuid4().hex[:8]}"
                    session_id = f"session_{uuid.uuid4().hex[:8]}"
                    current_track_ids = [p.track_id for p in persons]
                    # Tính tâm nhóm
                    centroids = [get_box_center(p.bbox) for p in persons]
                    if centroids:
                        group_center = (
                            sum([c[0] for c in centroids]) / len(centroids),
                            sum([c[1] for c in centroids]) / len(centroids)
                        )
                        # Bán kính: lớn nhất từ tâm tới các bbox, hoặc config
                        max_dist = max([math.dist(group_center, c) for c in centroids]) if len(centroids) > 1 else self.config.get("meeting_zone_radius", 150)
                        zone_radius = max(max_dist, self.config.get("meeting_zone_radius", 150))
                    else:
                        group_center = (0, 0)
                        zone_radius = self.config.get("meeting_zone_radius", 150)
                    updated_meetings[meeting_id] = {
                        'start_time': current_time,
                        'persons': persons,
                        'meeting_confirmed': False,
                        'frames_without_intersection': 0,
                        'last_seen': current_time,
                        'session_id': session_id,
                        'track_id_history': [current_track_ids],  
                        'core_participants': set(current_track_ids),
                        'violation_log': [],
                        'initial_participants': set(current_track_ids),
                        'intersect_threshold_established': False,
                        'min_time_reached': False,
                        'all_participants_ever': set(current_track_ids),
                        'meeting_zone_center': group_center,
                        'meeting_zone_radius': zone_radius,
                        'zone_exit_counter': {},
                        'track_centroid_history': {},
                        'candidate_join_frames': {},
                        'join_timestamps': {tid: current_time for tid in current_track_ids}
                    }
        for meeting_id, state in self.active_meetings.items():
            if meeting_id not in updated_meetings:
                state['frames_without_intersection'] += 1
                if state['frames_without_intersection'] > self.config.get("meeting_tolerance", 60):
                    meeting_duration = state['last_seen'] - state['start_time']
                    
                    # Check if meeting ended with insufficient participants (only 1 or 0 remaining)
                    remaining_participants = len(state['persons']) if state['persons'] else 0
                    
                    # Add final violation if meeting ended before min_meeting_time
                    if not state['min_time_reached'] and meeting_duration < self.config.get("min_meeting_time", 110):
                        state['violation_log'].append({
                            'type': 'INSUFFICIENT_MEETING_DURATION',
                            'timestamp': state['last_seen'],
                            'meeting_duration': meeting_duration,
                            'remaining_participants': remaining_participants
                        })
                    
                    # Create single comprehensive event with all violations
                    final_track_ids = [p.track_id for p in state['persons']] if state['persons'] else []
                    event_detection, event_conf_score = self._create_comprehensive_meeting_event(
                        meeting_duration,
                        remaining_participants,
                        state['session_id'],
                        final_track_ids,
                        state['violation_log'],
                        state['initial_participants'],
                        state['all_participants_ever']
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
        center1 = get_box_center(person1.detections[-1].bbox)
        center2 = get_box_center(person2.detections[-1].bbox)
        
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
        # Do NOT update all_participants_ever here! Only update in event_checking when confirmed
        # meeting_state['all_participants_ever'] = meeting_state['all_participants_ever'].union(set(current_track_ids))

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

    def _create_comprehensive_meeting_event(self, duration, remaining_participants, session_id, track_ids, violation_log, initial_participants, all_participants_ever):
        event_detection = self._create_dummy_detection()
        event_detection.extra_information.update({
            "event_type": "COMPREHENSIVE_MEETING",
            "meeting_duration": duration,
            "remaining_participants": remaining_participants,
            "meeting_session_id": session_id,
            "participant_track_ids": track_ids,
            "violation_log": violation_log,
            "initial_participants": list(initial_participants),
            "all_participants_ever": list(all_participants_ever)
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