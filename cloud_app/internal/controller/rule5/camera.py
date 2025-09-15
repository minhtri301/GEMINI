import supervision as sv
from shapely.geometry import Point, Polygon
import cv2
import numpy as np
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.rule5.track import Track
from cloud_app.internal.controller.rule5.detection import Detection
from cloud_app.internal.pkg.box import get_box_center_bottom

class Camera(BaseCamera):
    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.tracker = sv.ByteTrack()
        self.track_directions = {}  
        self.direction_counters = {}  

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

    def _determine_walking_direction(self, track):
        if len(track.detections) < 5:  
            return None
        points = [get_box_center_bottom(det.bbox) for det in track.detections]
        window_size = min(self.config.get("direction_window_size",5), len(points))
        recent_points = points[-window_size:]
        total_dy = 0       
        up_count = 0       
        down_count = 0     
        for i in range(1, len(recent_points)):
            curr_dy = recent_points[i][1] - recent_points[i-1][1]
            total_dy += curr_dy
            
            if curr_dy < 0:    
                up_count += 1
            elif curr_dy > 0: 
                down_count += 1
        start = recent_points[0]
        end = recent_points[-1]
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        
        track_id = track.track_id
        if abs(dy) < 3 and abs(total_dy) < 5:
            return self.track_directions.get(track_id, {}).get("direction", None)
        temp_direction = None
        confidence = 0
        if up_count > down_count + 1 and total_dy < 0:  
            temp_direction = 'up'
            confidence = 0.5 + min(0.5, abs(total_dy) / 20)
        elif down_count > up_count + 1 and total_dy > 0:  
            temp_direction = 'down'
            confidence = 0.5 + min(0.5, abs(total_dy) / 20)
        elif abs(dy) > 5:
            temp_direction = 'up' if dy < 0 else 'down'
            confidence = 0.5
        else:
            return self.track_directions.get(track_id, {}).get("direction", None)
        
        if track_id not in self.direction_counters:
            self.direction_counters[track_id] = {"up": 0, "down": 0}
            
        if temp_direction == 'up':
            self.direction_counters[track_id]["up"] += 1
            self.direction_counters[track_id]["down"] = 0
        else:
            self.direction_counters[track_id]["down"] += 1
            self.direction_counters[track_id]["up"] = 0
            
        current_direction = self.track_directions.get(track_id, {}).get("direction", None)
        current_frames = self.track_directions.get(track_id, {}).get("frames_with_direction", 0)
        direction = current_direction
        if temp_direction != current_direction:
            if self.direction_counters[track_id][temp_direction] >= self.config.get("direction_stability_threshold",3):
                direction = temp_direction
                current_frames = 0
        elif current_direction is not None:
            confidence = min(0.95, confidence + current_frames * 0.02)  
            current_frames += 1
            
        if direction is None:
            direction = temp_direction
            current_frames = 1
            
        self.track_directions[track_id] = {
            "direction": direction,
            "confidence": confidence,
            "frames_with_direction": current_frames
        }
        
        return direction

    def _check_side_of_line(self, point):
        x, y = point
        x1, y1 = self.config.get("stair_divider_line")[0]
        x2, y2 = self.config.get("stair_divider_line")[1]
        side_value = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        return 'left' if side_value < 0 else 'right'

    def _is_in_stair_area(self, point):
        polygon = Polygon(self.config.get("stair_polygon"))
        return Point(point).within(polygon)

    def event_checking(self, frame_id: int, frame=None):
        event_detections = []
        event_confs = []

        tracks_to_unwarn = []
        for track in self.tracked_objects:
            if (track.track_id in self.ignore_track_ids or
                track.detections[-1].confidence < self.config.get("confidence_threshold", 0.5) or
                track.class_name not in self.config.get("target_class", ["person"])):
                continue
            current_center = get_box_center_bottom(track.detections[-1].bbox)
            
            if not self._is_in_stair_area(current_center):
                if track.track_id in self.warned_track_ids:
                    tracks_to_unwarn.append(track.track_id)
                continue

            side = self._check_side_of_line(current_center)
            
            if side == 'on_line':
                if track.track_id not in self.warned_track_ids:
                    self.warned_track_ids.append(track.track_id)
                    event_detection = track.detections[-1]
                    event_detection.extra_information.update({
                        "direction": "unknown",
                        "side": "on_line",
                        "violation_type": "Touching divider line",
                        "confidence": 1.0
                    })
                    event_detections.append([event_detection])
                    event_confs.append(event_detection.confidence)
                continue

            direction = self._determine_walking_direction(track)
            if not direction:
                continue

            track_id = track.track_id
            dir_confidence = self.track_directions.get(track_id, {}).get("confidence", 0)
            frames_with_direction = self.track_directions.get(track_id, {}).get("frames_with_direction", 0)
            
            is_correct = (direction == 'down' and side == 'right') or (direction == 'up' and side == 'left')
            was_warned = track_id in self.warned_track_ids

            if is_correct and was_warned:
                if frames_with_direction >= self.config.get("direction_stability_threshold",3) and dir_confidence > self.config.get("min_violation_confidence",0.7):
                    tracks_to_unwarn.append(track_id)
            elif not is_correct and not was_warned:
                if dir_confidence >= self.config.get("min_violation_confidence",0.7) and frames_with_direction >= self.config.get("direction_stability_threshold",3):
                    self.warned_track_ids.append(track_id)
                    event_detection = track.detections[-1]
                    event_detection.extra_information.update({
                        "direction": direction,
                        "side": side,
                        "violation_type": f"Wrong direction: {direction} on {side}",
                        "confidence": dir_confidence
                    })
                    event_detections.append([event_detection])
                    event_confs.append(event_detection.confidence)

        for track_id in tracks_to_unwarn:
            if track_id in self.warned_track_ids:
                self.warned_track_ids.remove(track_id)

        return event_detections, event_confs, frame
