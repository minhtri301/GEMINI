import supervision as sv
from shapely.geometry import LineString, box
import cv2
import numpy as np
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.rule7.track import Track
from cloud_app.internal.controller.rule7.detection import Detection


class Camera(BaseCamera):
    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.tracker = sv.ByteTrack()
        self.edge_threshold = 10
        self.track_states = {}          
        self.warned_track_ids = []      
        self.violation_types = {}       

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

    def bbox_intersects_line(self, bbox, line):
        x1, y1, x2, y2 = bbox
        bbox_shape = box(x1, y1, x2, y2)
        if isinstance(line, list) and len(line) > 0 and isinstance(line[0], list):
            for sub_line in line:
                rule_line = LineString(sub_line)
                if bbox_shape.intersects(rule_line):
                    return True
            return False
        else:
            rule_line = LineString(line)
            return bbox_shape.intersects(rule_line)
    
    def is_at_edge(self, bbox):
        self.frame_width, self.frame_height = self.config["cam_resolution"]
        x1, y1, x2, y2 = bbox
        return (
            x1 <= self.edge_threshold or
            y1 <= self.edge_threshold or
            x2 >= (self.frame_width - self.edge_threshold) or
            y2 >= (self.frame_height - self.edge_threshold)
        )

    def event_checking(self, frame_id: int, frame=None):
        event_detections = [] 
        event_confs = []       
        
        for track in self.tracked_objects:
            if track.class_name != "forklift" or track.detections[-1].confidence < self.config["confidence_threshold"]:
                continue
                
            track_id = track.track_id
            current_bbox = track.detections[-1].bbox
            
            if track_id in self.warned_track_ids or self.is_at_edge(current_bbox):
                continue
            
            if track_id not in self.track_states:
                self.track_states[track_id] = {
                    "passed_sub_line": False,   
                    "stop_frames": 0,            
                    "has_stopped": False,        
                    "crossed_main_line": False,  
                    "stopped_before_main": False 
                }
            
            state = self.track_states[track_id]
            speed = track.estimate_speed()
            if not state["passed_sub_line"] and self.bbox_intersects_line(current_bbox, self.config.get("sub_line")):
                state["passed_sub_line"] = True
                state["stop_frames"] = 0
                state["has_stopped"] = False
                state["stopped_before_main"] = False
                continue  
            
            if state["passed_sub_line"] and not state["has_stopped"]:
                if speed < self.config.get("stop_speed_threshold", 0.3):
                    state["stop_frames"] += 1
                    if state["stop_frames"] >= int(self.config.get("stop_duration_threshold", 1) * self.config.get("fps", 20)):
                        state["has_stopped"] = True
                        if not state["crossed_main_line"]:
                            state["stopped_before_main"] = True
                else:
                    state["stop_frames"] = 0
            
            if not state["crossed_main_line"] and self.bbox_intersects_line(current_bbox, self.config.get("main_line")):
                state["crossed_main_line"] = True
                
                if not state["has_stopped"]:
                    self.warned_track_ids.append(track_id)
                    self.violation_types[track_id] = "Did not stop before crossing main line"
                    
                    event_detection = track.detections[-1]
                    event_detection.extra_information.update({
                        "violation_type": "Did not stop before crossing main line",
                        "track_id": track_id
                    })
                    event_detections.append(event_detection)
                    event_confs.append(event_detection.confidence)
                
                elif not state["stopped_before_main"]:
                    self.warned_track_ids.append(track_id)
                    self.violation_types[track_id] = "Stopped after crossing main line"
                    
                    event_detection = track.detections[-1]
                    event_detection.extra_information.update({
                        "violation_type": "Stopped after crossing main line",
                        "track_id": track_id
                    })
                    event_detections.append(event_detection)
                    event_confs.append(event_detection.confidence)
        
        already_added_ids = {event.extra_information.get("track_id") for event in event_detections}
        track_dict = {track.track_id: track for track in self.tracked_objects}
        
        for track_id in self.warned_track_ids:
            if track_id in track_dict and track_id not in already_added_ids:
                track = track_dict[track_id]
                if self.is_at_edge(track.detections[-1].bbox):
                    continue
                    
                violation_type = self.violation_types.get(track_id, "Unknown violation")
                detection = track.detections[-1]
                detection.extra_information.update({
                    "violation_type": violation_type,
                    "track_id": track_id
                })
                event_detections.append(detection)
                event_confs.append(detection.confidence)
        
        return event_detections, event_confs, frame

