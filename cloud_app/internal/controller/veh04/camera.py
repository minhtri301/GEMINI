from loguru import logger
import numpy as np

from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.veh04.detection import Detection
from cloud_app.internal.controller.veh04.track import Track
from cloud_app.internal.pkg.geometry import is_two_lines_intersect
from cloud_app.internal.pkg.box import get_box_center
from cloud_app.internal.pkg.point import compute_distance


class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]
    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.active_vehicles = {}  

    def update_tracks(
        self,
        detections: list[Detection],
        frame_id: int,
        video_url: str = None,
        DetectionType=Detection,
        TrackType=Track,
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
        
    def calculate_motion(self, positions, window_size=5):
        if len(positions) < window_size:
            return 0.0
        recent_positions = positions[-window_size:]
        total_distance = 0
        for i in range(1, len(recent_positions)):
            total_distance += compute_distance(recent_positions[i-1], recent_positions[i])
        return total_distance / (window_size - 1)
        
    def is_out_of_frame(self, box, frame_shape, margin=70):
        x1, y1, x2, y2 = box
        h, w = frame_shape[:2]
        return (x2 < margin or x1 > w - margin or y2 < margin or y1 > h - margin)

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        event_detections = []
        event_confs = []
        
        for track in self.tracked_objects:
            if track.detections[-1].confidence < self.config.get("confidence_threshold", 0.5) or track.class_name not in self.config.get("target_class"):
                continue
            detections = track.detections[-50:]
            box = detections[-1].bbox
            center = get_box_center(box)
            track_id = track.track_id
            
            if track_id not in self.active_vehicles:
                self.active_vehicles[track_id] = {
                    "positions": [center],
                    "status": "new",
                    # "start_frame": frame_id,
                    # "last_active_frame": frame_id,
                    "inactive_count": 0
                }
                continue
                
            vehicle_data = self.active_vehicles[track_id]
            vehicle_data["positions"].append(center)
            motion = self.calculate_motion(vehicle_data["positions"])
            current_status = vehicle_data["status"]
            is_exiting = self.is_out_of_frame(box, frame.shape)
            
            if current_status == "new" and len(vehicle_data["positions"]) >= self.config["min_frames_for_activity"]:
                if motion > self.config["motion_threshold"]:
                    vehicle_data["status"] = "moving"
                    # vehicle_data["last_active_frame"] = frame_id
                    event_detections.append(detections)
                    event_confs.append(motion)
                    logger.info(f"Track {track_id} of cam {self.cam_id} started moving at frame {frame_id}")
                else:
                    self.active_vehicles.pop(track_id, None)
                    
            elif current_status == "moving":
                if motion > self.config["stop_threshold"]:
                    # vehicle_data["last_active_frame"] = frame_id
                    vehicle_data["inactive_count"] = 0
                    event_detections.append(detections)
                    event_confs.append(motion)
                else:
                    vehicle_data["inactive_count"] += 1
                
                if vehicle_data["inactive_count"] >= self.config["inactivity_frames"] or is_exiting:
                    event_type = "exit" if is_exiting else "stop"
                    logger.info(f"Track {track_id} of cam {self.cam_id} {event_type} at frame {frame_id}")
                    self.ignore_track_ids.append(track_id)
                    self.active_vehicles.pop(track_id, None)
        
        return event_detections, event_confs, frame