"""
LV04 Kafka Controller - Meeting Detection System
Module để hỗ trợ main (2).py
"""

import time
import uuid
from datetime import datetime
from typing import List, Dict, Any, Optional
import supervision as sv
from loguru import logger

from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.base.detection import BaseDetection
from cloud_app.internal.controller.base.track import BaseTrack


class Detection(BaseDetection):
    """Detection class cho LV04 system"""
    
    def __init__(
        self,
        msg: dict,
        frame_id: int,
        cam_id: str,
        video_url: str = None,
        image_size=(1920, 1080),
        extra_information: dict = {}
    ):
        super().__init__(
            msg=msg,
            frame_id=frame_id,
            cam_id=cam_id,
            video_url=video_url,
            image_size=image_size,
            extra_information=extra_information
        )


class Track(BaseTrack):
    """Track class cho LV04 system"""
    
    def __init__(
        self,
        track_id: int,
        class_id: int,
        class_name: str,
        violent_count: int = -1,
        detections: List[Detection] = [],
    ):
        super().__init__(
            track_id=track_id,
            class_id=class_id,
            class_name=class_name,
            detections=detections,
            violent_count=violent_count,
        )

    @classmethod
    def create(cls, detection: Detection, track_id: int, frame_id: int):
        return cls(
            class_id=detection.class_id,
            class_name=detection.class_name,
            track_id=track_id,
            detections=[detection],
        )


class Camera(BaseCamera):
    """Camera class cho LV04 meeting detection system"""
    
    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.meeting_zones = {}
        self.active_meetings = {}
        self.meeting_counters = {}
        self.tracker = sv.ByteTrack()
        
    def update_tracks(
        self,
        detections: List[Detection],
        frame_id: int,
        TrackType=Track,
        DetectionType=Detection,
        video_url: str = None,
        frame=None,
        testing=False,
    ):
        """Update tracks và return display frame"""
        super().update_tracks(
            detections=detections,
            frame_id=frame_id,
            video_url=video_url,
            TrackType=TrackType,
            DetectionType=DetectionType,
            frame=frame,
            testing=testing,
        )
        
        # Return display frame (có thể là frame number hoặc processed frame)
        return frame_id
        
    def event_checking(self, frame_id: int):
        """
        Check for meeting events
        Returns: (event_detection, current_inside, _, event_detections, event_confs)
        """
        event_detection = False
        current_inside = set()
        event_detections = []
        event_confs = []
        
        # Simple meeting detection logic
        active_tracks = [t for t in self.tracked_objects if not t.is_missed()]
        
        if len(active_tracks) >= self.config.get("min_persons_for_meeting", 2):
            # Check if people are close enough for meeting
            meeting_distance = self.config.get("meeting_distance", 80)
            
            for i, track1 in enumerate(active_tracks):
                for track2 in active_tracks[i+1:]:
                    if len(track1.detections) > 0 and len(track2.detections) > 0:
                        # Calculate distance between tracks
                        det1 = track1.detections[-1]
                        det2 = track2.detections[-1]
                        
                        # Simple distance calculation using bbox centers
                        x1, y1 = (det1.bbox[0] + det1.bbox[2]) / 2, (det1.bbox[1] + det1.bbox[3]) / 2
                        x2, y2 = (det2.bbox[0] + det2.bbox[2]) / 2, (det2.bbox[1] + det2.bbox[3]) / 2
                        
                        distance = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
                        
                        if distance < meeting_distance:
                            event_detection = True
                            current_inside.add(track1.track_id)
                            current_inside.add(track2.track_id)
                            
                            if track1 not in event_detections:
                                event_detections.append(track1.detections[-1])
                                event_confs.append(track1.detections[-1].confidence)
                            if track2 not in event_detections:
                                event_detections.append(track2.detections[-1])
                                event_confs.append(track2.detections[-1].confidence)
        
        return event_detection, current_inside, None, event_detections, event_confs
        
    def create_event(
        self,
        event_name: str,
        detections: List[Detection],
        current_inside: List[int],
        frame_id: int,
        event_conf: float,
        push_time: float
    ) -> Dict[str, Any]:
        """Create event message for Kafka"""
        
        event_data = {
            "event_id": str(uuid.uuid4()),
            "event_name": event_name,
            "cam_id": self.cam_id,
            "frame_id": frame_id,
            "timestamp": datetime.now().isoformat(),
            "push_time": push_time,
            "confidence": event_conf,
            "people_count": len(current_inside),
            "track_ids": current_inside,
            "detections": [
                {
                    "track_id": det.track_id,
                    "bbox": det.bbox,
                    "confidence": det.confidence,
                    "class_name": det.class_name
                }
                for det in detections
            ],
            "event_type": "meeting_detection",
            "description": f"Meeting detected with {len(current_inside)} people"
        }
        
        logger.info(f"Created {event_name} event for cam {self.cam_id} at frame {frame_id}")
        return event_data
