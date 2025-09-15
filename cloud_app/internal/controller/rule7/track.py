from cloud_app.internal.controller.base.track import BaseTrack
from cloud_app.internal.controller.rule7.detection import Detection
import numpy as np
import math

class Track(BaseTrack):
    def __init__(
        self,
        track_id: int,
        class_id: int,
        class_name: str,
        violent_count: int = -1,
        detections: list[Detection] = [],
    ):
        super().__init__(
            track_id=track_id,
            class_id=class_id,
            class_name=class_name,
            detections=detections,
            violent_count=violent_count,
        )

    def update_detection(self, detection: Detection):
        super().update_detection(detection)

    def add_missed_frame(self, frame_id: int):
        super().add_missed_frame(frame_id)

    def reset_miss(self):
        super().reset_miss()

    def estimate_speed(self, frames_to_consider=5):
        if len(self.detections) < 2:
            return 0.0
        recent_detections = self.detections[-min(frames_to_consider, len(self.detections)):]
        speeds = []
        for i in range(1, len(recent_detections)):
            prev_bbox = recent_detections[i-1].bbox
            curr_bbox = recent_detections[i].bbox
            
            prev_center = ((prev_bbox[0] + prev_bbox[2]) // 2, (prev_bbox[1] + prev_bbox[3]) // 2)
            curr_center = ((curr_bbox[0] + curr_bbox[2]) // 2, (curr_bbox[1] + curr_bbox[3]) // 2)
            
            distance = math.sqrt((curr_center[0] - prev_center[0])**2 + 
                               (curr_center[1] - prev_center[1])**2)
            speeds.append(distance)
        return np.mean(speeds) if speeds else 0.0

    @classmethod
    def create(cls, detection: Detection, track_id: int, frame_id: int):
        return cls(
            class_id=detection.class_id,
            class_name=detection.class_name,
            track_id=track_id,
            detections=[detection],
        )
