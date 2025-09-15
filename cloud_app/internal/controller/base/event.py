from abc import ABC
from datetime import datetime
from typing import List

from cloud_app.internal.controller.base.detection import BaseDetection


class BaseEvent(ABC):
    def __init__(
        self,
        name: str,
        detections: List[BaseDetection],
        event_conf: float,
        camera_id: str,
        frame_id: int,
        push_time: float | None = None,
        tenant_id: str = "",
        area_name: str = "",
    ):
        self.name = name
        self.detections = detections
        self.event_conf = event_conf
        self.camera_id = camera_id
        self.frame_id = frame_id
        if push_time is None:
            self.push_time = datetime.now().timestamp()
        else:
            self.push_time = push_time
        self.tenant_id = tenant_id
        self.area_name = area_name

    def to_dict(self) -> dict:
        detection_list = []
        for det in self.detections:
            detection_list.append(
                {
                    "image_path": "",
                    "bbox": det.bbox,
                    "confidence": det.confidence,
                    "class_id": det.class_id,
                    "class_name": det.class_name,
                    "frame_id": det.frame_id,
                    "video_url": det.video_url,
                }
            )
        return {
            "name": self.name,
            "detections": detection_list,
            "confidence": self.event_conf,
            "camera_id": self.camera_id,
            "frame_id": self.frame_id,
            "push_time": self.push_time,
            "tenant_id": self.tenant_id,
            "area_name": self.area_name,
        } 