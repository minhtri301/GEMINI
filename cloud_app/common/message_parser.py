from datetime import datetime
from typing import List, Dict, Any
from dataclasses import dataclass


@dataclass
class ParsedMessage:
    cam_id: str
    frame_id: int
    video_url: str
    detections: List[Dict[str, Any]]
    extra_information: Dict[str, Any]
    push_time: float
    is_ok: bool = True


class MessageParser:
    @staticmethod
    def parse_message(message: Dict[str, Any]) -> ParsedMessage:
        """
        Parse incoming Kafka message for PPE03 detection system
        """
        try:
            # Extract basic information
            cam_id = message.get("camera_id", "test_camera")
            frame_id = message.get("frame_id", 0)
            video_url = message.get("video_url", "test_video.mp4")
            push_time = message.get("push_time", datetime.now().timestamp())
            
            # Extract detections
            detections = message.get("detections", [])
            
            # Extract extra information
            extra_information = message.get("extra_information", {})
            
            return ParsedMessage(
                cam_id=cam_id,
                frame_id=frame_id,
                video_url=video_url,
                detections=detections,
                extra_information=extra_information,
                push_time=push_time,
                is_ok=True
            )
        except Exception as e:
            return ParsedMessage(
                cam_id="",
                frame_id=0,
                video_url="",
                detections=[],
                extra_information={},
                push_time=0,
                is_ok=False
            )
