from datetime import datetime
import numpy as np
import supervision as sv
from loguru import logger
from shapely.geometry import Point
from cloud_app.internal.controller.base.detection import BaseDetection


class Detection(BaseDetection):
    def __init__(
        self,
        msg: dict,
        frame_id: int,
        cam_id: str,
        video_url: str,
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
        # Lưu trữ khoảng cách đến cạnh nếu được cung cấp
        self.edge_distances = msg.get("edge_distances", None)

    def get_center(self):
        """Trả về tọa độ tâm của box"""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)
        
    def get_bottom_center(self):
        """Trả về tọa độ tâm đáy của box"""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, y2)
        
    def get_edge_distance(self):
        """Trả về khoảng cách đến cạnh nếu có"""
        return self.edge_distances
        
    def is_near_edge(self, threshold=5):
        """Kiểm tra box có gần cạnh không"""
        if self.edge_distances is None:
            return False
        left_dist, right_dist = self.edge_distances
        return left_dist <= threshold or right_dist <= threshold

    def to_dict(self):
        return {
            "confidence": self.confidence,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "track_id": self.track_id,
            "bbox": self.bbox,
            "detect_time": self.detect_time,
            "frame_id": self.frame_id,
            "cam_id": self.cam_id,
            "video_url": self.video_url,
            "edge_distances": self.edge_distances,
            "extra_information": self.extra_information
        }

    @classmethod
    def detections_to_sv_detections(
        cls,
        ds_detections: list,
    ) -> sv.Detections:
        """
        Convert current app detections to sv.Detections
        """
        xyxy_list = np.array([det.bbox for det in ds_detections])
        class_ids = np.array([det.class_id for det in ds_detections])
        confidence_scores = np.array([det.confidence for det in ds_detections])

        class_names = [det.class_name for det in ds_detections]
        frame_ids = [det.frame_id for det in ds_detections]
        cam_ids = [det.cam_id for det in ds_detections]
        detect_times = [det.detect_time for det in ds_detections]
        video_urls = [det.video_url for det in ds_detections]
        edge_distances = [det.edge_distances for det in ds_detections]
        extra_informations = [det.extra_information for det in ds_detections]

        data = {
            "class_name": class_names,
            "frame_id": frame_ids,
            "cam_id": cam_ids,
            "detect_time": detect_times,
            "video_url": video_urls,
            "edge_distances": edge_distances,
            "extra_informations": extra_informations
        }
        return sv.Detections(
            xyxy=xyxy_list,
            confidence=confidence_scores,
            class_id=class_ids,
            data=data,
        )

    @classmethod
    def sv_detections_to_detections(
        cls,
        sv_detections: sv.Detections,
    ) -> list:
        """
        Convert sv.Detections to current app detections
        """
        if len(sv_detections) == 0:
            return []
        detections = []
        xyxy_list = sv_detections.xyxy.tolist()
        confidence_scores = sv_detections.confidence.tolist()
        class_ids = sv_detections.class_id.tolist()
        track_ids = sv_detections.tracker_id.tolist()
        class_names = sv_detections.data["class_name"]
        frame_ids = sv_detections.data["frame_id"]
        cam_ids = sv_detections.data["cam_id"]
        detect_times = sv_detections.data["detect_time"]
        video_urls = sv_detections.data["video_url"]
        edge_distances = sv_detections.data.get("edge_distances")
        extra_informations = sv_detections.data["extra_informations"]

        for i in range(len(xyxy_list)):
            try:
                msg = {
                    "xyxy": xyxy_list[i],
                    "confidence": confidence_scores[i],
                    "class_id": class_ids[i],
                    "class_name": class_names[i],
                    "track_id": track_ids[i],
                    "detect_time": detect_times[i],
                }
                
                if edge_distances:
                    msg["edge_distances"] = edge_distances[i]
                    
                detections.append(
                    cls(
                        msg=msg,
                        frame_id=frame_ids[i],
                        cam_id=cam_ids[i],
                        video_url=video_urls[i],
                        extra_information=extra_informations[i]
                    )
                )
            except Exception as e:
                logger.error(f"Parse sv detection error: {e}")
        return detections 