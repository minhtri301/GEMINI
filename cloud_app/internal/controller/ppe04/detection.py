import numpy as np
import supervision as sv
from loguru import logger

from cloud_app.internal.controller.base.detection import BaseDetection


def _to_ndarray_or_none(x):
    if x is None:
        return None
    try:
        arr = np.asarray(x, dtype=np.float32)
        return arr
    except Exception:
        return None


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

        self.wearing_helmet_features = _to_ndarray_or_none(msg.get("wearing_helmet_features"))
        self.wearing_safety_vest_features = _to_ndarray_or_none(msg.get("wearing_safety_vest_features"))
        self.wearing_coverall_features = _to_ndarray_or_none(msg.get("wearing_coverall_features"))

        self.wearing_helmet_scores = float(msg.get("wearing_helmet_scores", 0.0))
        self.wearing_safety_vest_scores = float(msg.get("wearing_safety_vest_scores", 0.0))
        self.wearing_coverall_scores = float(msg.get("wearing_coverall_scores", 0.0))

    def get_helmet_score(self) -> float:
        return float(self.wearing_helmet_scores)

    def get_safety_vest_score(self) -> float:
        return float(self.wearing_safety_vest_scores)

    def get_coverall_score(self) -> float:
        return float(self.wearing_coverall_scores)

    def get_helmet_feature(self):
        return self.wearing_helmet_features

    def get_safety_vest_feature(self):
        return self.wearing_safety_vest_features

    def get_coverall_feature(self):
        return self.wearing_coverall_features

    # ----- serialization -----
    def to_dict(self):
        return {
            "confidence": self.confidence,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "track_id": self.track_id,
            "bbox": self.bbox,
            "detect_time": self.detect_time,
            "frame_id": self.frame_id,
            "wearing_helmet_features": self.wearing_helmet_features.tolist() if isinstance(self.wearing_helmet_features, np.ndarray) else self.wearing_helmet_features,
            "wearing_safety_vest_features": self.wearing_safety_vest_features.tolist() if isinstance(self.wearing_safety_vest_features, np.ndarray) else self.wearing_safety_vest_features,
            "wearing_coverall_features": self.wearing_coverall_features.tolist() if isinstance(self.wearing_coverall_features, np.ndarray) else self.wearing_coverall_features,
            "wearing_helmet_scores": float(self.wearing_helmet_scores),
            "wearing_safety_vest_scores": float(self.wearing_safety_vest_scores),
            "wearing_coverall_scores": float(self.wearing_coverall_scores),
            "cam_id": self.cam_id,
            "video_url": self.video_url,
            "extra_information": self.extra_information
        }

    @classmethod
    def detections_to_sv_detections(
        cls,
        ds_detections: list,
    ) -> sv.Detections:
        if not ds_detections:
            return sv.Detections.empty()

        xyxy_list = np.array([det.bbox for det in ds_detections], dtype=np.float32)
        class_ids = np.array([det.class_id for det in ds_detections], dtype=np.int32)
        confidence_scores = np.array([det.confidence for det in ds_detections], dtype=np.float32)

        class_names = [det.class_name for det in ds_detections]
        frame_ids = [det.frame_id for det in ds_detections]
        cam_ids = [det.cam_id for det in ds_detections]
        detect_times = [det.detect_time for det in ds_detections]
        video_urls = [det.video_url for det in ds_detections]

        helmet_feats = [
            det.wearing_helmet_features.tolist() if isinstance(det.wearing_helmet_features, np.ndarray) else det.wearing_helmet_features
            for det in ds_detections
        ]
        vest_feats = [
            det.wearing_safety_vest_features.tolist() if isinstance(det.wearing_safety_vest_features, np.ndarray) else det.wearing_safety_vest_features
            for det in ds_detections
        ]
        cover_feats = [
            det.wearing_coverall_features.tolist() if isinstance(det.wearing_coverall_features, np.ndarray) else det.wearing_coverall_features
            for det in ds_detections
        ]
        helmet_scores = [float(det.wearing_helmet_scores) for det in ds_detections]
        vest_scores = [float(det.wearing_safety_vest_scores) for det in ds_detections]
        cover_scores = [float(det.wearing_coverall_scores) for det in ds_detections]

        extra_informations = [det.extra_information for det in ds_detections]

        data = {
            "class_name": class_names,
            "frame_id": frame_ids,
            "cam_id": cam_ids,
            "detect_time": detect_times,
            "video_url": video_urls,
            "wearing_helmet_features": helmet_feats,
            "wearing_safety_vest_features": vest_feats,
            "wearing_coverall_features": cover_feats,
            "wearing_helmet_scores": helmet_scores,
            "wearing_safety_vest_scores": vest_scores,
            "wearing_coverall_scores": cover_scores,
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
        if len(sv_detections) == 0:
            return []

        detections = []
        xyxy_list = sv_detections.xyxy.tolist()
        confidence_scores = sv_detections.confidence.tolist()
        class_ids = sv_detections.class_id.tolist()
        track_ids = sv_detections.tracker_id.tolist() if sv_detections.tracker_id is not None else [None] * len(xyxy_list)

        data = sv_detections.data
        class_names = data.get("class_name", [""] * len(xyxy_list))
        frame_ids = data.get("frame_id", [0] * len(xyxy_list))
        cam_ids = data.get("cam_id", [""] * len(xyxy_list))
        detect_times = data.get("detect_time", [""] * len(xyxy_list))
        video_urls = data.get("video_url", [""] * len(xyxy_list))

        helmet_feats = data.get("wearing_helmet_features", [None] * len(xyxy_list))
        vest_feats = data.get("wearing_safety_vest_features", [None] * len(xyxy_list))
        cover_feats = data.get("wearing_coverall_features", [None] * len(xyxy_list))

        helmet_scores = data.get("wearing_helmet_scores", [0.0] * len(xyxy_list))
        vest_scores = data.get("wearing_safety_vest_scores", [0.0] * len(xyxy_list))
        cover_scores = data.get("wearing_coverall_scores", [0.0] * len(xyxy_list))

        extra_informations = data.get("extra_informations", [{}] * len(xyxy_list))

        for i in range(len(xyxy_list)):
            try:
                detections.append(
                    cls(
                        msg={
                            "xyxy": xyxy_list[i],
                            "confidence": confidence_scores[i],
                            "class_id": class_ids[i],
                            "class_name": class_names[i],
                            "track_id": track_ids[i],
                            "detect_time": detect_times[i],
                            "wearing_helmet_features": helmet_feats[i],
                            "wearing_safety_vest_features": vest_feats[i],
                            "wearing_coverall_features": cover_feats[i],
                            "wearing_helmet_scores": float(helmet_scores[i]),
                            "wearing_safety_vest_scores": float(vest_scores[i]),
                            "wearing_coverall_scores": float(cover_scores[i]),
                        },
                        frame_id=frame_ids[i],
                        cam_id=cam_ids[i],
                        video_url=video_urls[i],
                        extra_information=extra_informations[i]
                    )
                )
            except Exception as e:
                logger.error(f"Parse sv detection error: {e}")
        return detections
