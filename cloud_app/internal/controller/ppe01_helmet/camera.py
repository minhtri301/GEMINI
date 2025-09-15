import supervision as sv
from loguru import logger
import cv2

from cloud_app.common.uts_warehouse import is_person
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.ppe01_helmet.detection import Detection
from cloud_app.internal.controller.ppe01_helmet.track import Track

class Camera(BaseCamera):
    tracked_objects: list[Track]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.person_tracks = []
        self.tracked_objects = []
        self.tracker = sv.ByteTrack()
        self.ignore_track_ids = []
        self.warned_track_ids = []

    def update_tracks(
        self,
        detections: list[Detection],
        frame_id: int,
        video_url: str = None,
        TrackType=Track,
        DetectionType=Detection,
        frame=None,
        testing=False,
        draw_tracks=False,
    ):
        display_frame = super().update_tracks(
            detections=detections,
            frame_id=frame_id,
            video_url=video_url,
            TrackType=TrackType,
            DetectionType=DetectionType,
            frame=frame,
            testing=testing,
        )
        
        return display_frame

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        violation_counter = {}
        persistent_violations = set()
        violation_threshold = 20

        for track_obj in self.tracked_objects:
            if track_obj.detections[-1].confidence < self.config.get("confidence_threshold", 0.7):
                continue
                
            if is_person(track_obj.class_name):
                self.person_tracks.append(track_obj)

        event_detections = []
        violation_confs = []
        
        for person_track in self.person_tracks:
            track_id = person_track.track_id
            threshold = self.config.get("threshold", 0.7)
            helmet_score = person_track.helmet_score
            is_helmet_violation = person_track.check_helmet_compliance(
                frame_id=frame_id, 
                threshold=threshold
            )
            if is_helmet_violation:
                violation_counter[track_id] = violation_counter.get(track_id, 0) + 1
                
                if violation_counter[track_id] >= violation_threshold:
                    persistent_violations.add(track_id)
                
                person_track.violent_count += 1
                
                event_detections.append(person_track.detections[-1])
                person_conf = person_track.detections[-1].confidence
                conf_score = person_conf * (1.0 - helmet_score)
                violation_confs.append(conf_score)
            else:
                if track_id not in persistent_violations:
                    violation_counter[track_id] = 0
                person_track.violent_count = 0
                
        
        return event_detections, violation_confs, frame
