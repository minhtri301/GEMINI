from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.ppe.detection import Detection
from cloud_app.internal.controller.ppe.track import Track
from cloud_app.common.uts_warehouse import is_person


class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.tracked_objects = []
        self.ignore_track_ids = []
        self.warned_track_ids = []

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        
        event_detections = []
        event_conf = []

        for track in self.tracked_objects:
            if track.track_id in self.ignore_track_ids:
                continue
            if not is_person(track.class_name):
                continue
            if track.detections[-1].confidence < self.config.get("confidence_threshold", 0.5):
                continue

            detection = track.detections[-1]

            if 'par_attributes' in detection.msg:
                attrs = detection.msg['par_attributes']

                not_wearing_helmet = not attrs.get('wearing_hat', True)
                not_wearing_vest = not attrs.get('wearing_vest', True)

                track.not_wearing_helmet = not_wearing_helmet
                track.not_wearing_vest = not_wearing_vest

                if not_wearing_helmet or not_wearing_vest:
                    track.violent_count += 1
                    if track.violent_count > self.config.get("violent_count", 2):
                        if track.track_id not in self.warned_track_ids:
                            track.already_warning = True
                            self.warned_track_ids.append(track.track_id)
                            self.ignore_track_ids.append(track.track_id)

                            event_detections.append(detection)
                            event_conf.append(detection.confidence)

        return event_detections, event_conf, frame
