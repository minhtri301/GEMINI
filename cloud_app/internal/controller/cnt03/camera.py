
import supervision as sv
from shapely.geometry import Point, Polygon
from loguru import logger
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.cnt03.detection import Detection
from cloud_app.internal.controller.cnt03.track import Track
from cloud_app.internal.pkg.utils_geometry import segments_intersect

class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.box_tracks = []
        self.door_tracks = []
        self.tracked_objects = []
        self.ignore_track_ids: list[int] = []
        self.warned_track_ids: list[int] = []
        self.tracker = sv.ByteTrack()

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

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        self.box_tracks = []
        self.door_tracks = []

        for track in self.tracked_objects:
            if (
                track.track_id in self.ignore_track_ids
                or track.detections[-1].confidence < 0.5
            ):
                continue
            if track.class_name == "door":
                self.door_tracks.append(track)
            elif track.class_name == "box":
                self.box_tracks.append(track)

        event_detections = []
        event_confs = []

        for zone_config in self.config["line"]:
            counting_line = zone_config["counting_line"]
            door_zone = zone_config["door_zone"]
            polygon = Polygon(door_zone)

            door_open = any(
                polygon.contains(Point(door_track.detections[-1].get_center())) and
                door_track.check_door_open(self.config.get("door_score_threshold", 0.5))
                for door_track in self.door_tracks
            )

            if not door_open:
                continue

            for track in self.box_tracks:
                if (
                    track.track_id in self.ignore_track_ids
                    or track.track_id in self.warned_track_ids
                    or track.already_warning
                ):
                    continue

                if len(track.detections) < self.config.get("min_track_length", 5):
                    continue

                point1 = track.detections[-1].get_center()
                point2 = track.detections[-5].get_center()

                if segments_intersect(counting_line, [point1, point2]):
                    track.already_warning = True
                    self.ignore_track_ids.append(track.track_id)
                    self.warned_track_ids.append(track.track_id)

                    event_detections.append(track.detections[-1])
                    event_confs.append(track.detections[-1].confidence)
                    break  

        return event_detections, event_confs, frame
    
    ##
    def build_detection_rule_infos(self, event_name, detections):
        if event_name == "COUNT_BOX":
            if not detections:
                return []

            opening_time = detections[0].extra_information.get("startTime", "Unknown")
            closing_time = detections[-1].extra_information.get("endTime", "Unknown")
            conveyor_id = detections[-1].extra_information.get("conveyorId", "Unknown")
            number_of_boxes = len(detections)

            details = (
                f"Conveyor ID: [{conveyor_id}], "
                f"Opening time: [{opening_time}], "
                f"Closing time: [{closing_time}], "
                f"Number of boxes: [{number_of_boxes}]"
            )
            params = {
                "conveyorId": conveyor_id,
                "openingTime": opening_time,
                "closingTime": closing_time,
                "numberOfBoxes": number_of_boxes
            }

            return [{
                "detectionRuleCode": event_name,
                "details": details,
                "params": json.dumps(params)
            }]
        return []