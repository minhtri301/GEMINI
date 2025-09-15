import supervision as sv
from shapely.geometry import Point, Polygon
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.rz01.track import Track
from cloud_app.internal.controller.rz01.detection import Detection

class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict):
        super().__init__(cam_id, config)
        self.helmet_status = {}  
        self.warned_track_ids = []  
        self.active_persons = set()
        self.missing_frames = {}
        self.tracker = sv.ByteTrack()
        self.light_off_counter = 0
        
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
        event_detections = []
        event_conf = []
        light_status = self.light_status if hasattr(self, 'light_status') else []
        has_blue_helmet_func = self.has_blue_helmet_func if hasattr(self, 'has_blue_helmet_func') else (lambda f, b: False)
        polygon = self.config.get("polygon")
        any_light_on = any(light_status)
        confirm_frames = self.config.get("light_off_confirm_frames", 60)
        if any_light_on:
            self.light_off_counter = 0
        else:
            self.light_off_counter += 1
        effective_light_on = any_light_on or (self.light_off_counter < confirm_frames)
        self.effective_light_on = effective_light_on
        for track in self.tracked_objects:
            tid = track.track_id
            if tid in self.ignore_track_ids:
                continue 
            if track.class_name.lower() != "person":
                continue
            if len(track.detections) < self.config.get("min_track_length", 30):
                continue  
            if track.detections[-1].confidence < self.config.get("confidence_threshold", 0.7):
                continue
            bbox = track.detections[-1].bbox
            wearing_blue = has_blue_helmet_func(frame, bbox)
            
            if wearing_blue:
                self.helmet_status[tid] = self.config.get("helmet_persist_frames", 30)
            else:
                if tid not in self.helmet_status:
                    self.helmet_status[tid] = 0
                else:
                    self.helmet_status[tid] = max(0, self.helmet_status[tid] - 1)
            
            helmet_ok = self.helmet_status.get(tid, 0) > 0
            x1, y1, x2, y2 = bbox
            centroid = (int((x1 + x2) / 2), int((y1 + y2) / 2))
            in_polygon = False
            if polygon is not None:
                in_polygon = Polygon(polygon).contains(Point(centroid))
            warned = tid in self.warned_track_ids
            
            violation = effective_light_on and in_polygon and not helmet_ok
                
            if violation:
                if not warned:
                    self.warned_track_ids.append(tid)
                    self.ignore_track_ids.append(tid)
                    event_detections.append(track.detections[-50:])
                    event_conf.append(track.detections[-1].confidence)
                    light_status_text = "ON" if effective_light_on else "OFF"
                    helmet_status_text = "blue" if helmet_ok else "not blue"
                    print(f"[VIOLATION] Frame {frame_id} | TrackID: {tid} | BBox: ({x1},{y1},{x2},{y2}) | Helmet: {helmet_status_text} | Light: {light_status_text}")
        return event_detections, event_conf, frame

   