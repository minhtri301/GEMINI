from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.hm09.detection import Detection
from cloud_app.internal.controller.hm09.track import Track

class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.active_persons = set()
        self.missing_frames = {}  
        self.last_event_frame = -1000 

    def update_tracks(
        self,
        detections: list[Detection],
        frame_id: int,
        video_url: str = None,
        DetectionType=Detection,
        TrackType=Track,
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
        event_confs = []
        min_event_interval = self.config["min_event_interval"]
        
        for track_id in self.active_persons: 
            if track_id not in self.missing_frames: 
                self.missing_frames[track_id] = 0 
            self.missing_frames[track_id] += 1 
        
        valid_persons_found = False
        valid_detections = []
        valid_confidences = []
        
        for track in self.tracked_objects:
            if (track.detections[-1].confidence < self.config["confidence_threshold"] or 
                track.class_name not in self.config["target_class"]):
                continue
            if len(track.detections) < self.config.get("min_track_length", 20):
                continue
            track_id = track.track_id
            self.missing_frames[track_id] = 0 
            
            if track_id not in self.active_persons: 
                self.active_persons.add(track_id)
            valid_persons_found = True
            valid_detections.append(track.detections[-1])
            
            recent_scores = []
            for det in track.detections[-50:]:
                recent_scores.append(det.confidence)
            avg_confidence = sum(recent_scores) / len(recent_scores)
            valid_confidences.append(avg_confidence)
        
        if valid_persons_found and (frame_id - self.last_event_frame >= min_event_interval):
            event_detections = valid_detections
            event_confs = valid_confidences
            self.last_event_frame = frame_id
            
        for track_id in list(self.missing_frames.keys()):
            if (track_id in self.active_persons and self.missing_frames[track_id] >= self.config["max_miss"]):
                self.ignore_track_ids.append(track_id)
                self.active_persons.discard(track_id)
                self.missing_frames.pop(track_id, None)
         
        return event_detections, event_confs, frame