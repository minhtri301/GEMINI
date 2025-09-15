from cloud_app.internal.controller.base.track import BaseTrack
from cloud_app.internal.controller.ppe01_helmet.detection import Detection


class Track(BaseTrack):
    def __init__(
        self,
        track_id: int,
        class_id: int,
        class_name: str,
        detections: list[Detection] = [],
        violent_count: int = 0,
    ):
        super().__init__(
            track_id=track_id,
            class_id=class_id,
            class_name=class_name,
            detections=detections,
            violent_count=violent_count,
        )
        self.helmet_score = 0.0
        self.wearing_helmet = False

    def update_detection(self, detection: Detection):
        super().update_detection(detection)

    def add_missed_frame(self, frame_id: int):
        super().add_missed_frame(frame_id)

    def reset_miss(self):
        super().reset_miss()
        
    def check_helmet_compliance(self, frame_id: int, threshold=0.9):
        if not self.detections:
            self.helmet_score = 0.0
            return False
        # Lấy detection mới nhất
        last_det = self.detections[-1]
        self.helmet_score = last_det.get_helmet_score()
        
        # Kiểm tra điểm số với ngưỡng
        self.wearing_helmet = self.helmet_score >= threshold
        
        # Trả về True nếu vi phạm (không đội mũ)
        return not self.wearing_helmet

    @classmethod
    def create(cls, detection: Detection, track_id: int, frame_id: int):
        return cls(
            class_id=detection.class_id,
            class_name=detection.class_name,
            track_id=track_id,
            detections=[detection],
        )

