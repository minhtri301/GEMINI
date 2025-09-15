from cloud_app.internal.controller.base.track import BaseTrack
from cloud_app.internal.controller.prd03_3.detection import Detection
from collections import deque

class Track(BaseTrack):
    def __init__(
        self,
        track_id: int,
        class_id: int,
        class_name: str,
        detections: list[Detection] = None,
        confidence_list=None,
        appearance: int = 0,
        start_count_frame: int = 0,
        already_fallen: bool = False,
        is_outside: bool = False,
        fall_frame: int = None,
        fall_time: int = None
    ):
        super().__init__(
            track_id=track_id,
            class_id=class_id,
            class_name=class_name,
            detections=detections,
        )
        self.confidence_list = confidence_list or []
        self.appearance = appearance
        self.start_count_frame = start_count_frame
        self.already_fallen = already_fallen
        self.is_outside = is_outside
        self.fall_frame = fall_frame
        self.fall_time = fall_time

    def update_detection(self, detection: Detection):
        super().update_detection(detection)

    def add_missed_frame(self, frame_id: int):
        super().add_missed_frame(frame_id)

    def reset_miss(self):
        super().reset_miss()
        
    def check_box_fallen(self, edge_threshold=5):
        """
        Kiểm tra xem box có rơi khỏi băng chuyền không.
        Tương tự như check_door_open trong cnt03
        """
        if not self.detections:
            return False
            
        # Kiểm tra detection gần nhất
        last_det = self.detections[-1]
        
        # Nếu box có thông tin khoảng cách đến cạnh
        if hasattr(last_det, 'is_near_edge'):
            return last_det.is_near_edge(threshold=edge_threshold)
            
        # Nếu không, kiểm tra bằng cách so sánh khoảng cách
        if hasattr(last_det, 'get_edge_distance') and last_det.get_edge_distance():
            left_dist, right_dist = last_det.get_edge_distance()
            return left_dist <= edge_threshold or right_dist <= edge_threshold
            
        return False  # Không đủ thông tin để xác định
        
    def mark_as_fallen(self, frame_id, timestamp):
        """Đánh dấu box đã rơi"""
        self.already_fallen = True
        self.fall_frame = frame_id
        self.fall_time = timestamp
        
    def mark_as_outside(self):
        """Đánh dấu box đã ra ngoài băng chuyền"""
        self.is_outside = True

    @staticmethod
    def create(detection: Detection, track_id: int, frame_id: int):
        return Track(
            class_id=detection.class_id,
            class_name=detection.class_name,
            track_id=track_id,
            detections=[detection],
        ) 