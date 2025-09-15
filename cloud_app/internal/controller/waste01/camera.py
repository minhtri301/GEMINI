from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.waste01.detection import Detection
from cloud_app.internal.controller.waste01.track import Track
from collections import defaultdict
from shapely.geometry import LineString, box
import supervision as sv
from loguru import logger

class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.tracker = sv.ByteTrack()
        
        # Cấu hình
        self.line = config.get("line", None)
        self.classifier_confidence_threshold = config.get("classifier_confidence_threshold", 0.85)
        self.min_frames_open_close = int(config.get("min_frames_open_close", 30))
        self.target_class = config.get("target_class", ["waste"])
        
        # Trạng thái
        self._status_streak = defaultdict(int)   # track_id -> consecutive frame count for current status
        self._last_status = {}                   # track_id -> last status (0/1)
        
        # Danh sách các track đã cảnh báo
        self.warned_track_ids = []
        self.violation_tracks = set()
        
        # Thống kê
        self.stats = {
            "total_frames": 0,
            "total_detections": 0,
            "open_count": 0,
            "close_count": 0,
            "violations": 0
        }
        
        # Tạo LineString từ line config
        if self.line and isinstance(self.line, list) and len(self.line) == 2:
            self.rule_line_geom = LineString([(float(x), float(y)) for (x,y) in self.line])
        else:
            self.rule_line_geom = None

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
        # Không sửa đổi hàm này theo yêu cầu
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
        """
        Kiểm tra vi phạm: xe có trạng thái OPEN giao với line
        Sử dụng logic streak thay vì debounce
        """
        event_detections = []
        event_confs = []
        
        # Cập nhật thống kê
        self.stats["total_frames"] += 1
        self.stats["total_detections"] += len(self.tracked_objects)
        
        # Kiểm tra line có hợp lệ không
        if not self.rule_line_geom:
            return event_detections, event_confs, frame
        
        # Duyệt qua các track
        for track in self.tracked_objects:
            # Bỏ qua track đã cảnh báo
            if track.track_id in self.warned_track_ids:
                continue
                
            # Bỏ qua track không thuộc target_class
            if track.class_name not in self.target_class:
                continue
                
            # Kiểm tra track có detection không
            if not track.detections:
                continue
                
            # Lấy detection mới nhất
            last_det = track.detections[-1]
            tid = track.track_id
            
            # Kiểm tra confidence của classifier
            conf = last_det.get_status_confidence() if hasattr(last_det, "get_status_confidence") else 0.0
            if conf < self.classifier_confidence_threshold:
                self._status_streak[tid] = 0
                self._last_status.pop(tid, None)
                continue
                
            # Lấy trạng thái hiện tại (1=OPEN, 0=CLOSE)
            curr = int(last_det.openclose_cid) if hasattr(last_det, "openclose_cid") else 1
            
            # Cập nhật streak
            if self._last_status.get(tid) == curr:
                self._status_streak[tid] += 1
            else:
                self._last_status[tid] = curr
                self._status_streak[tid] = 1
                
            # Kiểm tra streak đã đủ dài chưa
            if self._status_streak[tid] < self.min_frames_open_close:
                continue  # chưa ổn định
                
            # Trạng thái ổn định
            status = curr
            
            # Cập nhật thống kê
            if status == 1:  # OPEN
                self.stats["open_count"] += 1
            else:  # CLOSE
                self.stats["close_count"] += 1
            
            # Kiểm tra track có giao với line không
            bbox = track.bbox
            if not bbox:
                continue
                
            x1, y1, x2, y2 = map(int, bbox)
            
            # Kiểm tra giao cắt với line sử dụng shapely
            intersects = self.bbox_intersects_line((x1, y1, x2, y2))
            
            # Debug log
            logger.debug(f"[waste01] tid={tid} conf={conf:.2f} curr={curr} streak={self._status_streak[tid]} " +
                        f"stable={self._status_streak[tid]>=self.min_frames_open_close} intersects={intersects}")
            
            # Kiểm tra vi phạm: status == OPEN và giao với line
            if status == 1 and intersects:
                # Thêm vào danh sách vi phạm
                self.stats["violations"] += 1
                self.violation_tracks.add(tid)
                self.warned_track_ids.append(tid)
                # Lấy tất cả detection gần đây để báo cáo vi phạm
                event_detections.append(track.detections[-50:])
                event_confs.append(track.detections[-1].confidence)
                
                logger.info(f"[waste01] Violation detected: track_id={tid}, bbox={bbox}")
        
        return event_detections, event_confs, frame

    def bbox_intersects_line(self, bbox):
        """Kiểm tra bbox có giao với line không sử dụng shapely"""
        x1, y1, x2, y2 = bbox
        bbox_shape = box(x1, y1, x2, y2)
        return bbox_shape.intersects(self.rule_line_geom)
        
    def get_statistics(self):
        """Trả về thống kê hiện tại"""
        return self.stats
        
    def get_track_status(self, track_id):
        """Trả về trạng thái của track"""
        if self._status_streak.get(track_id, 0) >= self.min_frames_open_close:
            return self._last_status.get(track_id, 1)  # Trả về trạng thái ổn định
        return 1  # Mặc định là OPEN nếu chưa ổn định
        
    def get_violation_tracks(self):
        """Trả về danh sách track đã vi phạm"""
        return self.violation_tracks