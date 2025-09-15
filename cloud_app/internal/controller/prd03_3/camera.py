from shapely.geometry import LineString, Point, Polygon
import time
import cv2
import numpy as np
from collections import defaultdict
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.prd03_3.track import Track
from cloud_app.internal.controller.prd03_3.detection import Detection
from cloud_app.internal.pkg.box import iou
import supervision as sv


class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]
    
    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.handled_bboxes = []
        self.fallen_boxes = {}  
        self.ignore_track_ids = []
        self.warned_track_ids = []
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

    # def is_bbox_handled(self, new_bbox):
    #     for old_bbox in self.handled_bboxes:
    #         if iou(old_bbox, new_bbox) >= self.config.get("iou_threshold", 0.75):
    #             return True
    #     return False

    # def is_point_in_polygon(self, point, polygon):
    #     """Kiểm tra một điểm có nằm trong polygon không"""
    #     x, y = point
    #     polygon_array = np.array(polygon, np.int32)
    #     result = cv2.pointPolygonTest(polygon_array, (x, y), False)
    #     return result >= 0  # Trả về True nếu bên trong hoặc trên cạnh

    def event_checking(self, frame_id: int, frame=None):
        """
        Kiểm tra sự kiện box rơi khỏi băng chuyền
        Tất cả cấu hình và khởi tạo được thực hiện trong phương thức này
        """
        # Khởi tạo polygon băng chuyền mỗi khi gọi event_checking
        coords = self.config.get("conveyor_polygon", [])
        conveyor_polygon = Polygon(coords)
        left_edge = LineString([coords[0], coords[1]])   # P1 → P2
        right_edge = LineString([coords[3], coords[2]])  # P4 → P3
        
        # Lấy các cấu hình khác từ config
        box_class_id = self.config.get("box", 1)
        confidence_threshold = self.config.get("confidence_threshold", 0.3)
        edge_threshold = self.config.get("edge_threshold", 5)
        outside_polygon = self.config.get("outside_polygon", [[711, 250], [829, 705], [947, 700], [784, 238]])
        
        event_detections = []
        event_confs = []
        debug_frame = None
        if frame is not None:
            debug_frame = frame.copy()
            
        # Lọc danh sách box tracks
        box_tracks = []
        for track in self.tracked_objects:
            # Bỏ qua các track đã xử lý hoặc không phải là box
            if (track.track_id in self.ignore_track_ids or 
                track.class_id != box_class_id or
                track.detections[-1].confidence < confidence_threshold):
                continue
                
            box_tracks.append(track)
            
            # Vẽ boxes đã rơi lên frame
            if (debug_frame is not None and track.already_fallen):
                detection = track.detections[-1]
                bbox = detection.bbox
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(debug_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                
                # Hiển thị thời gian từ lúc rơi
                if track.fall_frame:
                    time_passed = (frame_id - track.fall_frame) // 30
                    cv2.putText(debug_frame, f"Fall: {time_passed}s", (x1, y1-5), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        
        # Kiểm tra mỗi box track
        for track in box_tracks:
            detection = track.detections[-1]
            bbox = detection.bbox
            tid = track.track_id
            
            # Tính khoảng cách đến cạnh (di chuyển từ update_tracks vào đây)
            bottom_center = detection.get_bottom_center()
            dist_left = left_edge.distance(Point(bottom_center))
            dist_right = right_edge.distance(Point(bottom_center))
            
            # Kiểm tra xem box có rơi không
            box_fallen = (dist_left <= edge_threshold or dist_right <= edge_threshold)
            
            # Kiểm tra xem box có ở ngoài polygon không
            center_point = detection.get_center()
            is_outside = self.is_point_in_polygon(center_point, outside_polygon)
            
            if is_outside and not track.is_outside:
                track.mark_as_outside()
                print(f"[Frame {frame_id}] Box ID {tid} đã nằm ngoài băng chuyền")
            
            # Nếu box rơi và chưa được xử lý
            if box_fallen and not track.already_fallen and not self.is_bbox_handled(bbox):
                # Đánh dấu đã xử lý
                self.handled_bboxes.append(bbox)
                
                # Đánh dấu track rơi
                track.mark_as_fallen(frame_id, int(time.time()))
                
                # Lưu thông tin sự kiện
                self.fallen_boxes[tid] = {
                    "status": "bottom_crossed_edge",
                    "fall_time": track.fall_time,
                    "fall_time_frame": track.fall_frame,
                    "last_bbox": bbox
                }
                
                # Thêm vào sự kiện phát hiện
                event_detections.append([detection])
                event_confs.append(detection.confidence)
                self.warned_track_ids.append(tid)
                
                print(f"[Frame {frame_id}] 🚨 BOX RƠI - TrackID: {tid} - BBOX: {bbox}")
        
        # Debug info mỗi 5 frame
        if frame_id % 5 == 0:
            print(f"********************FRAME {frame_id}**************")
            print(f"Fallen boxes: {len(self.fallen_boxes)}")
            print(f"********************FRAME {frame_id}**************")

        return event_detections, event_confs, debug_frame

    def get_violation_frame(self, track_id: int):
        """Lấy frame vi phạm theo track_id"""
        info = self.fallen_boxes.get(track_id)
        if info:
            return info.get("fall_time_frame")
        return None

    def get_total_violations(self):
        """Trả về tổng số vi phạm"""
        return len(self.fallen_boxes) 