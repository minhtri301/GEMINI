# import supervision as sv
# from collections import defaultdict, deque
# import numpy as np

# from cloud_app.internal.controller.base.camera import BaseCamera
# from cloud_app.internal.controller.rsus_open.detection import Detection
# from cloud_app.internal.controller.rsus_open.track import Track

# class Camera(BaseCamera):
#     """
#     RSUS_OPEN: Phát hiện vi phạm khi xe có trạng thái OPEN đi qua line
#     - Sử dụng deque để lưu trữ lịch sử trạng thái
#     - Áp dụng debounce để ổn định trạng thái
#     - Phát hiện vi phạm khi xe có trạng thái OPEN giao với line
#     """
#     tracked_objects: list[Track]
#     ignore_track_ids: list[int]

#     def __init__(self, cam_id: str, config: dict) -> None:
#         super().__init__(cam_id, config)
#         self.tracker = sv.ByteTrack()
#         self.line = config.get("line", None)
#         self.debounce_frames = config.get("debounce_frames", 30)
#         self.consistency_percentage = config.get("consistency_percentage", 0.88)
#         self.classifier_confidence_threshold = config.get("classifier_confidence_threshold", 0.85)
#         self.warned_track_ids = []
#         self.violation_tracks = set()
        
#         self.stats = {
#             "total_frames": 0,
#             "total_detections": 0,
#             "open_count": 0,
#             "close_count": 0,
#             "violations": 0
#         }

#     def update_tracks(
#         self,
#         detections: list[Detection],
#         frame_id: int,
#         video_url: str = None,
#         DetectionType=Detection,
#         TrackType=Track,
#         frame=None, 
#         testing=False,
#     ):
#         return super().update_tracks(
#             detections=detections,
#             frame_id=frame_id,
#             video_url=video_url,
#             TrackType=TrackType,
#             DetectionType=DetectionType,
#             frame=frame,
#             testing=testing,
#         )

#     def event_checking(self, frame_id: int, frame=None) -> tuple:
#         event_detections = []
#         event_confs = []
        
#         self.stats["total_frames"] += 1
#         open_count = 0
#         close_count = 0
        
#         if not self.line or not isinstance(self.line, list) or len(self.line) != 2:
#             return event_detections, event_confs, frame
            
#         p1, p2 = self.line[0], self.line[1]
        
#         for track in self.tracked_objects:
#             # Lấy và cập nhật trạng thái hiện tại của track
#             status = track.get_current_status(
#                 debounce_frames=self.debounce_frames,
#                 consistency_percentage=self.consistency_percentage
#             )
            
#             if status == 1:  # OPEN
#                 open_count += 1
#             else:  # CLOSE
#                 close_count += 1
                
#             # Bỏ qua track đã cảnh báo
#             if track.track_id in self.warned_track_ids:
#                 continue
                
#             # Kiểm tra track có giao với line không
#             bbox = track.bbox
#             if not bbox:
#                 continue
                
#             x1, y1, x2, y2 = map(int, bbox)
            
#             # Kiểm tra giao cắt với line
#             if self._line_intersects_rect(p1, p2, (x1, y1, x2, y2)):
#                 # Nếu trạng thái là OPEN thì đây là vi phạm
#                 if status == 1:
#                     # Thêm vào danh sách vi phạm
#                     self.stats["violations"] += 1
#                     self.violation_tracks.add(track.track_id)
#                     self.warned_track_ids.append(track.track_id)
                    
#                     # Lấy 50 detection gần nhất để báo cáo vi phạm
#                     if track.detections:
#                         event_detections.append(track.detections[-50:])
#                         event_confs.append(track.detections[-1].confidence)
        
#         # Cập nhật thống kê
#         self.stats["open_count"] += open_count
#         self.stats["close_count"] += close_count
#         self.stats["total_detections"] += len(self.tracked_objects)
        
#         return event_detections, event_confs, frame

#     @staticmethod
#     def _segment_intersect(p1, p2, q1, q2):
#         """Kiểm tra hai đoạn thẳng có giao nhau không"""
#         def orient(a, b, c):
#             return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
#         def on_seg(a, b, c):
#             return min(a[0],b[0]) <= c[0] <= max(a[0],b[0]) and min(a[1],b[1]) <= c[1] <= max(a[1],b[1])
#         o1 = orient(p1,p2,q1); o2 = orient(p1,p2,q2)
#         o3 = orient(q1,q2,p1); o4 = orient(q1,q2,p2)
#         if (o1*o2 < 0) and (o3*o4 < 0):
#             return True
#         if o1 == 0 and on_seg(p1,p2,q1): return True
#         if o2 == 0 and on_seg(p1,p2,q2): return True
#         if o3 == 0 and on_seg(q1,q2,p1): return True
#         if o4 == 0 and on_seg(q1,q2,p2): return True
#         return False

#     @classmethod
#     def _line_intersects_rect(cls, p1, p2, rect_xyxy):
#         """Kiểm tra đường thẳng có giao với hình chữ nhật không"""
#         x1, y1, x2, y2 = map(int, rect_xyxy)
#         # Nếu line nằm hoàn toàn trong rect
#         if (x1 <= p1[0] <= x2 and y1 <= p1[1] <= y2) and (x1 <= p2[0] <= x2 and y1 <= p2[1] <= y2):
#             return True
#         # Kiểm tra giao cắt với 4 cạnh
#         r_tl = (x1, y1); r_tr = (x2, y1); r_bl = (x1, y2); r_br = (x2, y2)
#         if cls._segment_intersect(p1,p2, r_tl,r_tr): return True  # top
#         if cls._segment_intersect(p1,p2, r_tr,r_br): return True  # right
#         if cls._segment_intersect(p1,p2, r_br,r_bl): return True  # bottom
#         if cls._segment_intersect(p1,p2, r_bl,r_tl): return True  # left
#         return False
        
#     def get_statistics(self):
#         """Trả về thống kê hiện tại"""
#         return self.stats
        
#     def get_track_status(self, track_id):
#         """Trả về trạng thái của track"""
#         for track in self.tracked_objects:
#             if track.track_id == track_id:
#                 return track.get_current_status(
#                     debounce_frames=self.debounce_frames,
#                     consistency_percentage=self.consistency_percentage
#                 )
#         return 1  # Mặc định là OPEN
        
#     def get_violation_tracks(self):
#         """Trả về danh sách track đã vi phạm"""
#         return self.violation_tracks

