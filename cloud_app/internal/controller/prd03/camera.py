import supervision as sv
from shapely.geometry import LineString, Point, Polygon
import time
import cv2
import numpy as np
from collections import defaultdict
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.prd03.track import Track
from cloud_app.internal.controller.prd03.detection import Detection
from cloud_app.internal.pkg.geometry import iou


class Camera(BaseCamera):
    tracked_objects: list[Track]
    ignore_track_ids: list[int]
    
    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.box_status = {}
        self.handled_bboxes = []
        self.lst_count_time_box = {}
        self.frame_fall = None
        self.out_side_ids = defaultdict(int)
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

    def get_box_bottom_center(self, bbox):
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        bottom_y = y2
        return (center_x, bottom_y)

    def is_bbox_handled(self, new_bbox):
        for old_bbox in self.handled_bboxes:
            if iou(old_bbox, new_bbox) >= self.config.get("iou_threshold", 0.75):
                return True
        return False

    def event_checking(self, frame_id: int, frame=None):
        coords = self.config["conveyor_polygon"]
        left_edge = LineString([coords[0], coords[1]])   # P1 → P2
        right_edge = LineString([coords[3], coords[2]]) 
        event_detections = []
        event_conf = []
        frame_1 = frame.copy()
        for track in self.tracked_objects:
            if self.frame_fall is not None and frame_id - self.frame_fall <= 40:
                if track.track_id in list(self.out_side_ids.keys()) and self.out_side_ids[track.track_id] - self.frame_fall <= 40:
                    self.lst_count_time_box[track.track_id] = {
                        "status": "bottom_crossed_edge",
                        "fall_time": int(time.time()),
                        "fall_time_frame": frame_id
                    }
            if frame_id > 130 and track.track_id in list(self.lst_count_time_box.keys()) and track.track_id in list(self.out_side_ids.keys()):
                detection = track.detections[-1]
                bbox = detection.bbox
                x1, y1, x2, y2 = bbox
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            if hasattr(self, "ignore_track_ids") and track.track_id in self.ignore_track_ids:
                continue
            if track.class_name not in self.config["target_class"]:
                continue
            if track.detections[-1].confidence < self.config["confidence_threshold"]:
                continue

            detection = track.detections[-1]
            bbox = detection.bbox
            x1, y1, x2, y2 = bbox
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            tid = track.track_id
            if tid not in self.out_side_ids and self.is_box_inside_polygon(x1,y1,x2,y2,self.config["ouside"]):
                self.out_side_ids[tid] = frame_id
            bottom_center = Point(self.get_box_bottom_center(bbox))
            dist_left = left_edge.distance(bottom_center)
            dist_right = right_edge.distance(bottom_center)

            if (dist_left <= self.config["edge_threshold"] or dist_right <= self.config["edge_threshold"]) and not self.is_bbox_handled(bbox):
                self.handled_bboxes.append(bbox)
                self.box_status[tid] = {
                    "status": "bottom_crossed_edge",
                    "fall_time": int(time.time()),
                    "fall_time_frame": frame_id,
                    "last_bbox": bbox
                }
                
                self.frame_fall = frame_id
                event_detections.append([detection])
                event_conf.append(detection.confidence)

            self.box_status.setdefault(tid, {})
            self.box_status[tid]["last_bbox"] = bbox

        return event_detections, frame_1, frame

    def get_violation_frame(self, track_id: int):
        info = self.box_status.get(track_id)
        if info:
            return info.get("fall_time_frame")
        return None

    def get_total_violations(self):
        return len(self.handled_bboxes)
    
    def is_box_inside_polygon(self, x1, y1, x2, y2, polygon):
        x = (x1+x2)//2
        y = (y1+y2)//2
        result = cv2.pointPolygonTest(np.array(polygon, np.int32), (x, y), False)
        return result >= 0  # Returns True if inside or on the edge