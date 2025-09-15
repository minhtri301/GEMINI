
import supervision as sv
from shapely.geometry import LineString
from shapely.geometry import box as shp_box
from collections import defaultdict, deque
from typing import List, Dict, Optional

from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.rsus_open.track import Track
from cloud_app.internal.controller.rsus_open.detection import Detection
from cloud_app.internal.pkg.box import get_box_center

class Camera(BaseCamera):
    tracked_objects: List[Track]
    ignore_track_ids: List[int]

    def __init__(self, cam_id: str, config: dict):
        super().__init__(cam_id, config)
        self.tracker = sv.ByteTrack()
        self._open_hist: Dict[int, deque] = defaultdict(
            lambda: deque(maxlen=self.config.get("open_debounce_frames", 30))
        )
        self._prev_open: Dict[int, int] = {}  
        self.warned_track_ids: List[int] = []
        if not hasattr(self, "ignore_track_ids"):
            self.ignore_track_ids = []
        
    def update_tracks(
        self,
        detections: List[Detection],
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

    def _is_target_vehicle(self, class_name: str) -> bool:
        cn = (class_name or "").lower().replace(" ", "_")
        return ("waste" in cn) or ("truck" in cn) or (cn == "waste_truck")

    def _moving_enough(self, trk: Track) -> bool:
        if len(trk.detections) < 2:
            return False
        x1a, y1a, x2a, y2a = trk.detections[-2].bbox
        x1b, y1b, x2b, y2b = trk.detections[-1].bbox
        cx_a, cy_a = get_box_center([x1a, y1a, x2a, y2a])
        cx_b, cy_b = get_box_center([x1b, y1b, x2b, y2b])
        dx = cx_b - cx_a
        dy = cy_b - cy_a
        return (dx * dx + dy * dy) ** 0.5 >= self.config.get("motion_threshold_pixels", 2.0)

    def _intersects_line(self, bbox_xyxy) -> bool:
        _line_geom = LineString(self.config.get("rule_line_points"))
        if self._line_geom is None:
            return False
        x1, y1, x2, y2 = map(float, bbox_xyxy)
        rect = shp_box(x1, y1, x2, y2)
        return rect.intersects(self._line_geom)

    def _debounce_open(self, tid: int, is_open_sample: Optional[int]) -> int:
        if is_open_sample is not None:
            self._open_hist[tid].append(1 if is_open_sample else 0)

        prev = self._prev_open.get(tid, 0)
        hist = self._open_hist[tid]

        if len(hist) < self.config.get("open_debounce_frames", 30):
            cur = prev
        else:
            open_cnt = hist.count(1)
            close_cnt = hist.count(0)
            need = int(round(self.config.get("open_debounce_frames", 30) * self.config.get("open_consistency", 0.88)))
            if open_cnt >= need:
                cur = 1
            elif close_cnt >= need:
                cur = 0
            else:
                cur = prev

        self._prev_open[tid] = cur
        return cur

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        event_detections = []
        event_confs = []

        any_open_effective = False

        for trk in self.tracked_objects:
            tid = trk.track_id

            if tid in self.ignore_track_ids:
                continue
            if not self._is_target_vehicle(trk.class_name):
                continue
            if len(trk.detections) < self.config.get("min_track_length", 40):
                continue
            if trk.detections[-1].confidence < self.config.get("confidence_threshold", 0.6):
                continue

            bbox = trk.detections[-1].bbox

            is_open_sample = None
            sample_conf = 0.0
            if hasattr(self, "classify_tailgate_func") and callable(self.classify_tailgate_func) and frame is not None:
                try:
                    is_open, cconf = self.classify_tailgate_func(frame, bbox)
                    if cconf >= self.config.get("classifier_confidence_threshold", 0.85):
                        is_open_sample = 1 if is_open else 0
                        sample_conf = cconf
                except Exception:
                    pass 

            open_eff = self._debounce_open(tid, is_open_sample)
            moving = self._moving_enough(trk)
            intersects = self._intersects_line(bbox)
            print(f"[DEBUG][Track {tid}] open_eff={open_eff} (debounced), moving={moving}, intersects={intersects}, confidence={trk.detections[-1].confidence:.2f}")
            any_open_effective = any_open_effective or (open_eff == 1)

            violation = (open_eff == 1) and moving and intersects
            if violation:
                if tid not in self.warned_track_ids:
                    self.warned_track_ids.append(tid)
                event_detections.append(trk.detections[-50:])
                event_confs.append(trk.detections[-1].confidence)

        self.effective_open_any = any_open_effective
        return event_detections, event_confs, frame

