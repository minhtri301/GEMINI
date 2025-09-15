import supervision as sv
from typing import List
from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.mhe06.track import Track
from cloud_app.internal.controller.mhe06.detection import Detection

class Camera(BaseCamera):
    tracked_objects: List[Track]
    ignore_track_ids: List[int]

    def __init__(self, cam_id: str, config: dict):
        super().__init__(cam_id, config)
        self.tracker = sv.ByteTrack()
        self._active_violation_pairs = set()
        self.last_distance_pairs = []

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

    @staticmethod
    def _pair_id(a: int, b: int):
        return (a, b) if a < b else (b, a)

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        event_detections = []
        event_conf = []
        self.last_distance_pairs = []

        valid_tracks = []
        min_len = int(self.config.get("min_track_length", 5))
        conf_thres = float(self.config.get("confidence_threshold", 0.25))
        target_classes = [c.lower() for c in self.config.get("target_class", [])]

        for trk in self.tracked_objects:
            if trk.track_id in getattr(self, "ignore_track_ids", []):
                continue
            if not trk.class_name:
                continue
            if trk.class_name.lower() not in target_classes:
                continue
            if len(trk.detections) < min_len:
                continue
            if trk.detections[-1].confidence < conf_thres:
                continue
            valid_tracks.append(trk)

        if len(valid_tracks) < 2:
            alive_ids = {t.track_id for t in self.tracked_objects}
            self._active_violation_pairs = {
                pid for pid in self._active_violation_pairs if pid[0] in alive_ids and pid[1] in alive_ids
            }
            return event_detections, event_conf, frame

        w, h = self.config.get("cam_resolution", [1920, 1080])
        cx, cy = self.config.get("principal_point", [w / 2.0, h / 2.0])
        f_mm = float(self.config.get("focal_length_mm", 4.1))
        px_mm = float(self.config.get("pixel_size_mm", 0.001))
        f_px = f_mm / max(1e-9, px_mm)
        H_ft = float(self.config.get("default_vehicle_height_ft", 4.92))
        thr_ft = float(self.config.get("violation_distance_ft", 10.0))
        violation_when_lt = bool(self.config.get("violation_when_lt", True))  # < ngưỡng → vi phạm
        min_fire_conf = float(self.config.get("min_violation_confidence", 0.7))

        def world_xyz_feet(bbox):
            x1, y1, x2, y2 = bbox
            h_img = max(1.0, float(y2 - y1))
            Z = (f_px * H_ft) / h_img
            u = 0.5 * (x1 + x2)
            v = float(y2)
            X = (u - cx) * Z / f_px
            Y = (v - cy) * Z / f_px
            return X, Y, Z

        emitted_rep_ids = set() 
        pairs = []

        id2trk = {t.track_id: t for t in valid_tracks}

        for i in range(len(valid_tracks)):
            for j in range(i + 1, len(valid_tracks)):
                ti, tj = valid_tracks[i], valid_tracks[j]
                Xi, Yi, Zi = world_xyz_feet(ti.detections[-1].bbox)
                Xj, Yj, Zj = world_xyz_feet(tj.detections[-1].bbox)
                d = ((Xi - Xj) ** 2 + (Yi - Yj) ** 2 + (Zi - Zj) ** 2) ** 0.5

                is_violation = (d < thr_ft) if violation_when_lt else (d > thr_ft)
                pairs.append({
                    "track_id1": ti.track_id, "track_id2": tj.track_id,
                    "bbox1": ti.detections[-1].bbox, "bbox2": tj.detections[-1].bbox,
                    "distance_feet": float(d), "is_violation": bool(is_violation),
                })

                pid = self._pair_id(ti.track_id, tj.track_id)

                if is_violation:
                    if pid not in self._active_violation_pairs:
                        rep_tid = pid[0]
                        rep_trk = id2trk.get(rep_tid)
                        if rep_trk and len(rep_trk.detections) > 0:
                            last_det = rep_trk.detections[-1]
                            if last_det.confidence >= min_fire_conf:
                                if rep_tid not in emitted_rep_ids:
                                    emitted_rep_ids.add(rep_tid)
                                    event_detections.append(rep_trk.detections[-50:])
                                    event_conf.append(last_det.confidence)
                        self._active_violation_pairs.add(pid)
                else:
                    if pid in self._active_violation_pairs:
                        self._active_violation_pairs.remove(pid)

        self.last_distance_pairs = pairs
        alive_ids = {t.track_id for t in self.tracked_objects}
        self._active_violation_pairs = {
            pid for pid in self._active_violation_pairs if pid[0] in alive_ids and pid[1] in alive_ids
        }

        return event_detections, event_conf, frame
