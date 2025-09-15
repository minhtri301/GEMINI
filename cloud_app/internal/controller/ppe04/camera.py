
from typing import Dict
from collections import defaultdict, deque

import faiss
import numpy as np
import supervision as sv

from cloud_app.internal.controller.base.camera import BaseCamera
from cloud_app.internal.controller.ppe00.detection import Detection
from cloud_app.internal.controller.ppe00.track import Track


class Camera(BaseCamera):
    """
    PPE00: xử lý 3 món PPE (Hat, Safety Vest, Coverall)
    - FAISS trên feature từ DS -> score đang đeo (0..1)
    - Smoothing theo track
    - Rule: thiếu mũ hoặc (thiếu cả vest & coverall)
    - CHỈ bắn event khi track vi phạm >= N frame LIÊN TIẾP (config.consecutive_frames, mặc định 2)
    """
    tracked_objects: list[Track]
    ignore_track_ids: list[int]

    def __init__(self, cam_id: str, config: dict) -> None:
        super().__init__(cam_id, config)
        self.tracked_objects: list[Track] = []
        self.ignore_track_ids: list[int] = []
        self.tracker = sv.ByteTrack()

        # NEW: đếm số frame vi phạm liên tiếp theo track_id
        self._vio_streak = defaultdict(int)

        smooth_win = int(self.config["smooth_win"])
        self._buffers = defaultdict(
            lambda: {l: deque(maxlen=smooth_win) for l in PPEEngineFaissOnly.LABELS}
        )

        self._ppe_engine = None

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

    def _ppe(self):
        if self._ppe_engine is None:
            ppe_cfg = self.config.get("ppe", {})
            self._ppe_engine = PPEEngineFaissOnly(
                index_paths=ppe_cfg["index_paths"],
                label_paths=ppe_cfg["label_paths"],
                metric=ppe_cfg.get("metric", "l2"),
                topk=int(ppe_cfg.get("topk", 15)),
            )
        return self._ppe_engine

    @staticmethod
    def _det_features_to_dict(det: Detection) -> Dict[str, np.ndarray]:
        def to_row(x):
            if x is None:
                return None
            arr = np.asarray(x, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            elif arr.ndim > 2:
                arr = arr.reshape(1, -1)
            return arr

        return {
            "Hat": to_row(det.get_helmet_feature()),
            "Safety Vest": to_row(det.get_safety_vest_feature()),
            "Coverall": to_row(det.get_coverall_feature()),
        }

    def _smooth(self, track_id: int, raw_preds: list[int], raw_confs: list[float], min_conf: float):
        buf = self._buffers[track_id]
        preds, confs = [], []
        for i, label in enumerate(PPEEngineFaissOnly.LABELS):
            signed = float(raw_confs[i]) if raw_preds[i] == 1 else -float(raw_confs[i])
            buf[label].append(signed)
            m = float(np.mean(buf[label])) if len(buf[label]) else 0.0
            sm_conf = abs(m)
            sm_pred = 1 if m > 0 else 0
            if sm_conf < min_conf:
                sm_pred = 0
            preds.append(sm_pred)
            confs.append(sm_conf)
        return preds, confs

    def _write_scores_to_detection(self, det: Detection, preds: list[int], confs: list[float]):
        det.wearing_helmet_scores = float(confs[0]) if preds[0] == 1 else 0.0
        det.wearing_safety_vest_scores = float(confs[1]) if preds[1] == 1 else 0.0
        det.wearing_coverall_scores = float(confs[2]) if preds[2] == 1 else 0.0

    def calculate_confident_score(self, track: Track) -> float:
        vals = []
        for det in track.detections[-50:]:
            person_conf = float(det.confidence)
            hat = float(det.get_helmet_score())
            vest = float(det.get_safety_vest_score())
            cover = float(det.get_coverall_score())
            viol = max(1.0 - hat, (1.0 - vest) * (1.0 - cover))
            vals.append(person_conf * viol)
        return (sum(vals) / len(vals)) if vals else 0.0

    def event_checking(self, frame_id: int, frame=None) -> tuple:
        events, confs = [], []

        min_conf = float(self.config["min_conf"])
        xor_vest_cover = bool(self.config["xor_vest_cover"])

        threshold = float(self.config["threshold"])
        min_track_len = int(self.config["min_track_length"])
        disable_repeat = bool(self.config["disable_repeat_per_track"])

        need_k = int(self.config["consecutive_frames"])

        candidates: list[Track] = []
        for tr in self.tracked_objects:
            if (
                tr.track_id in self.ignore_track_ids
                or not tr.detections
                or tr.detections[-1].confidence < 0.5
                or tr.class_name not in self.config["target_class"]
                or len(tr.detections) < min_track_len
            ):
                continue
            candidates.append(tr)

        for tr in candidates:
            det = tr.detections[-1]

            feat_dict = self._det_features_to_dict(det)
            if all((feat_dict[k] is None or feat_dict[k].size == 0) for k in PPEEngineFaissOnly.LABELS):
                self._vio_streak[tr.track_id] = 0
                continue

            raw_preds, raw_confs = self._ppe().predict_from_features(feat_dict)
            preds, confs_m = self._smooth(tr.track_id, raw_preds, raw_confs, min_conf)

            if xor_vest_cover and preds[1] == 1 and preds[2] == 1:
                if confs_m[1] >= confs_m[2]:
                    preds[2] = 0
                else:
                    preds[1] = 0

            self._write_scores_to_detection(det, preds, confs_m)

            if (
                tr.track_id in self.ignore_track_ids
                or tr.track_id in self.warned_track_ids
                or getattr(tr, "already_warning", False)
            ):
                continue

            last_hat_score = float(det.get_helmet_score())
            last_vest_score = float(det.get_safety_vest_score())
            last_cover_score = float(det.get_coverall_score())
            quick_gate = max(1.0 - last_hat_score, (1.0 - last_vest_score) * (1.0 - last_cover_score))
            if quick_gate < 0.5:
                self._vio_streak[tr.track_id] = 0
                continue

            nh = tr.check_not_wearing_helmet(frame_id=frame_id, threshold=threshold)
            nv = tr.check_not_wearing_safety_vest(frame_id=frame_id, threshold=threshold)
            nc = tr.check_not_wearing_coverall(frame_id=frame_id, threshold=threshold)
            violation_now = (nh is True) or ((nv is True) and (nc is True))

            if violation_now:
                self._vio_streak[tr.track_id] += 1
            else:
                self._vio_streak[tr.track_id] = 0
                continue

            if self._vio_streak[tr.track_id] >= need_k:
                events.extend(tr.detections[-50:])
                confs.append(self.calculate_confident_score(tr))

                tr.already_warning = True
                self.warned_track_ids.append(tr.track_id)
                if disable_repeat:
                    self.ignore_track_ids.append(tr.track_id)

                self._vio_streak[tr.track_id] = 0

        return events, confs, frame


class PPEEngineFaissOnly:
    """
    FAISS + label map. Nhận embedding từng món: {"Hat","Safety Vest","Coverall"} -> (1,D)
    Trả:
      - preds: 1 nếu đang đeo/mặc, 0 nếu không
      - confs: độ tách bạch yes/no (0..1)
    """
    LABELS = ["Hat", "Safety Vest", "Coverall"]

    def __init__(self,
                 index_paths: Dict[str, str],
                 label_paths: Dict[str, str],
                 metric: str = "l2",
                 topk: int = 15):
        self.metric, self.topk = metric, int(topk)

        import pickle
        self.indexes, self.label_maps = {}, {}
        for k in self.LABELS:
            self.indexes[k] = faiss.read_index(index_paths[k])
            with open(label_paths[k], "rb") as f:
                lm = pickle.load(f)
            if all(isinstance(kk, str) for kk in lm.keys()):
                lm = {int(kk): vv for kk, vv in lm.items()}
            self.label_maps[k] = lm

    @staticmethod
    def _lab(meta: Dict[str, dict]) -> int:
        if not isinstance(meta, dict):
            return 0
        if "label_id" in meta:
            try:
                return int(meta["label_id"])
            except Exception:
                return 0
        s = str(meta.get("label", "")).lower()
        return 1 if "yes" in s else 0

    def _topk_mean(self, index, labels_map, q: np.ndarray):
        D, I = index.search(q, self.topk)
        D, I = D[0], I[0]
        ys, ns = [], []
        for d, idx in zip(D, I):
            lab = self._lab(labels_map.get(int(idx), {}))
            s = float(max(d, 0.0)) if self.metric == "ip" else 1.0 / (float(d) + 1e-6)
            (ys if lab == 1 else ns).append(s)
        my = float(np.mean(ys)) if ys else 0.0
        mn = float(np.mean(ns)) if ns else 0.0
        conf = abs(my - mn) / (my + mn + 1e-6)
        pred = 1 if my > mn else 0
        return conf, pred

    def predict_from_features(self, features: Dict[str, np.ndarray]):
        preds, confs = [], []
        for k in self.LABELS:
            q = features.get(k)
            if q is None or not isinstance(q, np.ndarray) or q.size == 0:
                preds.append(0)
                confs.append(0.0)
                continue

            q = q.astype(np.float32, copy=False)
            if q.ndim == 1:
                q = q.reshape(1, -1)
            elif q.ndim > 2:
                q = q.reshape(1, -1)

            if self.metric == "ip":
                faiss.normalize_L2(q)

            c, p = self._topk_mean(self.indexes[k], self.label_maps[k], q)
            preds.append(p)
            confs.append(c)
        return preds, confs

