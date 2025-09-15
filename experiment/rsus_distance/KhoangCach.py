# -*- coding: utf-8 -*-
"""
Single-file pipeline (không classifier):
YOLO (Ultralytics .pt) -> Rule10ftVehicleDistance (3D distance) -> render video

Rule theo mô tả:
- "Dưới 10ft là hợp lệ, LỚN HƠN 10ft là vi phạm"

Nếu muốn ngược lại (<10ft là vi phạm), đổi RULE_GREATER_THAN_IS_VIOLATION = False
"""

import os, time, math
import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from ultralytics import YOLO

# =========================
# CONFIG
# =========================
YOLO_PT_PATH   = "/content/yolo11m_best.pt"
VIDEO_PATH     = "/content/drive/MyDrive/WasteConnection/Video/Input/10ft distance.mp4"
OUTPUT_PATH    = "/content/drive/MyDrive/WasteConnection/Video/Output"

# YOLO
CONF_THRES       = 0.25
TARGET_CLASS_IDS: Optional[List[int]] = None   # None = để YOLO detect tất cả
MAX_DET_PER_FRAME = 50

# Rule10ft (feet)
FOCAL_LENGTH_MM = 4.1               # tiêu cự (mm)
PIXEL_SIZE_MM   = 0.001             # giả định kích thước 1 pixel = 0.001 mm
DEFAULT_VEHICLE_HEIGHT_FT = 4.92    # ~1.5 m
MAX_VALID_DISTANCE_FT    = 10.0     # >10ft là VI PHẠM
RULE_GREATER_THAN_IS_VIOLATION = True  # True: >thr vi phạm; False: <thr vi phạm

# Vẽ
DRAW_FPS = True
DRAW_ALL_PAIR_LINES = True  # vẽ mọi cặp (xanh/đỏ). Nếu False chỉ vẽ cặp vi phạm.

# =========================
# Helpers
# =========================
def ensure_out_path(video_in: str, out_path: str) -> str:
    if out_path.endswith(os.sep) or os.path.isdir(out_path):
        os.makedirs(out_path, exist_ok=True)
        base = os.path.splitext(os.path.basename(video_in))[0]
        return os.path.join(out_path, f"{base}_rule10ft.mp4")
    root, ext = os.path.splitext(out_path)
    if ext.lower() not in [".mp4", ".avi", ".mkv", ".mov"]:
        out_path = root + ".mp4"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    return out_path

def pick_vehicle_classnames(model_names: Dict[int, str]) -> List[str]:
    vehicle_keywords = [
        "car", "truck", "bus", "van", "suv", "pickup", "jeep",
        "motor", "motorcycle", "motorbike", "bike", "bicycle",
        "trailer", "vehicle"
    ]
    keep = set()
    for _id, name in model_names.items():
        n = name.lower()
        if any(kw in n for kw in vehicle_keywords):
            keep.add(n)
    if not keep:  # nếu dataset chỉ có xe
        keep = set(n.lower() for n in model_names.values())
    return sorted(list(keep))

def yolo_to_rule_detections(xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray, id2name: Dict[int, str]) -> List[Dict]:
    dets = []
    for (x1, y1, x2, y2), c, k in zip(xyxy.astype(int), conf.astype(float), cls.astype(int)):
        dets.append({
            "label": id2name.get(k, str(k)).lower(),
            "confidence": float(c),
            "bbox": [int(x1), int(y1), int(x2), int(y2)]
        })
    return dets

def draw_violation_overlay(vis: np.ndarray, result: Dict, color_ok=(0,200,0), color_violate=(0,0,255)) -> None:
    pairs = result.get("distance_pairs", [])
    for pair in pairs:
        b1 = pair['vehicle1']['bbox']; b2 = pair['vehicle2']['bbox']
        p1 = (int((b1[0]+b1[2])//2), int(b1[3]))
        p2 = (int((b2[0]+b2[2])//2), int(b2[3]))
        dist_ft = pair['distance_feet']
        is_valid = pair['is_valid']
        color = color_ok if is_valid else color_violate
        if DRAW_ALL_PAIR_LINES or not is_valid:
            cv2.line(vis, p1, p2, color, 2, cv2.LINE_AA)
            mid = ((p1[0]+p2[0])//2, (p1[1]+p2[1])//2)
            txt = f"{dist_ft:.1f} ft"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(vis, (mid[0]-tw//2-4, mid[1]-th-8), (mid[0]+tw//2+4, mid[1]+4), color, -1)
            cv2.putText(vis, txt, (mid[0]-tw//2, mid[1]-2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2, cv2.LINE_AA)

# =========================
# Rule10ftVehicleDistance (self-contained)
# =========================
@dataclass
class SimpleObject3D:
    """Ước lượng toạ độ 3D (feet) từ bbox + thông số camera (pinhole)."""
    bbox: List[int]       # [x1,y1,x2,y2] (px)
    f_px: float           # focal length (pixel)
    cx: float             # principal point x (px)
    cy: float             # principal point y (px)
    real_height_ft: float # chiều cao thực (feet)

    def world_coords_feet(self) -> Tuple[float, float, float]:
        # h_img = f * H / Z -> Z = f * H / h_img
        x1,y1,x2,y2 = self.bbox
        h_px = max(1.0, float(y2 - y1))
        Z_ft = (self.f_px * self.real_height_ft) / h_px
        u = 0.5 * (x1 + x2)
        v = float(y2)  # chân bbox
        X_ft = (u - self.cx) * Z_ft / self.f_px
        Y_ft = (v - self.cy) * Z_ft / self.f_px
        return (X_ft, Y_ft, Z_ft)

class Rule10ftVehicleDistance:
    """
    Kiểm tra khoảng cách giữa các cặp xe bằng ước lượng 3D từ bbox.
    Theo mô tả: dưới 10ft là HỢP LỆ, lớn hơn 10ft là VI PHẠM.
    """
    def __init__(self):
        self.camera_config = {
            "focal_length_mm": FOCAL_LENGTH_MM,
            "pixel_size_mm": PIXEL_SIZE_MM,
            "principal_point": [640.0, 480.0],
            "default_vehicle_height_ft": DEFAULT_VEHICLE_HEIGHT_FT
        }
        self.distance_config = {"max_valid_distance": MAX_VALID_DISTANCE_FT}
        self.detection_config = {"min_confidence": CONF_THRES}
        self.vehicle_classes: List[str] = []  # danh sách tên lớp (lower-case)
        self.evidence = {"vehicle_distances": {"total_vehicles": 0, "total_pairs": 0,
                                               "valid_pairs": 0, "violation_pairs": 0,
                                               "distance_analysis": [], "violations": [],
                                               "statistics": {"min_distance": None,
                                                              "max_distance": None,
                                                              "avg_distance": None,
                                                              "median_distance": None}}}
        self.metrics = {"total_checks": 0, "latency_sec": []}

    def initialize(self, focal_length: float, principal_point: List[float],
                   default_vehicle_height_ft: float, max_valid_distance: float):
        self.camera_config["focal_length_mm"] = float(focal_length)
        self.camera_config["principal_point"] = [float(principal_point[0]), float(principal_point[1])]
        self.camera_config["default_vehicle_height_ft"] = float(default_vehicle_height_ft)
        self.distance_config["max_valid_distance"] = float(max_valid_distance)

    def _filter_vehicle_detections(self, detections: List[Dict]) -> List[Dict]:
        out = []
        min_conf = float(self.detection_config.get("min_confidence", 0.6))
        for d in detections:
            label = str(d.get("label","")).lower()
            conf  = float(d.get("confidence",0.0))
            if label in self.vehicle_classes and conf >= min_conf:
                out.append(d)
        return out

    def _create_vehicle_objects(self, vehicle_dets: List[Dict]) -> List[SimpleObject3D]:
        f_mm   = float(self.camera_config.get("focal_length_mm", 4.1))
        px_sz  = float(self.camera_config.get("pixel_size_mm", 0.001))
        f_px   = f_mm / max(1e-9, px_sz)  # mm / (mm/px) = px
        cx, cy = self.camera_config.get("principal_point", [640.0, 480.0])
        H_ft   = float(self.camera_config.get("default_vehicle_height_ft", 4.92))
        objs = []
        for det in vehicle_dets:
            bbox = det.get("bbox", [])
            if len(bbox) != 4:
                continue
            objs.append(SimpleObject3D(bbox=bbox, f_px=f_px, cx=float(cx), cy=float(cy), real_height_ft=H_ft))
        return objs

    def _pairwise_distances(self, objs: List[SimpleObject3D]) -> List[Dict]:
        pairs = []
        coords = [o.world_coords_feet() for o in objs]
        for i in range(len(objs)):
            for j in range(i+1, len(objs)):
                p1, p2 = coords[i], coords[j]
                d = math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 + (p1[2]-p2[2])**2)
                pairs.append({
                    "i": i, "j": j,
                    "vehicle1": {"id": i, "bbox": objs[i].bbox, "world_coords": p1},
                    "vehicle2": {"id": j, "bbox": objs[j].bbox, "world_coords": p2},
                    "distance_feet": d
                })
        return pairs

    def _mark_valid(self, pairs: List[Dict]) -> List[Dict]:
        thr = float(self.distance_config.get("max_valid_distance", 10.0))
        out = []
        for p in pairs:
            d = p["distance_feet"]
            if RULE_GREATER_THAN_IS_VIOLATION:
                is_valid = (d <= thr)   # >thr là vi phạm
            else:
                is_valid = (d >= thr)   # <thr là vi phạm
            p["is_valid"] = is_valid
            out.append(p)
        return out

    def _update_evidence_and_stats(self, vehicle_dets: List[Dict], pairs: List[Dict], frame_id: int):
        ev = self.evidence["vehicle_distances"]
        ev["total_vehicles"] = len(vehicle_dets)
        ev["total_pairs"]    = len(pairs)
        ev["valid_pairs"]    = sum(1 for p in pairs if p.get("is_valid", False))
        ev["violation_pairs"]= sum(1 for p in pairs if not p.get("is_valid", False))
        ev["distance_analysis"].append({
            "frame_id": frame_id,
            "timestamp": time.time(),
            "total_vehicles": len(vehicle_dets),
            "total_pairs": len(pairs),
            "violations": ev["violation_pairs"],
            "distances": [p["distance_feet"] for p in pairs]
        })
        if pairs:
            ds = np.array([p["distance_feet"] for p in pairs], dtype=np.float32)
            ev["statistics"]["min_distance"] = float(np.min(ds))
            ev["statistics"]["max_distance"] = float(np.max(ds))
            ev["statistics"]["avg_distance"] = float(np.mean(ds))
            ev["statistics"]["median_distance"] = float(np.median(ds))

    def check_violation(self, frame_id: int, detections: List[Dict], metadata: Optional[Dict]=None) -> Dict:
        t0 = time.time()
        vehicles = self._filter_vehicle_detections(detections)
        if len(vehicles) < 2:
            self.metrics["total_checks"] += 1
            self.metrics["latency_sec"].append(time.time()-t0)
            return {
                "has_violation": False,
                "frame_id": frame_id,
                "total_vehicles": len(vehicles),
                "total_pairs": 0,
                "violations": [],
                "distance_pairs": [],
                "message": "Không đủ xe để kiểm tra"
            }
        objs  = self._create_vehicle_objects(vehicles)
        pairs = self._pairwise_distances(objs)
        pairs = self._mark_valid(pairs)

        thr = float(self.distance_config.get("max_valid_distance", 10.0))
        violations = []
        for p in pairs:
            if not p["is_valid"]:
                violations.append({
                    "frame_id": frame_id,
                    "distance_feet": p["distance_feet"],
                    "max_valid_distance": thr,
                    "vehicle1_id": p["vehicle1"]["id"],
                    "vehicle2_id": p["vehicle2"]["id"],
                    "description": f"Khoảng cách {p['distance_feet']:.2f}ft {'>' if RULE_GREATER_THAN_IS_VIOLATION else '<'} {thr}ft"
                })

        self._update_evidence_and_stats(vehicles, pairs, frame_id)
        self.metrics["total_checks"] += 1
        self.metrics["latency_sec"].append(time.time()-t0)
        return {
            "has_violation": len(violations) > 0,
            "frame_id": frame_id,
            "total_vehicles": len(vehicles),
            "total_pairs": len(pairs),
            "violations": violations,
            "distance_pairs": pairs,
            "message": f"Phát hiện {len(violations)} vi phạm" if violations else "Không có vi phạm"
        }

# =========================
# MAIN
# =========================
def main():
    # YOLO
    model = YOLO(YOLO_PT_PATH)
    id2name = model.names

    # Chọn lớp xe cho rule
    vehicle_names = pick_vehicle_classnames(id2name)
    if TARGET_CLASS_IDS is None:
        target_ids = [i for i, n in id2name.items() if n.lower() in vehicle_names]
    else:
        target_ids = TARGET_CLASS_IDS

    # Video IO
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {VIDEO_PATH}")
    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = ensure_out_path(VIDEO_PATH, OUTPUT_PATH)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    # Rule init
    rule = Rule10ftVehicleDistance()
    rule.vehicle_classes = vehicle_names
    rule.detection_config["min_confidence"] = CONF_THRES
    rule.initialize(
        focal_length=FOCAL_LENGTH_MM,
        principal_point=[width/2.0, height/2.0],
        default_vehicle_height_ft=DEFAULT_VEHICLE_HEIGHT_FT,
        max_valid_distance=MAX_VALID_DISTANCE_FT
    )

    smoothed_fps = None
    frame_id = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.time()

            # Detect
            results = model.predict(
                source=frame,
                conf=CONF_THRES,
                classes=target_ids if len(target_ids) > 0 else None,
                verbose=False
            )

            vis = frame.copy()
            detections_for_rule: List[Dict] = []

            for r in results:
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                xyxy = r.boxes.xyxy.cpu().numpy().astype(int)
                conf = r.boxes.conf.cpu().numpy()
                cls  = r.boxes.cls.cpu().numpy().astype(int)

                # Giới hạn số box để giữ FPS
                if MAX_DET_PER_FRAME and len(xyxy) > MAX_DET_PER_FRAME:
                    order = np.argsort(-conf)[:MAX_DET_PER_FRAME]
                    xyxy, conf, cls = xyxy[order], conf[order], cls[order]

                # đẩy sang rule
                detections_for_rule += yolo_to_rule_detections(xyxy, conf, cls, id2name)

                # vẽ
                for (x1,y1,x2,y2), c, k in zip(xyxy, conf, cls):
                    name = id2name.get(int(k), str(int(k)))
                    label = f"{name}:{c:.2f}"
                    cv2.rectangle(vis, (x1,y1), (x2,y2), (0,255,0), 2)
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    y_text = max(0, y1 - th - 6)
                    cv2.rectangle(vis, (x1, y_text), (x1 + tw + 6, y_text + th + 6), (0,255,0), -1)
                    cv2.putText(vis, label, (x1 + 3, y_text + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)

            # Rule check + overlay khoảng cách/vi phạm
            rule_result = rule.check_violation(frame_id=frame_id, detections=detections_for_rule, metadata=None)
            draw_violation_overlay(vis, rule_result, color_ok=(0,200,0), color_violate=(0,0,255))

            # FPS
            if DRAW_FPS:
                fps_inst = 1.0 / max(1e-6, (time.time() - t0))
                smoothed_fps = fps_inst if smoothed_fps is None else 0.9*smoothed_fps + 0.1*fps_inst
                cv2.putText(vis, f"FPS: {smoothed_fps:.1f}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (50,220,50), 2, cv2.LINE_AA)

            writer.write(vis)
            frame_id += 1

    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
        print(f"✅ Đã lưu video kết quả tại: {out_path}")

if __name__ == "__main__":
    main()
