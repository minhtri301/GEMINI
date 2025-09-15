# detect_and_classify_with_line.py
# -*- coding: utf-8 -*-
import os, json, cv2, numpy as np
from collections import defaultdict, deque
from PIL import Image
import torch, onnxruntime as ort
import supervision as sv
from ultralytics import YOLO

# --- NEW: Shapely for robust geometry ---
from shapely.geometry import LineString, box as shp_box

# =================== PATHS ===================
BASE_DIR = r"F:\RAINSCALES\DOCK\EWS DEFAULT\EWS\Long"
YOLO_TRUCK_PATH     = rf"{BASE_DIR}\best.pt"
CLASSIFY_MODEL_PATH = rf"{BASE_DIR}\TailGate_Classiffier.onnx"
INPUT_DIR  = rf"{BASE_DIR}\input"
OUTPUT_DIR = rf"{BASE_DIR}\output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# LINE_JSON có thể là:
# 1) {"line": {"x1":..., "y1":..., "x2":..., "y2":...}}
# 2) {"line": [(x0,y0), (x1,y1), (x2,y2), ...]}  # polyline nhiều điểm
LINE_JSON = {"line": {"x1":1765, "y1":136, "x2":1746, "y2":1065}}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =================== THAM SỐ ===================
CLASS_TRUCK = 0
YOLO_CONFIDENCE_THRESHOLD = 0.6
TRUCK_MIN_AREA = 20000
TAIL_WIDTH_RATIO, TAIL_HEIGHT_RATIO, TAIL_Y_OFFSET_RATIO = 0.35, 1.0, 0.0
DEBOUNCE_FRAMES, CONSISTENCY_PERCENTAGE = 30, 0.88
CLASSIFIER_CONFIDENCE_THRESHOLD = 0.85
PRINT_PROB_EVERY = 5  # 0 = tắt in

# =================== UTILS ===================
def load_line_points(src):
    """
    Trả về list các điểm [(x,y), (x,y), ...] để tạo LineString.
    Hỗ trợ:
      - dict {x1,y1,x2,y2}
      - list 2 điểm hoặc polyline >=2 điểm
    """
    if isinstance(src, dict) and "line" in src:
        ln = src["line"]
        # Trường hợp polyline hoặc 2 điểm: [(x0,y0), (x1,y1), ...]
        if isinstance(ln, (list, tuple)) and len(ln) >= 2 and isinstance(ln[0], (list, tuple)):
            pts = [(int(p[0]), int(p[1])) for p in ln]
            return pts
        # Trường hợp dict 4 toạ độ
        elif isinstance(ln, dict) and all(k in ln for k in ("x1","y1","x2","y2")):
            return [(int(ln["x1"]), int(ln["y1"])), (int(ln["x2"]), int(ln["y2"]))]
    raise ValueError("Line config phải là list >=2 điểm hoặc dict {x1,y1,x2,y2}")

def crop_tail_to_rgba(frame_bgr, full_xyxy):
    x1,y1,x2,y2 = map(int, full_xyxy)
    fw, fh = max(0, x2-x1), max(0, y2-y1)
    if fw <= 0 or fh <= 0:
        return Image.fromarray(np.zeros((224,224,4), np.uint8))
    tw = int(fw * TAIL_WIDTH_RATIO); th = int(fh * TAIL_HEIGHT_RATIO)
    ty1_off = int(fh * (1 - TAIL_HEIGHT_RATIO)/2 + fh * TAIL_Y_OFFSET_RATIO)
    ty1 = max(y1, y1 + ty1_off); ty2 = min(y2, ty1 + th)
    tx1 = max(0, x2 - tw);       tx2 = max(tx1+1, min(frame_bgr.shape[1], x2))
    if tx2 <= tx1 or ty2 <= ty1:
        return Image.fromarray(np.zeros((224,224,4), np.uint8))
    crop = cv2.resize(frame_bgr[ty1:ty2, tx1:tx2], (224,224), cv2.INTER_AREA)
    img_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    edge    = cv2.Canny(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 50, 150)
    rgba    = np.dstack([img_rgb, edge])
    return Image.fromarray(rgba)

# --- NEW: dùng Shapely để kiểm tra cắt nhau ---
def bbox_intersects_line_shapely(bbox_xyxy, line_geom):
    """
    bbox_xyxy: (x1,y1,x2,y2)
    line_geom: LineString đã khởi tạo sẵn
    """
    x1, y1, x2, y2 = map(float, bbox_xyxy)
    rect = shp_box(x1, y1, x2, y2)  # polygon hình chữ nhật
    return rect.intersects(line_geom)  # True nếu cắt/chạm

def draw_rule_line(frame, points, color=(0,255,255), thickness=2):
    """
    Vẽ line/polyline lên frame bằng OpenCV.
    points: list [(x,y), (x,y), ...]
    """
    if len(points) < 2:
        return
    pts = np.array(points, dtype=np.int32).reshape(-1,1,2)
    cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=thickness)

# =================== MODEL WRAPPERS ===================
class YoloDetector:
    def __init__(self, weights_path, device=DEVICE, conf=YOLO_CONFIDENCE_THRESHOLD):
        self.model = YOLO(weights_path)
        self.device = device
        self.conf = conf
    @torch.inference_mode()
    def detect(self, frame_bgr):
        res = self.model.predict(frame_bgr, conf=self.conf, verbose=False,
                                 device=(0 if self.device=="cuda" else "cpu"))[0]
        if res.boxes is None or len(res.boxes) == 0:
            return np.zeros((0,4), np.float32), np.array([], np.float32), np.array([], np.int32)
        xyxy = res.boxes.xyxy.cpu().numpy().astype(np.float32)
        conf = res.boxes.conf.cpu().numpy().astype(np.float32)
        cls  = res.boxes.cls.cpu().numpy().astype(np.int32)
        return xyxy, conf, cls

class ONNXClassifier:
    """ONNX model (RGB 3-channel input)."""
    def __init__(self, onnx_path):
        self.sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        self.input_name = self.sess.get_inputs()[0].name
        self.mean = np.array([0.485,0.456,0.406], dtype=np.float32).reshape(1,1,3)
        self.std  = np.array([0.229,0.224,0.225], dtype=np.float32).reshape(1,1,3)
    def preprocess(self, pil_rgba):
        rgb = pil_rgba.convert("RGB").resize((224,224))
        x = (np.asarray(rgb, np.float32)/255.0 - self.mean)/self.std
        return x.transpose(2,0,1)[np.newaxis, ...]
    def predict(self, pil_rgba):
        x = self.preprocess(pil_rgba)
        logits = self.sess.run(None, {self.input_name: x})[0]
        # softmax ổn định số học
        m = logits.max(axis=1, keepdims=True)
        e = np.exp(logits - m)
        prob = e / e.sum(axis=1, keepdims=True)
        cid = int(prob.argmax(axis=1)[0]); conf = float(prob[0, cid])
        return cid, conf, prob[0]

# =================== MAIN ===================
def main():
    # 1) Lấy danh sách điểm và tạo LineString một lần
    rule_points = load_line_points(LINE_JSON)
    rule_line_geom = LineString([(float(x), float(y)) for (x,y) in rule_points])
    print(f"Rule line points: {rule_points}")

    detector = YoloDetector(YOLO_TRUCK_PATH, device=DEVICE)
    tracker  = sv.ByteTrack()
    clf      = ONNXClassifier(CLASSIFY_MODEL_PATH)

    for video_file in os.listdir(INPUT_DIR):
        if not video_file.lower().endswith(('.mp4','.avi','.mov','.mkv')): continue
        vid_path = os.path.join(INPUT_DIR, video_file)
        cap = cv2.VideoCapture(vid_path)
        if not cap.isOpened():
            print("Không mở được:", vid_path); continue

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(os.path.join(OUTPUT_DIR, f"{os.path.splitext(video_file)[0]}_processed.mp4"),
                                 cv2.VideoWriter_fourcc(*'mp4v'), fps, (W,H))

        frame_id = 0
        status_hist = defaultdict(lambda: deque(maxlen=DEBOUNCE_FRAMES))
        prev_status = {}
        need = int(np.ceil(DEBOUNCE_FRAMES * CONSISTENCY_PERCENTAGE))

        while True:
            ret, frame = cap.read()
            if not ret: break
            frame_id += 1

            # Detect → filter truck
            boxes, confs, clss = detector.detect(frame)
            if len(boxes):
                mask = (
                    (confs >= YOLO_CONFIDENCE_THRESHOLD) &
                    (((boxes[:,2]-boxes[:,0]) * (boxes[:,3]-boxes[:,1])) >= TRUCK_MIN_AREA) &
                    (clss == CLASS_TRUCK)
                )
                boxes_f = boxes[mask].astype(np.float32)
                confs_f = confs[mask]
                ids_f   = np.zeros(len(boxes_f), dtype=np.int32)
            else:
                boxes_f = np.zeros((0,4), np.float32); confs_f = np.array([], np.float32); ids_f = np.zeros((0,), np.int32)

            tracked = tracker.update_with_detections(sv.Detections(xyxy=boxes_f, class_id=ids_f, confidence=confs_f))
            current_tracks = [(int(tid), bbox) for bbox, _, tid in zip(tracked.xyxy, tracked.class_id, tracked.tracker_id) if tid is not None]

            # Classify → collect history
            dbg = []
            for tid, bbox in current_tracks:
                tail_img = crop_tail_to_rgba(frame, bbox)
                cid, cconf, prob = clf.predict(tail_img)  # 0=CLOSE, 1=OPEN
                if cconf >= CLASSIFIER_CONFIDENCE_THRESHOLD:
                    status_hist[tid].append(cid)
                if PRINT_PROB_EVERY and (frame_id % PRINT_PROB_EVERY == 0):
                    dbg.append((tid, cid, cconf, prob))
            for (tid, cid, cconf, prob) in dbg:
                print(f"[f{frame_id}] TID:{tid} -> {'OPEN' if cid==1 else 'CLOSE'}  conf:{cconf:.3f}  probs={prob}")

            # Debounce
            curr_status = {}
            for tid, hist in status_hist.items():
                cur = prev_status.get(tid, 1)  # mặc định OPEN
                if len(hist) == DEBOUNCE_FRAMES:
                    open_cnt, close_cnt = hist.count(1), hist.count(0)
                    cur = 1 if open_cnt >= need else (0 if close_cnt >= need else cur)
                curr_status[tid] = cur

            # Draw rule line / polylines
            draw_rule_line(frame, rule_points, color=(0,255,255), thickness=2)

            # Draw trucks & check intersection bằng Shapely
            for tid, bbox in current_tracks:
                x1,y1,x2,y2 = map(int, bbox)
                intersects = bbox_intersects_line_shapely((x1, y1, x2, y2), rule_line_geom)
                color = (0,0,255) if intersects else (0,255,0)
                status_text = 'OPEN' if curr_status.get(tid, 1)==1 else 'CLOSE'
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                cv2.putText(frame, f"Truck ID:{tid} [{status_text}]",
                            (x1, max(y1-10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

            writer.write(frame)
            prev_status = curr_status

        cap.release(); writer.release()
        print("[OK] Lưu video:", os.path.join(OUTPUT_DIR, f"{os.path.splitext(video_file)[0]}_processed.mp4"))
    print("DONE.")

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
