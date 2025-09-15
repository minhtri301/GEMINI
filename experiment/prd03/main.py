import os
import cv2
import time
import argparse
import numpy as np
from collections import deque
from ultralytics import YOLO
from shapely.geometry import Polygon
from supervision import Detections
import sys

import os.path
ews_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print(f"EWS root dir: {ews_root}")
sys.path.insert(0, ews_root)

from cloud_app.internal.controller.prd03 import Camera
from cloud_app.internal.controller.prd03.detection import Detection
from cloud_app.internal.controller.prd03.track import Track
from draw import draw_bb

# Dictionary lưu track_id đã vi phạm
violations = {}

def main():
    # ------------------------
    # 1. Load tham số & mô hình
    # ------------------------
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--video', type=str, required=True)
    args = parser.parse_args()

    conveyor_polygon_coords = [
        # (1156, 284),
        # (1456, 1070),
        # (1572, 1044),
        # (1214, 277)
        (772, 182),(954, 636), (1018, 624), (815, 172)
    ]

    model = YOLO(args.model)
    class_name_to_id = {v: k for k, v in model.names.items()}
    box_class_id = class_name_to_id.get("box", 1)

    # ------------------------
    # 2. Video & Camera setup
    # ------------------------
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    video_name = os.path.basename(args.video).split('.')[0]
    save_dir = f"box_fall_events/{video_name}"
    os.makedirs(save_dir, exist_ok=True)

    cam_config = {
        "max_miss": 40,
        "confidence_threshold": 0.3,
        "box": box_class_id,
        "box_stationary_threshold": 2,
        "box_handle_time_threshold": 5,
        "conveyor_polygon": conveyor_polygon_coords,
        "ouside": [[711, 250], [829, 705], [947, 700], [784, 238]],
        "target_class": ["box"], 
        "edge_threshold": 2,
        "iou_threshold": 0.3,
        "cam_resolution": size  # 👈 thêm dòng này
    }


    camera = Camera(cam_id="fall_cam", config=cam_config)

    frame_id = 0
    buffer_limit = int(fps * 10)
    frame_buffer = deque(maxlen=buffer_limit)
    saving_after_event = {}  # track_id -> (writer, remaining_frames)

    # ------------------------
    # 3. Loop xử lý từng frame
    # ------------------------
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        if frame_id % 5 != 0: continue
        # if frame_id < 2100:
        #     continue

        frame_buffer.append(frame.copy())

        # ------------------------
        # 4. Detect với YOLO
        # ------------------------
        result = model(frame)[0]
        detections = Detections.from_ultralytics(result)

        detection_objs = []
        for i in range(len(detections.xyxy)):
            class_id = detections.class_id[i]
            if class_id != box_class_id:
                continue

            detection_msg = {
                "xyxy": detections.xyxy[i].tolist(),
                "confidence": float(detections.confidence[i]),
                "class_id": class_id,
                "class_name": model.names[class_id],
                "detect_time": int(time.time())
            }

            det_obj = Detection(
                msg=detection_msg,
                frame_id=frame_id,
                cam_id="fall_cam",
                video_url=args.video,
                extra_information={"start_time": int(time.time())}
            )
            detection_objs.append(det_obj)

        # ------------------------
        # 5. Tracking bên trong Camera
        # ------------------------
        camera.update_tracks(
            detections=detection_objs,
            frame_id=frame_id,
            frame=frame,
            DetectionType=Detection,
            TrackType=Track
        )
        # print(f"[Frame {frame_id}] 🎯 TRACKING:")
        # for track in camera.tracked_objects:
        #     print(f" - TrackID: {track.track_id} | BBox: {track.detections[-1].bbox} | Detections: {len(track.detections)}")
        # for track in camera.tracked_objects:
        #     bbox = track.detections[-1].bbox
        #     tid = track.track_id
        #     x1, y1, x2, y2 = map(int, bbox)
        #     cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        #     cv2.putText(frame, f"ID {tid}", (x1, y1 - 10),
        #                 cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        # ------------------------
        # 6. Kiểm tra vi phạm (box cắt mép)
        # ------------------------
        box_events, frame_1, frame = camera.event_checking(frame_id=frame_id, frame=frame)
        # pts = np.array(conveyor_polygon_coords, np.int32)
        # pts = pts.reshape((-1, 1, 2))
        # cv2.polylines(frame_1, [pts], isClosed=True, color=(0, 255, 0), thickness=3)
        cv2.imwrite(f"/hdd1/anhnv/box_1/BFR/box_events/{frame_id}.png", frame_1)
        
        for eds in box_events:
            for ed in eds:
                tid = ed.track_id

                out_path = os.path.join(save_dir, f"box_fall_{tid}.mp4")
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
                if not writer.isOpened():
                    print(f"[ERROR] Cannot open writer for {out_path}")
                    continue

                # Ghi lại 5 giây trước vi phạm
                for f in list(frame_buffer)[-int(fps * 5):]:
                    writer.write(f)

                # Bắt đầu ghi thêm 5 giây sau vi phạm
                saving_after_event[tid] = (writer, int(fps * 5))

        # ------------------------
        # 7. Ghi tiếp 5s sau vi phạm
        # ------------------------
        for tid in list(saving_after_event.keys()):
            writer, remaining = saving_after_event[tid]
            bbox = None

            for track in camera.tracked_objects:
                if track.track_id == tid:
                    bbox = track.detections[-1].bbox
                    break

            if bbox:
                frame = draw_bb(frame, bbox, color=(0, 0, 255), label="Box FALLEN")

            writer.write(frame)
            saving_after_event[tid] = (writer, remaining - 1)

            if remaining - 1 <= 0:
                writer.release()
                del saving_after_event[tid]

    # ------------------------
    # 8. Kết thúc
    # ------------------------
    cap.release()
    print(f"\n✅ Đã lưu {len(violations)} video vi phạm vào: {save_dir}")
    print(f"📦 Tổng số box rơi: {camera.get_total_violations()}")

if __name__ == "__main__":
    main()
