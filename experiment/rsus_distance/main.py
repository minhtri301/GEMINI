import os
import cv2
import sys
import time
import argparse
import numpy as np
import supervision as sv
from collections import deque, Counter
from ultralytics import YOLO

ews_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print(f"EWS root dir: {ews_root}")
sys.path.insert(0, ews_root)

from cloud_app.internal.controller.mhe06.detection import Detection
from cloud_app.internal.controller.mhe06.track import Track
from cloud_app.internal.controller.mhe06.camera import Camera

DEBUG = True  # bật log debug


def parse_args():
    ap = argparse.ArgumentParser(description="Waste distance rule with RAW annotated output")
    ap.add_argument("--model", type=str, required=True, help="YOLO weights (.pt/.engine)")
    ap.add_argument("--video_url", type=str, required=True, help="Input video path")
    ap.add_argument("--cam_id", type=str, default="waste_cam", help="Camera ID")
    ap.add_argument("--save_video_dir", type=str, default="events/vehicle_distance", help="Output root dir")
    return ap.parse_args()


def init_io(video_path: str, save_dir_parent: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    base = os.path.splitext(os.path.basename(video_path))[0]

    frames_dir = os.path.join(save_dir_parent, "event_frames")
    videos_dir = os.path.join(save_dir_parent, "event_videos")
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(videos_dir, exist_ok=True)

    out_path = os.path.join(videos_dir, f"{base}_distance.mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    out_raw_path = os.path.join(videos_dir, f"{base}_video_raw.mp4")
    writer_raw = cv2.VideoWriter(out_raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    return cap, writer, writer_raw, fps, size, out_path, out_raw_path, frames_dir, videos_dir


def draw_pairs_overlay(frame, pairs, draw_all=True):
    if not pairs:
        return
    for pr in pairs:
        b1 = [int(v) for v in pr["bbox1"]]
        b2 = [int(v) for v in pr["bbox2"]]
        p1 = (int(0.5 * (b1[0] + b1[2])), int(b1[3]))
        p2 = (int(0.5 * (b2[0] + b2[2])), int(b2[3]))
        color = (0, 0, 255) if pr["is_violation"] else (0, 200, 0)
        if draw_all or pr["is_violation"]:
            cv2.line(frame, p1, p2, color, 2, cv2.LINE_AA)
            mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            txt = f"{pr['distance_feet']:.1f} ft"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (mid[0]-tw//2-4, mid[1]-th-8), (mid[0]+tw//2+4, mid[1]+4), color, -1)
            cv2.putText(frame, txt, (mid[0]-tw//2, mid[1]-2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2, cv2.LINE_AA)


def main():
    args = parse_args()
    yolo = YOLO(args.model)

    cap, writer, writer_raw, fps, size, out_path, out_raw_path, frames_dir, videos_dir = init_io(args.video_url, args.save_video_dir)

    config = {
        "cam_resolution": [1920, 1080], 
        "confidence_threshold": 0.6,
        "min_track_length": 30,
        "focal_length_mm": 4.1,
        "pixel_size_mm": 0.001,
        "default_vehicle_height_ft": 4.92,
        "violation_distance_ft": 10.0,
        "violation_when_lt": True,
        "min_violation_confidence": 0.7,
        "target_class": ["waste"],
    }
    camera = Camera(cam_id=args.cam_id, config=config)

    target_classes_lower = [c.lower() for c in config["target_class"]]
    # if DEBUG:
    #     print(f"[CONFIG] target_class={target_classes_lower}, "
    #           f"min_track_length={config['min_track_length']}, "
    #           f"conf_thres={config['confidence_threshold']}")

    frame_buffer = deque(maxlen=int(fps * 10))      # -5s, +5s
    saving_after_event = {}  # rep_tid -> (writer, remaining_frames)
    violations = set()       # rep_tid đã tạo clip

    frame_id = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_id += 1
            frame_buffer.append(frame.copy())

            # YOLO detect
            results = yolo(frame, verbose=False)[0]
            det_sv = sv.Detections.from_ultralytics(results)

            present_names = [results.names[int(cid)].lower() for cid in det_sv.class_id]
            # if DEBUG and frame_id % 10 == 1:
            #     cnt = Counter(present_names)
            #     print(f"[F{frame_id:05d}] YOLO raw detections = {len(det_sv)} | class counts: {dict(cnt)}")

            mask = np.array([results.names[int(cid)].lower() in target_classes_lower
                             for cid in det_sv.class_id]) if len(det_sv) > 0 else np.array([])
            waste_dets = det_sv[mask] if len(mask) > 0 else sv.Detections.empty()

            # if DEBUG and frame_id % 10 == 1:
            #     print(f"[F{frame_id:05d}] Filtered 'waste' detections = {len(waste_dets)}")

            detection_objs = []
            if len(waste_dets) > 0:
                xyxy_list = waste_dets.xyxy.tolist()
                conf_list = waste_dets.confidence.tolist()
                cls_ids = waste_dets.class_id.tolist()
                class_names = [results.names[int(i)].lower() for i in cls_ids]

                for i in range(len(xyxy_list)):
                    det_msg = {
                        "xyxy": xyxy_list[i],
                        "confidence": conf_list[i],
                        "class_id": cls_ids[i],
                        "class_name": class_names[i],
                        "frame_id": frame_id,
                        "cam_id": args.cam_id,
                        "detect_time": int(time.time()),
                        "video_url": args.video_url,
                    }
                    detection_objs.append(
                        Detection(
                            msg=det_msg,
                            frame_id=frame_id,
                            cam_id=args.cam_id,
                            video_url=args.video_url
                        )
                    )

            # if DEBUG and frame_id % 10 == 1:
            #     print(f"[F{frame_id:05d}] detection_objs (waste) = {len(detection_objs)}")

            camera.update_tracks(
                detections=detection_objs,
                frame_id=frame_id,
                frame=frame,
                DetectionType=Detection,
                TrackType=Track
            )

            # Check rule → trả về các sequence [-50:] của TID đại diện
            event_dets, _, _ = camera.event_checking(frame_id=frame_id, frame=frame)

            # ===== DEBUG: thống kê event_detections =====
            # if DEBUG and len(event_dets) > 0:
            #     print(f"[F{frame_id:05d}] event_detections: {len(event_dets)} violation(s)")
            #     for idx, seq in enumerate(event_dets, 1):
            #         n_frames = len(seq)
            #         rep_tid = getattr(seq[-1], "track_id", None) if n_frames > 0 else None
            #         last_conf = getattr(seq[-1], "confidence", None) if n_frames > 0 else None
            #         print(f"   - vio#{idx}: rep_tid={rep_tid}, seq_len={n_frames} (≈ up to 50), last_conf={last_conf}")

            # Lấy pairs để vẽ đường và tô đỏ 2 xe vi phạm (trực quan)
            pairs = getattr(camera, "last_distance_pairs", [])
            draw_pairs_overlay(frame, pairs, draw_all=True)

            # Tập ID vi phạm để tô đỏ bbox (từ pairs)
            violating_ids = set()
            for pr in pairs:
                if pr["is_violation"]:
                    violating_ids.add(pr["track_id1"])
                    violating_ids.add(pr["track_id2"])

            # Vẽ bbox xanh/đỏ
            green_drawn, red_drawn = 0, 0
            for trk in camera.tracked_objects:
                if not (trk.class_name and trk.class_name.lower() in target_classes_lower):
                    continue
                if len(trk.detections) < config["min_track_length"]:
                    continue
                if trk.detections[-1].confidence < config["confidence_threshold"]:
                    continue

                x1, y1, x2, y2 = map(int, trk.detections[-1].bbox)
                if trk.track_id in violating_ids:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    red_drawn += 1
                else:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    green_drawn += 1

            # if DEBUG and frame_id % 10 == 1:
            #     vcount = sum(1 for pr in pairs if pr["is_violation"])
            #     print(f"[F{frame_id:05d}] pairs={len(pairs)} | violating_pairs={vcount} | violating_ids={sorted(list(violating_ids))[:8]}")
            #     print(f"[F{frame_id:05d}] drawn green={green_drawn} | red={red_drawn}")

            # ===== TẠO CLIP từ event_detections (mỗi phần tử là sequence [-50:] của TID đại diện) =====
            rep_in_frame = set()
            for seq in event_dets:
                if not seq:
                    continue
                rep_tid = getattr(seq[-1], "track_id", None)
                if rep_tid is None:
                    continue
                if rep_tid in rep_in_frame:
                    continue
                if rep_tid in violations:
                    continue
                rep_in_frame.add(rep_tid)
                violations.add(rep_tid)

                out_violate = os.path.join(videos_dir, f"{args.cam_id}_distance_violation_tid{rep_tid}.mp4")
                vw = cv2.VideoWriter(out_violate, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                if vw.isOpened():
                    # ghi 5s trước
                    for f in list(frame_buffer)[-int(fps * 5):]:
                        vw.write(f)
                    # ghi tiếp 5s sau
                    saving_after_event[rep_tid] = (vw, int(fps * 5))
                    # lưu 1 ảnh minh hoạ
                    img_path = os.path.join(frames_dir, f"{args.cam_id}_tid{rep_tid}_f{frame_id}.jpg")
                    cv2.imwrite(img_path, frame)
                    print(f"[VIOLATION] Track {rep_tid} → {out_violate}")
                else:
                    print(f"[ERROR] cannot open writer: {out_violate}")

            # Ghi tiếp 5s sau vi phạm (FIX: cập nhật lại remain vào dict)
            for tid in list(saving_after_event.keys()):
                vw, remain = saving_after_event[tid]
                if vw.isOpened():
                    vw.write(frame)
                remain -= 1
                if DEBUG and remain % int(max(1, fps)) == 0:
                    print(f"[TAIL] tid={tid} remain={remain} frames (~{remain/float(fps):.1f}s)")
                if remain <= 0:
                    vw.release()
                    saving_after_event.pop(tid, None)
                    print(f"[CLOSE] clip for track {tid}")
                else:
                    saving_after_event[tid] = (vw, remain)

            # --- Ghi 2 output ---
            writer_raw.write(frame)   # video_raw
            writer.write(frame)       # distance.mp4

            cv2.imshow("Waste Distance Monitor", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        writer.release()
        writer_raw.release()
        for tid, (vw, _) in list(saving_after_event.items()):
            if vw.isOpened():
                vw.release()
        cv2.destroyAllWindows()
        print(f"✅  Saved annotated video → {out_path}")
        print(f"✅  Saved RAW annotated video → {out_raw_path}")


if __name__ == "__main__":
    main()
