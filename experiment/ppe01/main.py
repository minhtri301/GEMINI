import time
import cv2
import argparse
import yolov5
import json
import supervision as sv
from draw import draw_bb
from minio_cl import minio_client
from kafka_cl import init_kafka_producer

# labels_data = {0: 'P', 1: 'PH', 2: 'PV', 3: 'PHV'}
kafka_broker = '47.128.81.230:8003'
storage_bucket = 'emagic-event'
kafka_producer = init_kafka_producer(kafka_broker)

caches = {}
violations = []
frame_ids = []
bboxs = []

def checker(message):
    tracks = message['detections']['tracker_id']
    ignore_track = []
    for i, track in enumerate(tracks):
        ignore_track.append(track)
        bbox = message['detections']['xyxy'][i]
        class_id = message['detections']['class_id'][i]
        center_point = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
        if track not in caches:
            caches[track] = {}
            caches[track]['center_point'] = [center_point]
            caches[track]['bboxes'] = [bbox]
            caches[track]['frame_ids'] = [message['frame_id']]
            caches[track]['class_ids'] = [class_id]
            caches[track]['violation_count'] = 0
        else:
            caches[track]['center_point'].append(center_point)
            caches[track]['bboxes'].append(bbox)
            caches[track]['frame_ids'].append(message['frame_id'])
            caches[track]['class_ids'].append(class_id)
            
        if class_id in [0,1]:
            caches[track]['violation_count'] = caches[track]['violation_count'] + 1

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog='RainScale')
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--feature", type=str, default='PPE01')
    args = parser.parse_args()

    frame_id = 0
    tracker = sv.ByteTrack()
    box_annotator = sv.BoundingBoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    cap = cv2.VideoCapture(args.video)
    yolo = yolov5.load(args.model)

    # set model parameters
    yolo.conf = 0.65  # NMS confidence threshold
    yolo.iou = 0.45  # NMS IoU threshold
    yolo.agnostic = False  # NMS class-agnostic
    yolo.multi_label = False  # NMS multiple labels per box
    yolo.max_det = 1000  # maximum number of detections per image

    results = []
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    while cap.isOpened():
        frame_id += 1
        ret, frame = cap.read()
        if not ret:
            break

        results = yolo(frame)
        # h, w, _ = frame.shape
        detections = sv.Detections.from_yolov5(results)
        detections = tracker.update_with_detections(detections)
        frame = box_annotator.annotate(frame.copy(), detections=detections)
        
        labels = [
            f"#{tracker_id} - {results.names[class_id]}"
            for class_id, tracker_id
            in zip(detections.class_id, detections.tracker_id)
        ]
        
        if len(detections) == len(labels):
            frame = label_annotator.annotate(
                frame, detections=detections, labels=labels
            )
        
        detections = {
            "xyxy": detections.xyxy.tolist(),
            "confidence": detections.confidence.tolist(),
            "tracker_id": detections.tracker_id.tolist(),
            "class_id": detections.class_id.tolist()
        }
        msg = {
            "frame_id": frame_id,
            "detections": detections
        }

        checker(msg)

        ## display output
        cv2.imshow('output', frame)
        if cv2.waitKey(1) == ord('q'):
            break
    
    # If this track has violation in more than 50% of total frames, it must be a violator
    for tracK_id, track_data in caches.items():
        track_age = len(track_data['class_ids'])
        violate_cnt = track_data['violation_count']
        print(f"tracK_id={tracK_id}   violate_cnt={violate_cnt}    track_age={track_age}")

        if track_age > 10 and violate_cnt > (track_age * 0.5):
            violations.append(tracK_id)

    # Write video output
    frame_id = 0
    f_name = f'{str(time.time())}_PPE01.mp4'
    img_name = f'{str(time.time())}_PPE01.jpg'
    video = cv2.VideoWriter(f_name, cv2.VideoWriter_fourcc(*'avc1'), 25, size)
    cap = cv2.VideoCapture(args.video)
    while cap.isOpened():
        is_saved_img = False
        frame_id += 1
        ret, frame = cap.read()
        if not ret:
            break
        for tracker_id in violations:
            for i, f_id in enumerate(caches[tracker_id]['frame_ids']):
                if frame_id == f_id:
                    bbox = caches[tracker_id]['bboxes'][i]
                    x1, y1, x2, y2 = bbox
                    frame = draw_bb(frame, bbox, color=(0, 0, 255), label='PPE01')
                    if not is_saved_img:
                        cv2.imwrite(img_name, frame)
                        is_saved_img = True

        ## display output
        video.write(frame)

    cv2.destroyAllWindows()
    video.release()
    time.sleep(5)
    img_url = minio_client.upload_file(storage_bucket, img_name, img_name)
    video_url = minio_client.upload_file(storage_bucket, f_name, f_name)
    data = {
        'camera_id': 7197878761902219,
        'event_type': 'PPE01',
        'event_id': str(time.time()),
        'status': 'OPEN',
        'image_url': img_url,
        'video_url': video_url,
        'event_time': str(time.time()),
    }
    print('Sending data to kafka...')
    kafka_producer.send('emagic.events', value=json.dumps(data).encode("utf-8"))
    kafka_producer.flush()
    print('Done!')