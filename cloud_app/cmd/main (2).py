import json
import asyncio
import sys
import faust
from loguru import logger
import numpy as np
import os

from cloud_app.common.config import cfg
from cloud_app.gateway.contract.kafka import init_kafka_producer
from cloud_app.internal.controller.lv04_kafka import Camera, Detection

# Logging setup
logger.add(f'/logs/{cfg.app_name}' + '_{time:YYYY-MM-DD}.log',
           format="{time} {level} {message}",
           level="INFO",
           rotation="00:00",
           retention="30 days",
           enqueue=True)

logger.info(f"🚀 Start {cfg.app_name} service")
logger.info(f"Kafka consuming topic: {cfg.kafka_deepstream_topic}")

# Faust app
app = faust.App(
    cfg.app_name,
    broker=cfg.kafka_broker,
    consumer_auto_offset_reset="latest",
)
consume_topic = app.topic(cfg.kafka_deepstream_topic, key_type=bytes, value_type=bytes)
producer_topic = app.topic(cfg.kafka_evidence_topic, key_type=bytes, value_type=bytes)


# Global variables
STATUS = True
cameras: dict[str, Camera] = {}

# Static config loader (placeholder)
def load_config():
    return {
        "1723455296331": {
            "max_miss": 60,
            "confidence_threshold": 0.3,
            "cam_resolution": [1920, 1080],
            "target_class": ["person"],
            "min_meeting_time": 110,
            "min_persons_for_meeting": 2, 
            "intersect_threshold": 300,
            "meeting_tolerance": 90,
            "meeting_distance": 80,
            "track_history_length": 10,
            "core_threshold": 0.6,
            "matching_threshold": 0.3,
            "cluster_tolerance_max": 50,
            "meeting_zone_radius": 140,  
            "vector_threshold": 2,       
            "zone_exit_threshold": 3,    
            "join_confirm_frames": 5,   
            "min_join_stay_time": 5,    
            "min_stay_before_leave_check": 4,  
            "min_approach_frames": 2,     
            "zone_margin": 10,
            "late_join_iou_threshold": 0.05,
            "zone_assignment": "nearest",
        }
    }

@app.timer(interval=cfg.camera_config_update_interval)
async def update_camera_config():
    global STATUS, cameras
    STATUS = True
    config_map = load_config()
    logger.info(f"🔁 update_camera_config() called in PID={os.getpid()}")

    for cam_id, config in config_map.items():
        logger.info(f"✅ Loaded camera config for cam_id={cam_id}")
        try:
            if cam_id in cameras:
                cameras[cam_id].config = config
            else:
                camera = Camera(cam_id, config)
                cameras[cam_id] = camera
        except Exception as e:
            logger.error(f"❌ Failed to init camera {cam_id}: {e}")

    for cam_id in list(cameras):
        if cam_id not in config_map:
            logger.warning(f"Camera {cam_id} no longer in config")
            del cameras[cam_id]
# @app.task
# async def on_startup():
#     await update_camera_config()
@app.agent(consume_topic)
async def consumer(messages):
    
    global STATUS, cameras
    while not cameras:
        logger.warning(f"Waiting for load camera config for {cfg.app_name}")
        await asyncio.sleep(10)
    logger.info("✅ Agent running and ready to receive messages...")

    while not STATUS:
        logger.warning(f"Feature {cfg.app_name} is disabled. Waiting to re-enable...")
        await asyncio.sleep(180)

    async for msg_key, message in messages.items():
        if not STATUS:
            logger.warning(f"Feature {cfg.app_name} is disabled. Skipping message.")
            continue

        try:
            data = json.loads(message.decode("utf-8")) if isinstance(message, bytes) else message
        except Exception as e:
            logger.error(f"Invalid message: {e}")
            continue

        cam_id = data.get("cam_id")
        if cam_id not in cameras:
            logger.warning(f"cam_id {cam_id} not in configured cameras")
            continue

        camera = cameras[cam_id]
        frame_id = data.get("frame_id")
        detections_data = data.get("detections", [])
        detections = [
            Detection(
                msg=det,
                frame_id=det.get("frame_id"),
                cam_id=det.get("cam_id"),
                video_url=det.get("video_url")
            )
            for det in detections_data
        ]

        display_frame = camera.update_tracks(
            detections=detections,
            frame_id=frame_id,
            frame=frame_id,
            testing=False
        )

        event_detection, current_inside, _, event_detections, event_confs = camera.event_checking(frame_id=frame_id)

        if event_detection and len(event_detections):
            event_msg = camera.create_event(
                event_name="LV04",
                detections=event_detections,
                current_inside=list(current_inside),
                frame_id=frame_id,
                event_conf=float(np.mean(event_confs)) if event_confs else 0.5,
                push_time=asyncio.get_event_loop().time()
            )
            await producer_topic.send(value=json.dumps(event_msg).encode("utf-8"), key=msg_key)

