from typing import Dict, Any, Optional
from loguru import logger


def get_feature_data_in_local(app_name: str) -> Optional[Dict[str, Any]]:
    """
    Mock function to get feature configuration data for local testing
    Returns configuration for PPE03, HM09, and HM11 features
    """
    if app_name == "PPE03":
        # Mock configuration for PPE03 feature
        config = {
            "test_camera_01": {
                "cam_resolution": [1920, 1080],
                "target_class": ["person"],
                "threshold": 0.3,  # vest detection threshold
                "violent_count": 5,  # frames before triggering event
                "max_miss": 20,  # max missed frames before removing track
                "tenant_id": "test_tenant",
                "area_name": "test_area",
                "cam_zones": [
                    # Define camera monitoring zones (optional)
                    [[100, 100], [1820, 100], [1820, 980], [100, 980]]
                ]
            },
            "test_camera_02": {
                "cam_resolution": [1920, 1080],
                "target_class": ["person"],
                "threshold": 0.4,
                "violent_count": 3,
                "max_miss": 15,
                "tenant_id": "test_tenant",
                "area_name": "warehouse_zone_2"
            }
        }
        logger.info(f"Loaded mock configuration for {app_name} with {len(config)} cameras")
        return config
    
    elif app_name == "HM09":
        # Mock configuration for HM09 feature - Human Monitoring
        config = {
            "test_camera_hm09_01": {
                "cam_resolution": [1920, 1080],
                "target_class": ["person"],
                "threshold": 0.5,
                "violent_count": 8,  # frames before triggering event
                "max_miss": 25,
                "tenant_id": "test_tenant",
                "area_name": "monitoring_zone_1",
                "detection_zones": [
                    # Human activity monitoring zones
                    [[200, 200], [1720, 200], [1720, 880], [200, 880]]
                ]
            },
            "test_camera_hm09_02": {
                "cam_resolution": [1920, 1080],
                "target_class": ["person"],
                "threshold": 0.6,
                "violent_count": 6,
                "max_miss": 20,
                "tenant_id": "test_tenant",
                "area_name": "monitoring_zone_2"
            }
        }
        logger.info(f"Loaded mock configuration for {app_name} with {len(config)} cameras")
        return config
    
    elif app_name == "HM11":
        # Mock configuration for HM11 feature - Enhanced Human Monitoring with Multi-Meeting Safety Detection
        # Config được sync từ experiment/hm11/main.py
        config = {
            "MST0105_Camera_1_5": {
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
                
                # Additional fields for compatibility
                "tenant_id": "test_tenant",
                "area_name": "safety_meeting_zone",
                "event_threshold": 0.7,
                "areas": [],
                "ignore_areas": []
            },
            
            "test_camera_hm11_02": {
                "max_miss": 60,
                "confidence_threshold": 0.4,
                "cam_resolution": [1920, 1080],
                "target_class": ["person"],
                "min_meeting_time": 120,
                "min_persons_for_meeting": 3, 
                "intersect_threshold": 250,
                "meeting_tolerance": 80,
                "meeting_distance": 70,
                "track_history_length": 12,
                "core_threshold": 0.7,
                "matching_threshold": 0.4,
                "cluster_tolerance_max": 40,
                "meeting_zone_radius": 120,  
                "vector_threshold": 3,       
                "zone_exit_threshold": 4,    
                "join_confirm_frames": 7,   
                "min_join_stay_time": 6,    
                "min_stay_before_leave_check": 5,  
                "min_approach_frames": 3,     
                "zone_margin": 15,
                "late_join_iou_threshold": 0.08,
                "zone_assignment": "nearest",
                
                "tenant_id": "test_tenant",
                "area_name": "safety_zone_2",
                "event_threshold": 0.8,
                "areas": [],
                "ignore_areas": []
            }
        }
        logger.info(f"Loaded mock configuration for {app_name} with {len(config)} cameras")
        return config
    
    logger.warning(f"No configuration found for feature: {app_name}")
    return None


# Mock function for getting feature data (alias for compatibility)
def get_feature_data_mock(app_name: str) -> Optional[Dict[str, Any]]:
    """Alias for get_feature_data_in_local for backward compatibility"""
    return get_feature_data_in_local(app_name)
