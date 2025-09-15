from datetime import datetime
from cloud_app.internal.controller.base.detection import BaseDetection


class Detection(BaseDetection):
    def __init__(
        self,
        msg: dict,
        frame_id: int,
        cam_id: str,
        video_url: str,
        image_size=(1920, 1080),
        extra_information: dict = {}
    ):
        super().__init__(
            msg=msg,
            frame_id=frame_id,
            cam_id=cam_id,
            video_url=video_url,
            image_size=image_size,
            extra_information=extra_information
        )
        # Lưu msg để tránh lỗi AttributeError
        self.msg = msg
        
        # Lấy track_id từ msg nếu có
        self.track_id = msg.get('track_id', None)
        
        # Lấy helmet và vest scores từ msg
        self.wearing_helmet_scores = msg.get("wearing_helmet_scores", 0.0)
        self.wearing_vest_scores = msg.get("wearing_vest_scores", 0.0)
        
        # Đảm bảo msg có par_attributes cho camera.event_checking()
        if "par_attributes" not in self.msg and ("wearing_helmet_scores" in msg or "wearing_vest_scores" in msg):
            self.msg["par_attributes"] = {
                "wearing_hat": self.wearing_helmet_scores > 0.5,
                "wearing_vest": self.wearing_vest_scores > 0.5
            }
        
    def get_helmet_score(self):
        return self.wearing_helmet_scores
        
    def get_vest_score(self):
        return self.wearing_vest_scores 