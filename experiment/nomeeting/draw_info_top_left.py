import cv2

def draw_info_overlay_top_left(img, info_dict, title="EME Platform Information",
                                      font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=0.7, text_color=(255, 255, 255),
                                      bg_color=(0, 0, 0), thickness=1, padding=10, line_spacing=6, margin_top=20,
                                      margin_left=20, transparency=0.7,  
                                      violation_status=None  
                                      ):
    
        # lines = [title] + [f"{key}: {value}" for key, value in info_dict.items()]
        lines = [f"{key}: {value}" for key, value in info_dict.items()]
        sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
        max_width = max(w for w, h in sizes)
        line_height = sizes[0][1]
        total_height = len(lines) * line_height + (len(lines) - 1) * line_spacing

        x = margin_left
        y = margin_top
        top_left = (x - padding, y - padding)
        bottom_right = (x + max_width + padding, y + total_height + padding)

        overlay = img.copy()
        cv2.rectangle(overlay, top_left, bottom_right, bg_color, -1)
        cv2.addWeighted(overlay, transparency, img, 1 - transparency, 0, img)

        current_y = y + line_height
        for line in lines:
            current_color = text_color
            
            if "Violation status:" in line and violation_status:
                if "Undetermined" in line:
                    current_color = (0, 255, 255)  
                elif "No violation" in line:
                    current_color = (0, 255, 0)   
                elif "Violation" in line and "No violation" not in line:
                    current_color = (0, 0, 255)    
            
            cv2.putText(img, line, (x, current_y), font, font_scale, current_color, thickness, cv2.LINE_AA)
            current_y += (line_height + line_spacing)