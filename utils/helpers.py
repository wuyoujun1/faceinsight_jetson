#!/usr/bin/env python3
"""
通用工具函数
"""
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import CONFIG

# 全局字体路径
FONT_PATH = None


def get_font_path():
    """获取可用的字体路径"""
    global FONT_PATH
    if FONT_PATH is None:
        for fp in CONFIG["font_paths"]:
            if os.path.exists(fp):
                FONT_PATH = fp
                break
    return FONT_PATH


def cv2_put_chinese_text(img, text, position, color=(0, 255, 0), font_size=20, font_path=None):
    """
    在图像上绘制中文文字
    OpenCV默认不支持中文，使用PIL绘制
    """
    if font_path is None:
        font_path = get_font_path()
    
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    if font_path and os.path.exists(font_path):
        try:
            font = ImageFont.truetype(font_path, font_size)
        except:
            font = ImageFont.load_default()
    else:
        font = ImageFont.load_default()
    
    draw.text(position, text, font=font, fill=tuple(reversed(color)))
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def debug_log(msg):
    """调试日志输出"""
    if CONFIG["debug_mode"]:
        print(f"    [DEBUG] {msg}")


def calculate_iou(bbox1, bbox2):
    """
    计算两个边界框的IOU（交并比）
    
    Args:
        bbox1: [x1, y1, x2, y2]
        bbox2: [x1, y1, x2, y2]
    
    Returns:
        iou: 0.0 ~ 1.0
    """
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])
    
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    bbox1_area = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    bbox2_area = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
    union_area = bbox1_area + bbox2_area - inter_area
    
    if union_area == 0:
        return 0
    return inter_area / union_area


def cosine_similarity(a, b):
    """
    计算两个向量的余弦相似度
    
    Args:
        a: 向量a
        b: 向量b
    
    Returns:
        similarity: -1.0 ~ 1.0
    """
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)
    
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    
    if norm_a == 0 or norm_b == 0:
        return 0.0
    
    return np.dot(a, b) / (norm_a * norm_b)


def select_center_face(detected_faces, img_center_x=None, img_center_y=None):
    """
    选择距离图像中心最近的人脸
    
    Args:
        detected_faces: 检测到的人脸列表
        img_center_x: 图像中心x坐标
        img_center_y: 图像中心y坐标
    
    Returns:
        best_face: 最中心的人脸对象
    """
    if not detected_faces:
        return None
    
    if img_center_x is None:
        img_center_x = CONFIG["stream_width"] // 2
    if img_center_y is None:
        img_center_y = CONFIG["stream_height"] // 2
    
    min_distance = float('inf')
    best_face = None
    
    for face in detected_faces:
        face_bbox = face.bbox.astype(int)
        face_cx = (face_bbox[0] + face_bbox[2]) / 2
        face_cy = (face_bbox[1] + face_bbox[3]) / 2
        distance = ((face_cx - img_center_x) ** 2 + (face_cy - img_center_y) ** 2) ** 0.5
        
        if distance < min_distance:
            min_distance = distance
            best_face = face
    
    return best_face