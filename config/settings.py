#!/usr/bin/env python3
"""
全局配置文件
"""
import os
import warnings

# 屏蔽警告
warnings.filterwarnings('ignore', category=FutureWarning)
os.environ['ORT_LOG_SEVERITY_LEVEL'] = '3'

# FFmpeg RTSP 低延迟配置
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"

# ==================== 主配置 ====================
CONFIG = {
    # 路径配置
    "base_dir": "/opt/Work/Face_detect",
    "database_path": "/opt/Work/Face_detect/database/faces.json",
    
    # 视频源
    "rtsp_source": "rtsp://192.168.234.1:8554/test",
    "local_ip": "192.168.234.234",
    "web_port": 5000,
    
    # 视频分辨率
    "stream_width": 1280,
    "stream_height": 720,
    "stream_fps": 25,
    
    # Web显示参数
    "web_width": 1280,
    "web_height": 720,
    "web_fps": 15,
    "jpeg_quality": 75,
    "use_gstreamer": False,
    "gst_latency": 200,
    
    # 模型配置
    "model_name": "buffalo_s",
    "detect_resolution": (960, 960),
    
    # 识别阈值
    "threshold": 0.55,
    "min_face_size": 20,
    
    # 录入配置
    "enroll_frames": 7,
    "enroll_interval": 0.3,
    
    # 追踪配置
    "recognize_interval_frames": 2,
    "iou_threshold": 0.2,
    "track_max_age": 30,
    "track_min_hits": 1,
    "kalman_process_noise": 0.1,
    "kalman_measure_noise": 0.5,
    
    # 队列配置
    "max_task_queue_size": 50,
    "max_result_queue_size": 50,
    
    # 字体配置
    "font_paths": [
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ],
    
    # 调试模式
    "debug_mode": False,
}

# 颜色池
COLOR_POOL = [
    (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255),
    (0, 128, 255), (128, 0, 255), (255, 255, 0), (0, 255, 128),
]

# 人名颜色映射
name_color_map = {}