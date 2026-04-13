#!/usr/bin/env python3
"""
视频处理模块
负责视频流读取、人脸检测、画面绘制
"""
import time
import cv2
import numpy as np
import threading

import insightface
from insightface.app import FaceAnalysis

from config import CONFIG
from utils import cv2_put_chinese_text, debug_log
from database import FaceDatabase
from core.tracker import FaceTracker
from core.enroller import FaceEnroller
from core.recognizer import AsyncRecognizer


class VideoProcessor:
    """
    视频处理器
    管理视频流、人脸检测、追踪、识别全流程
    """
    
    def __init__(self):
        """初始化视频处理器"""
        # 全局状态
        self.latest_frame = None
        self.frame_lock = threading.Lock()
        self.frame_count = 0
        
        # 组件（延迟初始化）
        self.face_app = None
        self.db = None
        self.tracker = None
        self.recognizer = None
        self.enroller = None
        
        # 图像中心点
        self.img_center_x = CONFIG["stream_width"] // 2
        self.img_center_y = CONFIG["stream_height"] // 2
        
        # 运行状态
        self.running = False
    
    def initialize(self):
        """初始化所有组件"""
        print("🚀 初始化视频处理器...")
        
        # 1. 加载人脸模型
        print("📦 加载人脸模型...")
        self.face_app = FaceAnalysis(name=CONFIG["model_name"])
        self.face_app.prepare(
            ctx_id=0, 
            det_size=CONFIG["detect_resolution"]
        )
        print("✅ 模型加载完成")
        
        # 2. 初始化数据库
        self.db = FaceDatabase()
        
        # 3. 初始化追踪器
        self.tracker = FaceTracker()
        
        # 4. 初始化识别器
        self.recognizer = AsyncRecognizer(self.face_app, self.db)
        
        # 5. 初始化录入器
        self.enroller = FaceEnroller(self.db)
        
        print("✅ 初始化完成")
    
    def process_frame(self, frame):
        """
        处理单帧
        
        Args:
            frame: 输入帧图像
        
        Returns:
            processed_frame: 处理后的帧
        """
        self.frame_count += 1
        
        # 1. 收集识别结果
        for tid, name, score in self.recognizer.collect_results():
            self.tracker.process_recognition_result(
                tid, name, score, self.frame_count
            )
        
        # 2. 人脸检测
        bboxes, kpss = self.face_app.det_model.detect(frame)
        
        # 3. 更新追踪器
        if bboxes is not None:
            det_scores = [0.9] * len(bboxes)  # 简化处理
            self.tracker.update(bboxes, kpss, det_scores, self.frame_count)
        
        # 4. 提交识别任务
        for tracker in self.tracker.get_unconfirmed_pending(self.frame_count):
            success = self.recognizer.submit(
                tracker.track_id,
                frame,
                tracker.bbox,
                tracker.kps,
                0.9
            )
            if success:
                tracker.mark_pending(self.frame_count)
        
        # 5. 人脸录入
        if self.enroller.is_enrolling:
            # 构建人脸列表
            detected_faces = []
            if bboxes is not None:
                for i, bbox in enumerate(bboxes):
                    face = type('Face', (), {})()
                    face.bbox = bbox
                    face.kps = kpss[i] if kpss is not None else None
                    
                    # 提取特征
                    if kpss is not None:
                        faces = self.face_app.get(frame)
                        for f in faces:
                            if np.allclose(f.bbox, bbox, atol=5):
                                face.embedding = f.embedding
                                break
                    detected_faces.append(face)
            
            self.enroller.capture_frame(frame, None, detected_faces)
        
        # 6. 绘制结果
        self._draw_faces(frame, self.tracker.trackers)
        
        # 7. 更新全局帧
        with self.frame_lock:
            self.latest_frame = frame.copy()
        
        return frame
    
    def _draw_faces(self, frame, trackers):
        """
        在画面上绘制人脸框和信息
        
        Args:
            frame: 输入帧
            trackers: 追踪器字典
        """
        # 绘制中心十字线（录入辅助）
        if self.enroller.is_enrolling:
            cx, cy = self.img_center_x, self.img_center_y
            cv2.line(frame, (cx - 20, cy), (cx + 20, cy), (0, 255, 255), 2)
            cv2.line(frame, (cx, cy - 20), (cx, cy + 20), (0, 255, 255), 2)
            cv2.circle(frame, (cx, cy), 10, (0, 255, 255), 2)
        
        # 绘制每个人脸
        for tid, tracker in trackers.items():
            bbox = tracker.bbox.astype(int)
            color = tracker.color
            
            # 绘制边界框
            cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            
            # 绘制ID
            label = f"ID:{tid}"
            if tracker.is_locked:
                label = f"{tracker.name} ({tracker.score:.2f})"
            elif tracker.is_pending:
                label = f"ID:{tid} (识别中...)"
            
            # 中文标签
            frame = cv2_put_chinese_text(
                frame, label, (bbox[0], bbox[1] - 30), color, 20
            )
            
            # 绘制关键点
            if tracker.kps is not None:
                for kp in tracker.kps:
                    cv2.circle(frame, tuple(kp.astype(int)), 2, color, -1)
        
        # 绘制录入状态
        if self.enroller.is_enrolling:
            status = self.enroller.get_status()
            msg = f"录入 {status['name']}: {status['progress']}/{status['target']}"
            frame = cv2_put_chinese_text(
                frame, msg, (10, 30), (0, 255, 255), 24
            )
        
        # 绘制FPS
        fps_text = f"Frame: {self.frame_count}"
        cv2.putText(frame, fps_text, (10, frame.shape[0] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    def get_latest_frame(self):
        """
        获取最新帧
        
        Returns:
            frame: 最新帧图像或None
        """
        with self.frame_lock:
            return self.latest_frame.copy() if self.latest_frame is not None else None
    
    def run(self):
        """主循环（在独立线程中运行）"""
        self.running = True
        
        # 初始化
        self.initialize()
        
        # 打开视频流
        print(f"📹 打开视频流: {CONFIG['rtsp_source']}")
        cap = cv2.VideoCapture(CONFIG["rtsp_source"])
        
        if not cap.isOpened():
            print("❌ 无法打开视频流")
            self.running = False
            return
        
        print("✅ 视频流已打开")
        
        # 主循环
        while self.running:
            ret, frame = cap.read()
            
            if not ret:
                print("⚠️ 读取失败，尝试重连...")
                time.sleep(3)
                cap = cv2.VideoCapture(CONFIG["rtsp_source"])
                continue
            
            # 处理帧
            self.process_frame(frame)
        
        # 清理
        cap.release()
        self.recognizer.stop()
        print("🛑 视频处理器已停止")
    
    def stop(self):
        """停止处理"""
        self.running = False