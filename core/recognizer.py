#!/usr/bin/env python3
"""
异步识别模块
后台线程进行人脸识别，不阻塞主视频流
"""
import threading
from queue import Queue, Empty, Full

from config import CONFIG
from utils import calculate_iou


class AsyncRecognizer:
    """
    异步识别器
    使用生产者-消费者模式，后台线程处理识别任务
    """
    
    def __init__(self, face_app, database):
        """
        初始化识别器
        
        Args:
            face_app: FaceAnalysis模型实例
            database: FaceDatabase实例
        """
        self.app = face_app
        self.db = database
        
        # 任务队列（待识别）
        self.task_queue = Queue(maxsize=CONFIG["max_task_queue_size"])
        
        # 结果队列（已识别）
        self.result_queue = Queue(maxsize=CONFIG["max_result_queue_size"])
        
        # 运行状态
        self.running = True
        
        # 启动后台线程
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()
        
        print("✅ 异步识别线程已启动")
    
    def submit(self, tid, frame, bbox, kps, det_score):
        """
        提交识别任务
        
        Args:
            tid: 追踪器ID
            frame: 当前帧图像
            bbox: 人脸边界框
            kps: 关键点
            det_score: 检测置信度
        
        Returns:
            bool: 是否成功提交
        """
        try:
            self.task_queue.put(
                (tid, frame, bbox, kps, det_score), 
                block=False
            )
            return True
        except Full:
            print("⚠️ 识别队列已满，丢弃任务")
            return False
    
    def _worker(self):
        """
        后台工作线程
        持续从队列取任务并处理
        """
        while self.running:
            try:
                # 从队列取任务（阻塞等待，超时0.1秒）
                task = self.task_queue.get(timeout=0.1)
            except Empty:
                continue
            
            tid, frame, bbox, kps, det_score = task
            
            try:
                # 提取特征（GPU计算，50-200ms）
                faces = self.app.get(frame)
                
                if faces:
                    # 找到与目标框最匹配的人脸
                    best_face = max(
                        faces,
                        key=lambda f: calculate_iou(f.bbox, bbox)
                    )
                    
                    # 比对数据库
                    name, score = self.db.search(best_face.embedding)
                    
                    # 返回结果
                    self.result_queue.put((tid, name, score))
                else:
                    self.result_queue.put((tid, "strangers", 0.0))
            
            except Exception as e:
                print(f"⚠️ 识别错误: {e}")
                self.result_queue.put((tid, "strangers", 0.0))
    
    def collect_results(self):
        """
        收集已完成的识别结果
        
        Returns:
            list: [(tid, name, score), ...]
        """
        results = []
        while not self.result_queue.empty():
            results.append(self.result_queue.get())
        return results
    
    def stop(self):
        """停止识别线程"""
        self.running = False
        self.thread.join(timeout=1.0)
        print("🛑 异步识别线程已停止")