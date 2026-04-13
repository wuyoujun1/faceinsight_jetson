#!/usr/bin/env python3
"""
人脸录入模块
用于采集人脸特征并保存到数据库
"""
import time
import threading
import numpy as np

from config import CONFIG
from utils import select_center_face


class FaceEnroller:
    """
    人脸录入器
    采集多帧人脸特征并保存
    """
    
    def __init__(self, database):
        """
        初始化录入器
        
        Args:
            database: FaceDatabase实例
        """
        self.database = database
        
        # 录入状态
        self.is_enrolling = False
        self.enroll_name = ""
        self.captured_features = []
        self.last_enroll_time = 0
        
        # 统计信息
        self.detect_count = 0
        self.valid_count = 0
        self.fail_count = 0
        self.center_distance = 0
        
        # 线程锁
        self.lock = threading.Lock()
    
    def start_enroll(self, name):
        """
        开始录入
        
        Args:
            name: 人名
        
        Returns:
            (success, message): 是否成功和提示信息
        """
        with self.lock:
            if self.is_enrolling:
                return False, "已有录入任务进行中"
            
            self.is_enrolling = True
            self.enroll_name = name
            self.captured_features = []
            self.last_enroll_time = 0
            self.valid_count = 0
            self.fail_count = 0
            
            print(f"\n🎯 开始录入：{name}")
        
        return True, f"📸 请面对摄像头中心，采集 {CONFIG['enroll_frames']} 帧"
    
    def capture_frame(self, frame, frame_bbox, detected_faces):
        """
        采集一帧
        
        Args:
            frame: 当前帧图像
            frame_bbox: 帧边界框（未使用，保持兼容）
            detected_faces: 检测到的人脸列表
        
        Returns:
            (success, message): 是否成功和提示信息
        """
        with self.lock:
            if not self.is_enrolling:
                return False, "未处于录入状态"
            
            current_time = time.time()
            
            # 检查时间间隔
            if current_time - self.last_enroll_time < CONFIG["enroll_interval"]:
                return False, "⏳ 间隔太短"
            
            # 检查是否检测到人脸
            if not detected_faces:
                self.fail_count += 1
                return False, f"⏳ 未检测到人脸 (失败{self.fail_count}次)"
            
            # 选择中心人脸
            img_center_x = CONFIG["stream_width"] // 2
            img_center_y = CONFIG["stream_height"] // 2
            best_face = select_center_face(detected_faces, img_center_x, img_center_y)
            
            if best_face is None:
                self.fail_count += 1
                return False, "⚠️ 无法选择人脸"
            
            # 更新统计
            self.center_distance = ((
                (best_face.bbox[0] + best_face.bbox[2]) / 2 - img_center_x
            ) ** 2 + (
                (best_face.bbox[1] + best_face.bbox[3]) / 2 - img_center_y
            ) ** 2) ** 0.5
            self.detect_count = len(detected_faces)
            
            # 检查特征是否有效
            if best_face.embedding is None:
                self.fail_count += 1
                return False, "⚠️ 特征为空"
            
            embedding = np.array(best_face.embedding, dtype=np.float32)
            
            if embedding.size == 0 or np.all(embedding == 0) or np.isnan(embedding).any():
                self.fail_count += 1
                return False, "⚠️ 特征无效"
            
            # 采集成功
            self.captured_features.append(embedding)
            self.last_enroll_time = current_time
            self.valid_count += 1
            
            progress = len(self.captured_features)
            total = CONFIG["enroll_frames"]
            
            # 检查是否完成
            if progress >= total:
                features_list = [feat.tolist() for feat in self.captured_features]
                
                if self.database.enroll(self.enroll_name, features_list):
                    enroll_name = self.enroll_name
                    self.is_enrolling = False
                    self.enroll_name = ""
                    self.captured_features = []
                    return True, f"✅ 录入成功！{enroll_name}"
                else:
                    return False, "❌ 保存失败"
            
            return True, f"📸 {progress}/{total} | 检测:{self.detect_count}人 | 距离:{self.center_distance:.0f}px"
    
    def cancel_enroll(self):
        """
        取消录入
        
        Returns:
            bool: 是否成功取消
        """
        with self.lock:
            if self.is_enrolling:
                self.is_enrolling = False
                self.enroll_name = ""
                self.captured_features = []
                print("   ❌ 录入已取消")
                return True
        return False
    
    def get_status(self):
        """
        获取录入状态
        
        Returns:
            dict: 当前状态信息
        """
        with self.lock:
            return {
                "active": self.is_enrolling,
                "name": self.enroll_name,
                "progress": len(self.captured_features),
                "target": CONFIG["enroll_frames"],
                "detect_count": self.detect_count,
                "valid_count": self.valid_count,
                "fail_count": self.fail_count,
                "center_distance": self.center_distance
            }