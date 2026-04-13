#!/usr/bin/env python3
"""
人脸追踪模块
包含卡尔曼滤波追踪器和多目标追踪管理
"""
import cv2
import numpy as np

from config import CONFIG, COLOR_POOL, name_color_map
from utils import calculate_iou, debug_log


class KalmanTracker:
    """
    卡尔曼滤波追踪器
    用于追踪单个人脸，保持ID一致性
    """
    
    def __init__(self, track_id, bbox, kps=None, embedding=None):
        """
        初始化追踪器
        
        Args:
            track_id: 追踪ID
            bbox: 边界框 [x1, y1, x2, y2]
            kps: 关键点
            embedding: 特征向量
        """
        self.track_id = track_id
        self.age = 0
        self.hits = 0
        self.time_since_update = 0
        
        # 卡尔曼滤波器（8维状态：位置+速度）
        self.kf = cv2.KalmanFilter(8, 4)
        
        # 测量矩阵（只测量位置）
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0],
        ], np.float32)
        
        # 状态转移矩阵（预测下一帧）
        self.kf.transitionMatrix = np.array([
            [1, 0, 0, 0, 1, 0, 0, 0],  # cx' = cx + vcx
            [0, 1, 0, 0, 0, 1, 0, 0],  # cy' = cy + vcy
            [0, 0, 1, 0, 0, 0, 1, 0],  # w' = w + vw
            [0, 0, 0, 1, 0, 0, 0, 1],  # h' = h + vh
            [0, 0, 0, 0, 1, 0, 0, 0],  # vcx' = vcx
            [0, 0, 0, 0, 0, 1, 0, 0],  # vcy' = vcy
            [0, 0, 0, 0, 0, 0, 1, 0],  # vw' = vw
            [0, 0, 0, 0, 0, 0, 0, 1],  # vh' = vh
        ], np.float32)
        
        # 噪声协方差
        self.kf.processNoiseCov = np.eye(8, dtype=np.float32) * CONFIG["kalman_process_noise"]
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * CONFIG["kalman_measure_noise"]
        
        # 初始化状态
        cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        self.kf.statePost[:4, 0] = np.array([cx, cy, w, h], np.float32)
        
        # 当前状态
        self.bbox = bbox
        self.kps = kps
        self.embedding = embedding
        self.predicted_bbox = bbox.astype(np.int32)
        
        # 识别状态
        self.is_locked = False
        self.name = "未确定"
        self.score = 0.0
        self.color = (0, 165, 255)
        self.confirmed = False
        
        # 识别控制
        self.last_recognize_frame = 0
        self.is_pending = False
    
    def predict(self, current_frame):
        """
        预测下一帧位置
        
        Args:
            current_frame: 当前帧号
        
        Returns:
            predicted_bbox: 预测的边界框
        """
        self.age += 1
        self.time_since_update += 1
        
        if self.is_locked:
            # 已锁定身份，使用卡尔曼预测
            self.kf.predict()
            cx, cy, w, h = self.kf.statePre[:4, 0]
            x1, y1 = int(cx - w / 2), int(cy - h / 2)
            x2, y2 = int(cx + w / 2), int(cy + h / 2)
            self.predicted_bbox = np.array([max(0, x1), max(0, y1), x2, y2])
        else:
            # 未锁定，使用当前位置
            self.predicted_bbox = self.bbox.astype(np.int32)
        
        return self.predicted_bbox
    
    def update(self, bbox, kps=None, embedding=None):
        """
        用检测框更新追踪器
        
        Args:
            bbox: 检测到的边界框
            kps: 关键点
            embedding: 特征向量
        """
        self.hits += 1
        self.time_since_update = 0
        
        if self.is_locked:
            # 卡尔曼修正
            cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            measurement = np.array([[cx], [cy], [w], [h]], np.float32)
            self.kf.correct(measurement)
        
        self.bbox = bbox
        if kps is not None:
            self.kps = kps
        if embedding is not None:
            self.embedding = embedding
    
    def lock_identity(self, name, score):
        """
        锁定身份
        
        Args:
            name: 人名
            score: 置信度分数
        """
        self.is_locked = True
        self.name = name
        self.score = score
        self.color = self._get_color(name)
        self.confirmed = True
        
        # 重新初始化卡尔曼状态
        cx, cy = (self.bbox[0] + self.bbox[2]) / 2, (self.bbox[1] + self.bbox[3]) / 2
        w, h = self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1]
        self.kf.statePost[:4, 0] = np.array([cx, cy, w, h], np.float32)
        
        debug_log(f"🔒 Track-{self.track_id}: 已锁定为 {name} ({score:.2f})")
    
    def should_submit_recognition(self, current_frame):
        """
        判断是否应该提交识别任务
        
        Args:
            current_frame: 当前帧号
        
        Returns:
            bool: 是否应该提交
        """
        if self.is_locked:
            return False
        if self.is_pending:
            return False
        
        # 人脸尺寸检查
        face_w = self.bbox[2] - self.bbox[0]
        if face_w < CONFIG["min_face_size"]:
            return False
        
        # 帧间隔检查
        if current_frame - self.last_recognize_frame < CONFIG["recognize_interval_frames"]:
            return False
        
        # 命中次数检查
        if self.hits < CONFIG["track_min_hits"]:
            return False
        
        return True
    
    def mark_pending(self, current_frame):
        """标记为等待识别"""
        self.is_pending = True
        self.last_recognize_frame = current_frame
    
    def release_pending(self):
        """释放等待状态"""
        self.is_pending = False
    
    def mark_submit_failed(self):
        """标记提交失败"""
        self.is_pending = False
    
    def is_dead(self):
        """
        判断是否已丢失
        
        Returns:
            bool: 是否超过最大丢失帧数
        """
        return self.time_since_update > CONFIG["track_max_age"]
    
    def _get_color(self, name):
        """
        获取人名对应的颜色
        
        Args:
            name: 人名
        
        Returns:
            tuple: BGR颜色值
        """
        if name not in name_color_map:
            idx = len(name_color_map) % len(COLOR_POOL)
            name_color_map[name] = COLOR_POOL[idx]
        return name_color_map[name]


class FaceTracker:
    """
    人脸追踪管理器
    管理多个追踪器，处理检测框与追踪器的匹配
    """
    
    def __init__(self):
        self.trackers = {}  # {track_id: KalmanTracker}
        self.next_track_id = 1
    
    def update(self, bboxes, kpss, det_scores, current_frame):
        """
        更新所有追踪器
        
        Args:
            bboxes: 检测框列表
            kpss: 关键点列表
            det_scores: 检测置信度列表
            current_frame: 当前帧号
        
        Returns:
            list: 当前活跃的追踪器ID列表
        """
        n = len(bboxes) if bboxes is not None else 0
        
        # 1. 预测所有追踪器位置
        for t in self.trackers.values():
            t.predict(current_frame)
        
        # 2. 匹配检测框与追踪器
        if n > 0 and self.trackers:
            track_ids = list(self.trackers.keys())
            matched_tracks, matched_dets = set(), set()
            
            # 计算IOU矩阵
            iou_matrix = np.zeros((len(track_ids), n))
            for i, tid in enumerate(track_ids):
                for j in range(n):
                    iou_matrix[i, j] = calculate_iou(
                        self.trackers[tid].bbox, 
                        bboxes[j]
                    )
            
            # 匈牙利算法匹配（贪心版本）
            while iou_matrix.size > 0:
                max_idx = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
                
                if iou_matrix[max_idx] < CONFIG["iou_threshold"]:
                    break
                
                i, j = max_idx
                tid = track_ids[i]
                
                # 匹配成功，更新追踪器
                kps = kpss[j] if kpss is not None and j < len(kpss) else None
                self.trackers[tid].update(bboxes[j], kps=kps)
                
                matched_tracks.add(tid)
                matched_dets.add(j)
                
                # 标记为已使用
                iou_matrix[i, :] = -1
                iou_matrix[:, j] = -1
            
            # 3. 未匹配的检测框 → 创建新追踪器
            for j in range(n):
                if j not in matched_dets:
                    kps = kpss[j] if kpss is not None and j < len(kpss) else None
                    new_t = KalmanTracker(self.next_track_id, bboxes[j], kps=kps)
                    self.next_track_id += 1
                    self.trackers[new_t.track_id] = new_t
            
            # 4. 未匹配的追踪器 → 标记丢失
            for tid in track_ids:
                if tid not in matched_tracks:
                    self.trackers[tid].time_since_update += 1
        
        elif n > 0:
            # 没有追踪器，所有检测都创建新追踪器
            for j in range(n):
                kps = kpss[j] if kpss is not None and j < len(kpss) else None
                new_t = KalmanTracker(self.next_track_id, bboxes[j], kps=kps)
                self.next_track_id += 1
                self.trackers[new_t.track_id] = new_t
        
        # 5. 删除丢失太久的追踪器
        dead_ids = [tid for tid, t in self.trackers.items() if t.is_dead()]
        for tid in dead_ids:
            del self.trackers[tid]
        
        return list(self.trackers.keys())
    
    def has_unconfirmed(self):
        """
        检查是否有未确认的追踪器
        
        Returns:
            bool: 是否有未确认的追踪器
        """
        return any(not t.is_locked for t in self.trackers.values())
    
    def get_unconfirmed_pending(self, current_frame):
        """
        获取需要识别的追踪器
        
        Args:
            current_frame: 当前帧号
        
        Returns:
            list: 需要识别的追踪器列表
        """
        return [t for t in self.trackers.values() 
                if t.should_submit_recognition(current_frame)]
    
    def process_recognition_result(self, tid, name, score, current_frame):
        """
        处理识别结果
        
        Args:
            tid: 追踪器ID
            name: 识别出的人名
            score: 置信度分数
            current_frame: 当前帧号
        
        Returns:
            bool: 是否成功处理
        """
        if tid in self.trackers:
            t = self.trackers[tid]
            if t.is_locked:
                return False
            
            t.release_pending()
            
            if name != "strangers":
                t.lock_identity(name, score)
                return True
            else:
                t.mark_submit_failed()
        
        return False