#!/usr/bin/env python3
"""
人脸数据库管理模块
使用JSON文件存储人脸特征
"""
import os
import json
import threading
import numpy as np
from datetime import datetime

from config import CONFIG
from utils import debug_log


class FaceDatabase:
    """
    人脸数据库类
    支持人脸录入、删除、查询等功能
    """
    
    def __init__(self, path=None):
        """
        初始化数据库
        
        Args:
            path: 数据库文件路径，默认使用CONFIG中的配置
        """
        self.path = path or CONFIG["database_path"]
        self.data = self.load()
        self.lock = threading.Lock()
    
    def load(self):
        """从JSON文件加载数据库"""
        if os.path.exists(self.path):
            try:
                with open(self.path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                print(f"⚠️ 加载数据库失败：{e}")
        return {}
    
    def save(self):
        """保存数据库到JSON文件"""
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, 'w', encoding='utf-8') as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
            print(f"💾 保存数据库：{len(self.data)} 人")
            return True
        except Exception as e:
            print(f"⚠️ 保存数据库失败：{e}")
            return False
    
    def enroll(self, name, features):
        """
        录入新人脸
        
        Args:
            name: 人名
            features: 特征向量列表，每个元素是512维向量
        
        Returns:
            bool: 是否成功
        """
        with self.lock:
            if name not in self.data:
                self.data[name] = {
                    "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "features": []
                }
            
            # 确保特征是list格式
            for feat in features:
                if isinstance(feat, np.ndarray):
                    self.data[name]["features"].append(feat.tolist())
                elif isinstance(feat, list):
                    self.data[name]["features"].append(feat)
            
            self.save()
            count = len(self.data[name]["features"])
            
            if self.data[name]["features"]:
                feat = np.array(self.data[name]["features"][0])
                print(f"\n✅ 录入成功：{name} (共{count}个特征，维度：{feat.shape})")
            
            return True
    
    def delete(self, name):
        """
        删除人脸
        
        Args:
            name: 人名
        
        Returns:
            bool: 是否成功
        """
        with self.lock:
            if name in self.data:
                del self.data[name]
                self.save()
                print(f"\n🗑️ 已删除：{name}")
                return True
            print(f"\n⚠️ 未找到：{name}")
            return False
    
    def list_all(self):
        """
        列出所有人脸
        
        Returns:
            dict: {人名: {特征数量, 创建时间}}
        """
        with self.lock:
            return {
                name: {
                    "feature_count": len(info["features"]),
                    "created_at": info["created_at"]
                }
                for name, info in self.data.items()
            }
    
    def search(self, embedding, debug=False):
        """
        搜索最相似的人脸
        
        Args:
            embedding: 查询的特征向量（512维）
            debug: 是否输出调试信息
        
        Returns:
            (name, score): 最相似的人名和分数
        """
        with self.lock:
            best_score, best_name = 0.0, "strangers"
            
            # 检查输入特征
            if embedding is None:
                return "strangers", 0.0
            
            if isinstance(embedding, list):
                embedding = np.array(embedding, dtype=np.float32)
            
            if embedding.size == 0 or not np.any(embedding):
                return "strangers", 0.0
            
            norm_embed = np.linalg.norm(embedding)
            if norm_embed == 0 or np.isnan(norm_embed) or np.isinf(norm_embed):
                return "strangers", 0.0
            
            # 遍历所有人脸
            for name, info in self.data.items():
                for stored_feat in info["features"]:
                    try:
                        if stored_feat is None:
                            continue
                        
                        stored_emb = np.array(stored_feat, dtype=np.float32)
                        if stored_emb.size == 0 or not np.any(stored_emb):
                            continue
                        
                        norm_stored = np.linalg.norm(stored_emb)
                        if norm_stored == 0 or np.isnan(norm_stored) or np.isinf(norm_stored):
                            continue
                        
                        # 安全计算余弦相似度
                        dot_product = np.dot(embedding, stored_emb)
                        denominator = norm_embed * norm_stored
                        
                        if denominator == 0:
                            continue
                        
                        score = dot_product / denominator
                        score = np.clip(score, -1.0, 1.0)
                        
                        if debug and CONFIG["debug_mode"]:
                            debug_log(f"🔍 比对 {name}: 分数={score:.3f}")
                        
                        if score > best_score:
                            best_score, best_name = score, name
                    
                    except Exception as e:
                        if debug and CONFIG["debug_mode"]:
                            debug_log(f"⚠️ 比对 {name} 异常：{e}")
                        continue
            
            result = best_name if best_score > CONFIG["threshold"] else "strangers"
            
            if CONFIG["debug_mode"]:
                debug_log(f"🎯 识别结果：{result} (最佳分数：{best_score:.3f})")
            
            return result, best_score