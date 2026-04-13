#!/usr/bin/env python3
"""
人脸识别系统 - 主入口
基于InsightFace的人脸检测与识别系统

使用方法:
    python main.py

访问:
    http://localhost:5000 - Web界面
    http://localhost:5000/video_feed - 视频流
"""
import sys
import os

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import threading
import signal

from config import CONFIG
from core import VideoProcessor
from api import create_app


def main():
    """主函数"""
    print("=" * 60)
    print("🚀 人脸识别系统启动")
    print("=" * 60)
    
    # 创建视频处理器
    video_processor = VideoProcessor()
    
    # 启动视频处理线程
    video_thread = threading.Thread(target=video_processor.run, daemon=True)
    video_thread.start()
    
    # 创建Flask应用
    app = create_app(video_processor)
    
    # 信号处理（优雅退出）
    def signal_handler(sig, frame):
        print("\n🛑 收到退出信号")
        video_processor.stop()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # 启动Web服务器
    print(f"\n🌐 访问地址: http://{CONFIG['local_ip']}:{CONFIG['web_port']}")
    print("=" * 60)
    
    app.run(
        host='0.0.0.0',
        port=CONFIG["web_port"],
        threaded=True,
        debug=False
    )


if __name__ == '__main__':
    main()