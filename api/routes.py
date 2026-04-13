#!/usr/bin/env python3
"""
Flask路由定义
提供HTTP API接口
"""
import time
import cv2
from flask import Flask, Response, request, jsonify

from config import CONFIG


def create_app(video_processor):
    """
    创建Flask应用
    
    Args:
        video_processor: VideoProcessor实例
    
    Returns:
        Flask: Flask应用实例
    """
    app = Flask(__name__)
    
    # ==================== 视频流路由 ====================
    
    @app.route('/video_feed')
    def video_feed():
        """
        MJPEG视频流
        浏览器访问此地址可看到实时视频
        """
        def generate():
            while True:
                frame = video_processor.get_latest_frame()
                
                if frame is not None:
                    # 压缩为JPEG
                    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), CONFIG["jpeg_quality"]]
                    ret, buffer = cv2.imencode('.jpg', frame, encode_param)
                    
                    if ret:
                        yield (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n\r\n' + 
                               buffer.tobytes() + b'\r\n')
                
                # 控制帧率
                time.sleep(1 / CONFIG["web_fps"])
        
        return Response(
            generate(),
            mimetype='multipart/x-mixed-replace; boundary=frame'
        )
    
    # ==================== 录入API ====================
    
    @app.route('/api/enroll/start', methods=['POST'])
    def api_enroll_start():
        """
        开始录入人脸
        
        Request Body:
            {"name": "张三"}
        
        Response:
            {"success": true, "message": "..."}
        """
        data = request.get_json()
        if not data or 'name' not in data:
            return jsonify({"success": False, "message": "缺少name参数"}), 400
        
        name = data['name']
        success, msg = video_processor.enroller.start_enroll(name)
        return jsonify({"success": success, "message": msg})
    
    @app.route('/api/enroll/cancel', methods=['POST'])
    def api_enroll_cancel():
        """
        取消录入
        
        Response:
            {"success": true, "message": "..."}
        """
        success = video_processor.enroller.cancel_enroll()
        return jsonify({
            "success": success,
            "message": "已取消录入" if success else "没有进行中的录入任务"
        })
    
    @app.route('/api/enroll/status', methods=['GET'])
    def api_enroll_status():
        """
        获取录入状态
        
        Response:
            {
                "active": true,
                "name": "张三",
                "progress": 3,
                "target": 7,
                ...
            }
        """
        status = video_processor.enroller.get_status()
        return jsonify(status)
    
    # ==================== 数据库API ====================
    
    @app.route('/api/database', methods=['GET'])
    def api_database():
        """
        查询人脸库
        
        Response:
            {
                "张三": {"feature_count": 7, "created_at": "2024-01-01 12:00:00"},
                ...
            }
        """
        return jsonify(video_processor.db.list_all())
    
    @app.route('/api/database/delete', methods=['POST'])
    def api_database_delete():
        """
        删除人脸
        
        Request Body:
            {"name": "张三"}
        
        Response:
            {"success": true, "message": "..."}
        """
        data = request.get_json()
        if not data or 'name' not in data:
            return jsonify({"success": False, "message": "缺少name参数"}), 400
        
        name = data['name']
        success = video_processor.db.delete(name)
        return jsonify({
            "success": success,
            "message": f"已删除 {name}" if success else f"未找到 {name}"
        })
    
    # ==================== 状态API ====================
    
    @app.route('/api/status', methods=['GET'])
    def api_status():
        """
        获取系统状态
        
        Response:
            {
                "frame_count": 1234,
                "tracker_count": 2,
                "database_count": 5
            }
        """
        return jsonify({
            "frame_count": video_processor.frame_count,
            "tracker_count": len(video_processor.tracker.trackers),
            "database_count": len(video_processor.db.data)
        })
    
    # ==================== 主页 ====================
    
    @app.route('/')
    def index():
        """主页"""
        return '''
        <!DOCTYPE html>
        <html>
        <head>
            <title>人脸识别系统</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 20px; }
                .container { max-width: 1200px; margin: 0 auto; }
                .video-container { margin: 20px 0; }
                img { max-width: 100%; border: 1px solid #ccc; }
                .api-section { margin: 20px 0; padding: 15px; background: #f5f5f5; }
                code { background: #e0e0e0; padding: 2px 5px; }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>🎯 人脸识别系统</h1>
                
                <div class="video-container">
                    <h2>实时视频</h2>
                    <img src="/video_feed" alt="视频流">
                </div>
                
                <div class="api-section">
                    <h2>API接口</h2>
                    <ul>
                        <li><code>POST /api/enroll/start</code> - 开始录入</li>
                        <li><code>POST /api/enroll/cancel</code> - 取消录入</li>
                        <li><code>GET /api/enroll/status</code> - 录入状态</li>
                        <li><code>GET /api/database</code> - 查询人脸库</li>
                        <li><code>POST /api/database/delete</code> - 删除人脸</li>
                        <li><code>GET /api/status</code> - 系统状态</li>
                    </ul>
                </div>
            </div>
        </body>
        </html>
        '''
    
    return app