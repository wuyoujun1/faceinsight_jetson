# 人脸识别系统

基于 InsightFace 的实时人脸识别系统，支持人脸录入、识别、追踪等功能。

## 项目结构

```
face_recognition_system/
├── config/                 # 配置模块
│   ├── __init__.py
│   └── settings.py         # 全局配置
├── core/                   # 核心模块
│   ├── __init__.py
│   ├── tracker.py          # 卡尔曼追踪器
│   ├── enroller.py         # 人脸录入器
│   ├── recognizer.py       # 异步识别器
│   └── video_processor.py  # 视频处理器
├── database/               # 数据库模块
│   ├── __init__.py
│   └── face_database.py    # 人脸数据库
├── utils/                  # 工具模块
│   ├── __init__.py
│   └── helpers.py          # 辅助函数
├── api/                    # API模块
│   ├── __init__.py
│   └── routes.py           # Flask路由
├── static/                 # 静态文件
├── templates/              # 模板文件
├── main.py                 # 主入口
├── requirements.txt        # 依赖列表
└── README.md               # 项目说明
```

## 功能特性

- ✅ **人脸检测**：基于 InsightFace 的高精度检测
- ✅ **人脸识别**：512维特征向量，余弦相似度比对
- ✅ **人脸追踪**：卡尔曼滤波 + IOU匹配，保持ID一致
- ✅ **异步识别**：后台线程处理，不卡顿视频流
- ✅ **人脸录入**：支持多帧采集，提高鲁棒性
- ✅ **Web界面**：实时视频流，HTTP API接口

## 安装

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载模型

```bash
# 自动下载 buffalo_s 模型
python -c "import insightface; insightface.app.FaceAnalysis(name='buffalo_s').prepare()"
```

## 使用

### 启动系统

```bash
python main.py
```

### 访问Web界面

打开浏览器访问：`http://localhost:5000`

### API接口

#### 1. 开始录入人脸

```bash
curl -X POST http://localhost:5000/api/enroll/start \
     -H "Content-Type: application/json" \
     -d '{"name": "张三"}'
```

#### 2. 取消录入

```bash
curl -X POST http://localhost:5000/api/enroll/cancel
```

#### 3. 查询录入状态

```bash
curl http://localhost:5000/api/enroll/status
```

#### 4. 查询人脸库

```bash
curl http://localhost:5000/api/database
```

#### 5. 删除人脸

```bash
curl -X POST http://localhost:5000/api/database/delete \
     -H "Content-Type: application/json" \
     -d '{"name": "张三"}'
```

#### 6. 系统状态

```bash
curl http://localhost:5000/api/status
```

## 配置说明

编辑 `config/settings.py` 修改配置：

```python
CONFIG = {
    # 视频源
    "rtsp_source": "rtsp://192.168.234.1:8554/test",
    
    # 识别阈值
    "threshold": 0.55,
    
    # 录入帧数
    "enroll_frames": 7,
    
    # 追踪配置
    "iou_threshold": 0.2,
    "track_max_age": 30,
    
    # ...
}
```

## 技术原理

### 1. 人脸检测
- 使用 InsightFace 的 buffalo_s 模型
- 检测人脸位置和5个关键点

### 2. 特征提取
- 512维特征向量
- 基于 ArcFace 算法

### 3. 人脸比对
- 余弦相似度计算
- 阈值 0.55 判断是否为同一人

### 4. 人脸追踪
- 卡尔曼滤波预测位置
- IOU匹配保持ID一致性
- 遮挡后重新匹配

### 5. 异步识别
- 生产者-消费者模式
- 队列缓冲，不阻塞视频流

## 性能优化

- **异步识别**：后台线程处理，主线程保持流畅
- **队列限制**：防止内存无限增长
- **帧率控制**：Web显示15fps，处理25fps
- **JPEG压缩**：降低带宽占用

## 注意事项

1. **GPU内存**：首次加载模型需要一定时间
2. **光线条件**：确保光线充足，提高识别率
3. **人脸角度**：正面识别效果最佳
4. **数据库**：人脸数据保存在 JSON 文件中

## 许可证

MIT License