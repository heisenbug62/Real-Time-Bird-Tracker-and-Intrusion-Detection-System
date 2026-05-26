# 🐦 Bird Detection and Intrusion Monitoring System (YOLOv8)

## 📌 Overview
A real-time computer vision system that detects and tracks birds in live webcam/video streams using YOLOv8 and OpenCV. The system also includes restricted-zone intrusion detection with real-time alerts based on object movement and geometric boundary logic.

---

## ⚙️ Features
- Real-time bird detection using YOLOv8  
- Object tracking with unique IDs  
- Restricted-zone intrusion detection using boundary logic  
- Live visual overlays (bounding boxes, labels, alerts)  
- Lightweight real-time video processing  

---

## 🧠 Working Principle
- Captures live video from webcam or file  
- YOLOv8 detects objects frame-by-frame  
- Tracking assigns unique IDs to detected birds  
- Bird center points are checked against a virtual boundary line  
- Alerts are triggered when intrusion occurs  

---

## 🛠 Tech Stack
- Python  
- OpenCV  
- YOLOv8 (Ultralytics)  
- NumPy  

---

## 🚀 Installation & Setup

```bash
git clone https://github.com/your-username/bird-detection-system.git
cd bird-detection-system

pip install ultralytics opencv-python numpy
