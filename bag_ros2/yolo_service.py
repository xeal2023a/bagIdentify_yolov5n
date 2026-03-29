#!/usr/bin/env python3
"""
YOLO inference service using Flask.
Receives images via HTTP POST, returns detection results.
Uses exact same preprocessing as detect.py
"""

import sys
import os
import base64
import io

sys.path.insert(0, '/home/zhongxiaye/bag/yolov5')

import torch
from models.common import DetectMultiBackend
from utils.general import non_max_suppression, scale_boxes
from utils.augmentations import letterbox
from flask import Flask, request, jsonify
from PIL import Image
import numpy as np
import cv2

app = Flask(__name__)

# Global model
model = None
device = None
stride = 32
imgsz = [640, 640]
names = None

def load_model():
    global model, device, stride, imgsz, names
    model_path = '/home/zhongxiaye/bag/yolov5/runs/train/exp5_cpu_finetune/weights/best.pt'
    device = torch.device('cpu')
    print(f"Loading model from {model_path}...")
    model = DetectMultiBackend(model_path, device=device)
    stride = model.stride
    names = model.names if hasattr(model, 'names') else {0: 'bag'}
    print(f"Model loaded successfully! Stride: {stride}, Names: {names}")

@app.route('/detect', methods=['POST'])
def detect():
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500

    try:
        # Get image from request
        if 'image' not in request.json:
            return jsonify({'error': 'No image in request'}), 400

        # Decode base64 image (same as detect.py LoadImages)
        img_data = base64.b64decode(request.json['image'])
        pil_img = Image.open(io.BytesIO(img_data))
        im0 = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)  # original frame BGR

        # Preprocess: letterbox (exact same as detect.py line 398)
        img = letterbox(im0, imgsz, stride=stride, auto=True)[0]  # padded resize
        img = img.transpose((2, 0, 1))  # HWC to CHW
        img = np.ascontiguousarray(img[::-1])  # BGR to RGB, contiguous

        # Convert to tensor (same as detect.py lines 186-190)
        im = torch.from_numpy(img).to(device)
        im = im.float()  # uint8 to fp16/32
        im /= 255  # 0 - 255 to 0.0 - 1.0
        if len(im.shape) == 3:
            im = im[None]  # expand for batch dim

        # Run inference (same as detect.py line 206)
        with torch.no_grad():
            pred = model(im, augment=False, visualize=False)
            pred = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45)

        # Process predictions (same as detect.py lines 244-246)
        results = []
        if len(pred[0]):
            # Rescale boxes from img_size to original im0 size
            det = pred[0].clone()
            det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()

            for *xyxy, conf, cls in det:
                x1, y1, x2, y2 = map(int, xyxy)
                results.append({
                    'box': [x1, y1, x2, y2],
                    'confidence': float(conf),
                    'class': int(cls)
                })

        return jsonify({
            'success': True,
            'detections': results
        })

    except Exception as e:
        import traceback
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model_loaded': model is not None})

if __name__ == '__main__':
    load_model()
    app.run(host='0.0.0.0', port=5000, debug=False)
