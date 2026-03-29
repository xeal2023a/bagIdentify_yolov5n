#!/usr/bin/env python3
"""
ROS2 node for bag detection via YOLO HTTP service.
"""

import sys
import os

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import requests
import base64
import numpy as np


class BagIdentifyNode(Node):
    def __init__(self):
        super().__init__('bag_identify_node')

        # Parameters
        self.declare_parameter('yolo_service_url', 'http://localhost:5000/detect')
        self.declare_parameter('video_path', '/home/zhongxiaye/bag/VID_20260328_224947.mp4')
        self.declare_parameter('show_display', True)

        self.yolo_service_url = self.get_parameter('yolo_service_url').get_parameter_value().string_value
        self.video_path = self.get_parameter('video_path').get_parameter_value().string_value
        self.show_display = self.get_parameter('show_display').get_parameter_value().bool_value

        self.get_logger().info(f'YOLO Service: {self.yolo_service_url}')
        self.get_logger().info(f'Video: {self.video_path}')

        self.bridge = CvBridge()

        # Open video file
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            self.get_logger().error(f'Failed to open video: {self.video_path}')
            return

        self.get_logger().info('Video opened successfully. Starting detection...')

        # Timer for processing frames
        self.timer = self.create_timer(1/30, self.process_frame)

    def process_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().info('Video finished. Exiting...')
            cv2.destroyAllWindows()
            rclpy.shutdown()
            return

        # Encode frame as base64
        _, buffer = cv2.imencode('.jpg', frame)
        img_base64 = base64.b64encode(buffer).decode('utf-8')

        # Call YOLO service
        try:
            response = requests.post(
                self.yolo_service_url,
                json={'image': img_base64},
                timeout=5
            )
            result = response.json()
        except Exception as e:
            self.get_logger().error(f'YOLO service error: {e}')
            return

        # Draw boxes (coordinates are already in original frame size from scale_boxes)
        if self.show_display:
            display_frame = frame.copy()
            if result.get('success') and result.get('detections'):
                for det in result['detections']:
                    box = det['box']
                    x1, y1, x2, y2 = box
                    conf = det['confidence']

                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f'bag: {conf:.2f}'
                    cv2.putText(display_frame, label, (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    self.get_logger().info(f'Detected bag with confidence: {conf:.2f}')

            cv2.imshow('Bag Detection', display_frame)
            cv2.waitKey(1)

    def destroy_node(self):
        super().destroy_node()
        if self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()


def main(args=None):
    rclpy.init(args=args)
    node = BagIdentifyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
