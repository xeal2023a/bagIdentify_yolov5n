#!/bin/bash
# Run YOLO service and ROS2 bag_identify node

cd ~/bag_ros2

# Start YOLO service in background with conda
echo "Starting YOLO service..."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate bagIdentify
python3 yolo_service.py &
YOLO_PID=$!

# Wait for service to start (model loading takes time)
sleep 10

# Check if service is running
curl -s http://localhost:5000/health || {
    echo "YOLO service failed to start"
    kill $YOLO_PID 2>/dev/null
    exit 1
}

echo "YOLO service started (PID: $YOLO_PID)"
echo "Starting ROS2 bag_identify_node..."

# Setup ROS2 environment
source /opt/ros/humble/setup.bash
source install/setup.bash

# Ensure system python3 is used (remove conda python from PATH temporarily)
export PATH=/usr/bin:$PATH

# Run ROS2 node with system python3
/usr/bin/python3 install/bag_identify/lib/python3.10/site-packages/bag_identify/bag_identify_node.py

# Cleanup
kill $YOLO_PID 2>/dev/null
