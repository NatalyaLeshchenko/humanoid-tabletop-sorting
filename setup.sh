#!/bin/bash
# Installs Python dependencies into the simulator image's system Python (3.10) without breaking ROS 2:
# NumPy stays 1.x (the image's OpenCV/ROS are built for it); torch is the CPU build (YOLO11n runs fast on CPU).
set -e
cd "$(dirname "$0")"
PY=/usr/bin/python3
printf 'numpy==1.26.4\nscipy==1.13.1\n' > /tmp/team012-constraints.txt
$PY -m pip install -c /tmp/team012-constraints.txt numpy==1.26.4 scipy==1.13.1 \
    torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple
$PY -m pip install -c /tmp/team012-constraints.txt ultralytics==8.3.40
# Model weights live in the repo (6 MB); point the report at them.
printf '{"weights": "%s/vision/models/best.pt"}\n' "$(pwd)" > vision/training_report.json
# Ultralytics draws result images with a font it would otherwise download at run time (no internet then).
YOLO_CONFIG_DIR="$(pwd)/vision/config" $PY -c "from ultralytics.utils.checks import check_font; check_font('Arial.ttf')"
$PY -c "import numpy, scipy, cv2, torch, ultralytics; print('[setup] numpy', numpy.__version__, 'cv2', cv2.__version__, 'torch', torch.__version__, 'ultralytics', ultralytics.__version__)"
