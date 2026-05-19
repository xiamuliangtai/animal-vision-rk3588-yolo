# RK3588 Animal Vision YOLO

This project is an RK3588-based animal vision node for UAV patrol experiments.

## Current status

- Board: RK3588
- OS: Ubuntu 20.04
- Python: 3.8
- Camera device: /dev/video12
- Camera format: 1280x720 MJPG
- OpenCV tested
- YOLOv8 .pt inference tested on RK3588

## Model class order

The current YOLO model internal classes are:

0: peacock / 孔雀
1: tiger / 老虎
2: elephant / 大象
3: wolf / 狼
4: monkey / 猴子

## Protocol animal code

The protocol animal codes are fixed as:

0: elephant / 大象
1: tiger / 老虎
2: wolf / 狼
3: monkey / 猴子
4: peacock / 孔雀

## Class mapping

Model class to protocol animal code:

model 0 peacock  -> protocol 4 peacock
model 1 tiger    -> protocol 1 tiger
model 2 elephant -> protocol 0 elephant
model 3 wolf     -> protocol 2 wolf
model 4 monkey   -> protocol 3 monkey

## Run camera YOLO test

cd ~/animal_vision/src
source ../.venv/bin/activate
python pt_camera_test_fixed.py --model ../models/best.pt --seconds 30 --conf 0.25

## Notes

Model files such as .pt, .onnx, .rknn are not committed to Git.

Logs, datasets, captured images, videos, and virtual environments are also not committed.
