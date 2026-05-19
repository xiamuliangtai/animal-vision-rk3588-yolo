import cv2
import time
from pathlib import Path

device = "/dev/video12"

save_dir = Path("../data/images")
save_dir.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(device, cv2.CAP_V4L2)

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    raise RuntimeError(f"无法打开摄像头: {device}")

print("摄像头已打开，开始保存 20 张图片")

for i in range(20):
    ok, frame = cap.read()

    if not ok:
        print(f"第 {i} 帧读取失败")
        time.sleep(0.2)
        continue

    path = save_dir / f"camera12_{i:03d}.jpg"
    cv2.imwrite(str(path), frame)
    print("保存:", path, "shape:", frame.shape)
    time.sleep(0.2)

cap.release()
print("测试完成")
