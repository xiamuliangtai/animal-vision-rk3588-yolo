import cv2
import time
from pathlib import Path

device = "/dev/video12"
width = 1280
height = 720
fps_set = 30

save_dir = Path("../data/images")
save_dir.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(device, cv2.CAP_V4L2)

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
cap.set(cv2.CAP_PROP_FPS, fps_set)

if not cap.isOpened():
    raise RuntimeError(f"无法打开摄像头: {device}")

actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
actual_fps = cap.get(cv2.CAP_PROP_FPS)
fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
fourcc_str = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])

print("摄像头打开成功")
print("实际宽度:", actual_width)
print("实际高度:", actual_height)
print("实际 FPS 设置值:", actual_fps)
print("实际 FOURCC:", fourcc_str)

frame_count = 0
failed_count = 0
start_time = time.time()
last_print = start_time

while True:
    ok, frame = cap.read()

    if not ok:
        failed_count += 1
        print("读帧失败:", failed_count)
        time.sleep(0.05)
        continue

    frame_count += 1

    if frame_count in [1, 30, 60, 90, 120]:
        path = save_dir / f"fps_test_{frame_count:04d}.jpg"
        cv2.imwrite(str(path), frame)
        print("保存测试图:", path, "shape:", frame.shape)

    now = time.time()

    if now - last_print >= 1.0:
        elapsed = now - start_time
        measured_fps = frame_count / elapsed
        print(f"运行 {elapsed:.1f}s, 总帧数 {frame_count}, 实测平均 FPS {measured_fps:.2f}, 失败帧 {failed_count}")
        last_print = now

    if now - start_time >= 20:
        break

cap.release()
print("测试结束")
