import cv2
import time
import argparse
from pathlib import Path
from collections import Counter
from ultralytics import YOLO

ANIMAL_NAMES = {
    0: "elephant",
    1: "tiger",
    2: "wolf",
    3: "monkey",
    4: "peacock",
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="../models/best.pt")
    parser.add_argument("--device", default="/dev/video12")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--seconds", type=int, default=30)
    args = parser.parse_args()

    model = YOLO(args.model)

    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头: {args.device}")

    print("摄像头打开成功，开始 YOLO 推理")
    print("model:", args.model)

    start = time.time()
    last_print = start
    frame_id = 0
    fail_count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            fail_count += 1
            print("读帧失败:", fail_count)
            time.sleep(0.05)
            continue

        t0 = time.time()
        results = model(frame, imgsz=640, conf=args.conf, verbose=False)
        infer_ms = (time.time() - t0) * 1000

        detections = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_id = int(box.cls[0])
                score = float(box.conf[0])
                name = ANIMAL_NAMES.get(cls_id, f"unknown_{cls_id}")
                detections.append((cls_id, name, score))

        counter = Counter([d[1] for d in detections])

        frame_id += 1
        now = time.time()

        if now - last_print >= 1.0:
            elapsed = now - start
            print({
                "elapsed_s": round(elapsed, 1),
                "frame_id": frame_id,
                "infer_ms": round(infer_ms, 1),
                "detect_count": len(detections),
                "summary": dict(counter),
                "fail_count": fail_count,
            })
            last_print = now

        if now - start >= args.seconds:
            break

    cap.release()
    print("测试结束")

if __name__ == "__main__":
    main()
