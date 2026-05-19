import cv2
import time
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="no_object/elephant/tiger/wolf/monkey/peacock")
    parser.add_argument("--count", type=int, default=50, help="保存图片数量")
    parser.add_argument("--interval", type=float, default=0.5, help="保存间隔，单位秒")
    parser.add_argument("--device", default="/dev/video12")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    save_dir = Path("../data/dataset_raw") / args.label
    save_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头: {args.device}")

    print("开始采集")
    print("类别:", args.label)
    print("保存目录:", save_dir)
    print("目标数量:", args.count)
    print("保存间隔:", args.interval, "秒")

    saved = 0
    frame_id = 0
    last_save_time = 0

    while saved < args.count:
        ok, frame = cap.read()
        frame_id += 1

        if not ok:
            print("读帧失败")
            time.sleep(0.1)
            continue

        now = time.time()
        if now - last_save_time >= args.interval:
            ts = int(now * 1000)
            filename = f"{args.label}_{ts}_{saved:04d}.jpg"
            path = save_dir / filename
            cv2.imwrite(str(path), frame)
            saved += 1
            last_save_time = now
            print(f"[{saved}/{args.count}] 保存: {path} shape={frame.shape}")

    cap.release()
    print("采集完成")

if __name__ == "__main__":
    main()
