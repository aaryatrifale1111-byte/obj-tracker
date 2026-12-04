"""
YOLO-only scan of a video (no SAM2, no tracking, no GUI).

Shows exactly where and when the trained detector fires, so you can tell
"the detector does not see the object" apart from "the tracking logic dropped it".

    .venv-build-cpu\\Scripts\\python.exe yolo_scan.py --step 20
    .venv-build-cpu\\Scripts\\python.exe yolo_scan.py --step 5 --conf 0.25

Prints one line per sampled frame, a 3x3 map of where detections cluster
(top-left cell = a corner logo/watermark is firing), and saves an annotated
video with every box and its confidence.
"""

import argparse
import os

import cv2
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="video1.mp4")
    p.add_argument("--weights", default="models/spark_yolov8n_best.pt")
    p.add_argument("--step", type=int, default=20, help="run YOLO on every Nth video frame")
    p.add_argument("--conf", type=float, default=0.10)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-frames", type=int, default=0, help="0 = whole video")
    p.add_argument("--save", default="output/yolo_scan.mp4")
    args = p.parse_args()

    model = YOLO(args.weights)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer = None
    grid = [[0] * 3 for _ in range(3)]
    sampled = with_dets = total_dets = 0
    index = 0

    while True:
        ok, frame = cap.read()
        if not ok or (args.max_frames and index >= args.max_frames):
            break

        if index % args.step == 0:
            h, w = frame.shape[:2]
            result = model.predict(
                frame, conf=args.conf, imgsz=args.imgsz,
                device=args.device, verbose=False,
            )[0]

            dets = []
            if result.boxes is not None and len(result.boxes):
                for box, conf in zip(
                    result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()
                ):
                    x1, y1, x2, y2 = (int(v) for v in box)
                    dets.append((x1, y1, x2, y2, float(conf)))
                    cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
                    grid[min(2, int(cy * 3))][min(2, int(cx * 3))] += 1

            sampled += 1
            total_dets += len(dets)
            with_dets += 1 if dets else 0

            text = " ".join(f"[{x1},{y1},{x2},{y2} c={c:.2f}]" for x1, y1, x2, y2, c in dets)
            print(f"frame {index:5d}  t={index / fps:6.2f}s  dets={len(dets)}  {text}")

            vis = frame.copy()
            for x1, y1, x2, y2, c in dets:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 165, 255), 2)
                cv2.putText(vis, f"{c:.2f}", (x1, max(15, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            cv2.putText(vis, f"frame {index}  dets {len(dets)}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            if args.save:
                if writer is None:
                    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
                    writer = cv2.VideoWriter(
                        args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                        max(1.0, fps / args.step), (w, h),
                    )
                writer.write(vis)

        index += 1

    if writer is not None:
        writer.release()
    cap.release()

    print("\n=== SUMMARY ===")
    print(f"sampled frames: {sampled}   with detections: {with_dets}   total detections: {total_dets}")
    print(f"confidence threshold: {args.conf}   every {args.step}th frame")
    print("where detections are (rows top->bottom, columns left->right):")
    for row in grid:
        print("   " + "  ".join(f"{n:4d}" for n in row))
    if args.save and sampled:
        print("annotated video:", args.save)


if __name__ == "__main__":
    main()
