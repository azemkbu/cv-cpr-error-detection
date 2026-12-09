"""Follow the rescuer's ByteTrack ID through the inspected ch2 recording."""

from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


FRAMES = Path("/projectnb/cs541/materials/cpr_challenge/flow_pose_subset/CPR_Dataset_S0/C13_S0/r03/ch2")
ANCHOR = "00000021.jpg"
SHIRT = (315, 220)  # Inside the blue shirt on the original 960 x 540 anchor frame.


def pick_id(detections):
    x, y = SHIRT
    ids = [track for track, (x1, y1, x2, y2), _ in detections
           if x1 <= x <= x2 and y1 <= y <= y2]
    if len(ids) != 1:
        raise ValueError(f"Expected one tracked box at {SHIRT} in {ANCHOR}, found {ids}")
    return ids[0]


def read_frame(path):
    frame = cv2.imread(str(path))
    if frame is None or frame.shape[:2] != (540, 960):
        raise ValueError(f"Expected a readable 960 x 540 image: {path}")
    return frame


def main():
    torch.set_num_threads(2)
    frames = sorted(FRAMES.glob("*.jpg"), key=lambda p: int(p.stem))
    anchor = frames.index(FRAMES / ANCHOR)
    model = YOLO("yolo11s-pose.pt")
    history = []
    for i, path in enumerate(frames):
        result = model.track(read_frame(path), persist=True, tracker="bytetrack.yaml",
                             conf=0.1, device="cpu", verbose=False)[0]
        detections = []
        if result.boxes.id is not None:
            detections = list(zip(result.boxes.id.int().tolist(), result.boxes.xyxy.int().tolist(),
                                  result.keypoints.data.cpu().tolist(), strict=True))
        history.append(detections)
        if i == anchor:
            rescuer = pick_id(detections)
            print(f"Selected track {rescuer} on {ANCHOR}", flush=True)
        if (i + 1) % 50 == 0:
            print(f"Tracked {i + 1}/{len(frames)} frames", flush=True)

    output = Path("rescuer_track_ch2.mp4")
    temp = output.with_suffix(".partial.mp4")
    writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), 25, (960, 540))
    if not writer.isOpened():
        raise OSError(f"Cannot write {temp}")
    missing = 0
    try:
        for i, (path, detections) in enumerate(zip(frames, history, strict=True)):
            frame = read_frame(path)
            present = False
            for track, (x1, y1, x2, y2), joints in detections:
                selected = track == rescuer
                present |= selected
                color = (40, 240, 40) if selected else (0, 160, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if selected else 1)
                cv2.putText(frame, f"ID {track}", (x1, max(20, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                if selected:
                    for x, y, conf in joints:
                        if conf >= 0.5:
                            cv2.circle(frame, (round(x), round(y)), 4, color, -1)
            if i == anchor:
                cv2.drawMarker(frame, SHIRT, (255, 255, 255), cv2.MARKER_CROSS, 20, 2)
            missing += int(not present)
            status = f"Watching ID {rescuer}" if present else f"ID {rescuer} MISSING"
            cv2.rectangle(frame, (0, 0), (490, 35), (0, 0, 0), -1)
            cv2.putText(frame, f"Frame {i} | {status}", (8, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            writer.write(frame)
    finally:
        writer.release()
    temp.replace(output)
    print(f"Selected ID present: {len(frames)-missing}/{len(frames)}; missing: {missing}")
    print(f"Review green box for identity switches: {output.resolve()}")


if __name__ == "__main__":
    main()
