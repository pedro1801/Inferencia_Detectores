import cv2
from ultralytics import YOLO
import os
from yolox.tracker.byte_tracker import BYTETracker, STrack
from onemetric.cv.utils.iou import box_iou_batch
from dataclasses import dataclass
from supervision.draw.color import ColorPalette
from supervision.geometry.dataclasses import Point
from supervision.tools.detections import Detections, BoxAnnotator
from supervision.tools.line_counter import LineCounter, LineCounterAnnotator
from ultralytics import YOLO 
import subprocess
import json
import numpy as np
import time  # <-- adicionado para medir tempo

@dataclass(frozen=True)
class BYTETrackerArgs:
    track_thresh: float = 0.6
    track_buffer: int = 30
    match_thresh: float = 0.80
    aspect_ratio_thresh: float = 0.2
    min_box_area: float = 0.1
    mot20: bool = True

def detections2boxes(detections: Detections) -> np.ndarray:
    return np.hstack((detections.xyxy, detections.confidence[:, np.newaxis]))

def tracks2boxes(tracks: list[STrack]) -> np.ndarray:
    return np.array([track.tlbr for track in tracks], dtype=float)

def match_detections_with_tracks(detections: Detections, tracks: list[STrack], id_map: dict, id_counter: list) -> list:
    if not np.any(detections.xyxy) or len(tracks) == 0:
        return np.empty((0,))
    tracks_boxes = tracks2boxes(tracks)
    iou = box_iou_batch(tracks_boxes, detections.xyxy)
    track2detection = np.argmax(iou, axis=1)
    tracker_ids = [None] * len(detections)

    for tracker_index, detection_index in enumerate(track2detection):
        if iou[tracker_index, detection_index] != 0:
            tid = tracks[tracker_index].track_id
            if tid not in id_map:
                id_map[tid] = id_counter[0]
                id_counter[0] += 1
            tracker_ids[detection_index] = id_map[tid]

    return tracker_ids


def tracker(video_path, model_name, save_output=False, output_path=None, show=True):
    id_map = {}
    id_counter = [1]

    conf_thres = 0.25
    CLASS_ID = [0]
    model = YOLO(model_name)
    CLASS_NAMES_DICT = model.model.names

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Não foi possível abrir o vídeo.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    line_start = Point(x=0, y=height // 2)
    line_end = Point(x=width, y=height // 2)

    print("frame,id_rastreamento,x,y,w,h,score,x3d,y3d,z3d")
    tracker_list = []
    byte_tracker = BYTETracker(BYTETrackerArgs())
    box_annotator = BoxAnnotator(color=ColorPalette(), thickness=4, text_thickness=1, text_scale=1)
    line_counter = LineCounter(start=line_start, end=line_end)
    line_annotator = LineCounterAnnotator(thickness=4, text_thickness=2, text_scale=2)
    frame_idx = -1

    # Variáveis para cálculo de FPS e tempo de inferência
    frame_count = 0
    fps_list = []
    infer_times = []
    prev_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_idx += 1
        frame_count += 1

        # --- Tempo de inferência ---
        infer_start = time.time()
        results = model(frame)
        infer_end = time.time()
        infer_times.append((infer_end - infer_start) * 1000)  # ms

        detections = Detections(
            xyxy=results[0].boxes.xyxy.cpu().numpy(),
            confidence=results[0].boxes.conf.cpu().numpy(),
            class_id=results[0].boxes.cls.cpu().numpy().astype(int)
        )

        mask = np.array([cid in CLASS_ID for cid in detections.class_id], dtype=bool)
        detections.filter(mask=mask, inplace=True)

        tracks = byte_tracker.update(
            output_results=detections2boxes(detections),
            img_info=frame.shape,
            img_size=frame.shape
        )

        tracker_ids = match_detections_with_tracks(detections, tracks, id_map, id_counter)
        detections.tracker_id = np.array(tracker_ids)
        mask = np.array([tid is not None for tid in detections.tracker_id], dtype=bool)
        detections.filter(mask=mask, inplace=True)
        line_counter.update(detections=detections)

        labels = [
            f"#{tracker_id} {CLASS_NAMES_DICT[class_id]} {confidence:0.2f}"
            for _, confidence, class_id, tracker_id in detections
        ]

        frame = box_annotator.annotate(frame=frame, detections=detections, labels=labels)
        line_annotator.annotate(frame=frame, line_counter=line_counter)
        
        for det_i in range(len(detections.xyxy)):
            x1, y1, x2, y2 = detections.xyxy[det_i].astype(int)
            s = float(detections.confidence[det_i])
            tid = detections.tracker_id[det_i]
            color = (0, 255, 0) if tid is not None else (0, 165, 255)
            w = x2 - x1
            h = y2 - y1
            tid_out = int(tid) if tid is not None else -1
            tracker_list.append([frame_idx, tid_out, x1, y1, w, h, s, -1, -1, -1])

        # --- FPS ---
        current_time = time.time()
        fps = 1 / (current_time - prev_time)
        fps_list.append(fps)
        prev_time = current_time

        if show:
            cv2.imshow("Rastreamento (YOLOv8 + BYTETracker)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

    # --- Cálculo das médias ---
    avg_fps = np.mean(fps_list) if fps_list else 0
    avg_infer = np.mean(infer_times) if infer_times else 0

    print(f"\n📊 Média de FPS: {avg_fps:.2f}")
    print(f"🧠 Média de tempo de inferência: {avg_infer:.2f} ms")
    input()
    return avg_fps, avg_infer
