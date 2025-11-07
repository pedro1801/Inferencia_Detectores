import sys
from pathlib import Path
RAIZ = Path(__file__).resolve().parents[0]  # ajuste o nível conforme sua estrutura
AIZ = Path(__file__).resolve().parents[1]  # ajuste o nível conforme sua estrutura
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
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
import numpy as np
from vision_transformers.detection.detr.model import DETRModel
from utils.detection.detr.general import (
    set_infer_dir,
    load_weights
)
from utils.detection.detr.transforms import infer_transforms, resize
from utils.detection.detr.annotations import (
    convert_detections,
    inference_annotations, 
)
from utils.detection.detr.viz_attention import visualize_attention
import torch
import time
import argparse
import ffmpeg
import torch.nn.functional as F

def model_load(args,LIMIAR_THRESHOLD):
    NUM_CLASSES = None
    CLASSES = None
    data_configs = None

    DEVICE = args.device
    model, CLASSES, data_path = load_weights(
        args, DEVICE, DETRModel, data_configs, NUM_CLASSES, CLASSES
    )
    _ = model.to(DEVICE).eval()
    NUM_CLASSES = len(CLASSES)
    return model,CLASSES

def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '-w', 
        '--weights',
    )
    parser.add_argument(
        '--data', 
        default=None,
        help='(optional) path to the data config file'
    )
    parser.add_argument(
        '--model', 
        default='detr_resnet50',
        help='name of the model'
    )
    parser.add_argument(
        '--device', 
        default=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'),
        help='computation/training device, default is GPU if GPU present'
    )
    parser.add_argument(
        '--track',
        action='store_true'
    )

    parser.add_argument(
        '-t', 
        '--threshold',
        type=float,
        default=0.5,
        help='confidence threshold for visualization'
    )
    parser.add_argument(
        '--classes',
        nargs='+',
        type=int,
        default=None,
        help='filter classes by visualization, --classes 1 2 3'
    )
    parser.add_argument(
        '--hide-labels',
        dest='hide_labels',
        action='store_true',
        help='do not show labels during on top of bounding boxes'
    )
    
    args = parser.parse_args()
    return args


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
            # Se esse ID do BYTETracker ainda não foi visto, mapeia para um ID novo
            if tid not in id_map:
                id_map[tid] = id_counter[0]
                id_counter[0] += 1
            tracker_ids[detection_index] = id_map[tid]

    return tracker_ids


def tracker(video_path, model_name, save_output=False, output_path=None, show=True):
    
    id_counter = [1] 
    id_map = {}
      
    args = parse_opt()
    args.weights = model_name
    args.threshold = 0.6
    conf_thres = 0.25  # confiança do detector Ultralytics
    CLASS_ID = [1]
    DEVICE = args.device
    NUM_CLASSES = None
    CLASSES = None
    CLASS_NAMES_DICT = {}

    # Vídeo
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Não foi possível abrir o vídeo.")

    # Verifica a rotação do vídeo
    
    # Pega as dimensões do vídeo para posicionar a linha
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Define os pontos de início e fim da linha de contagem
    line_start = Point(x=0, y=height // 2)
    line_end = Point(x=width, y=height // 2)

    print("frame,id_rastreamento,x,y,w,h,score,x3d,y3d,z3d")
    tracker_list = []

    # Seu BYTETracker exatamente como você pediu
    byte_tracker = BYTETracker(BYTETrackerArgs())
    box_annotator = BoxAnnotator(color=ColorPalette(), thickness=4, text_thickness=1, text_scale=1)
    line_counter = LineCounter(start=line_start, end=line_end)
    line_annotator = LineCounterAnnotator(thickness=4, text_thickness=2, text_scale=2)
    frame_idx = -1
    model,CLASSES = model_load(args,conf_thres)
    CLASS_NAMES_DICT = {i: name for i, name in enumerate(CLASSES)}

    while True:
        ok, frame = cap.read()
        if not ok:
            break
 

        frame_idx += 1

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = image / 255.0
        image = infer_transforms(image)
        input_tensor = torch.tensor(image, dtype=torch.float32)
        input_tensor = torch.permute(input_tensor, (2, 0, 1))
        input_tensor = input_tensor.unsqueeze(0)

        with torch.no_grad():
            outputs = model(input_tensor.to(DEVICE))
        if len(outputs['pred_boxes'][0]) != 0:
            draw_boxes, pred_classes, scores = convert_detections(
                outputs, 
                args.threshold,
                CLASSES,
                frame,
                args 
            )

        scores = torch.tensor(scores, dtype=torch.float32)
        pred_classes = torch.tensor(pred_classes, dtype=torch.float32)

        detections = Detections(
            xyxy=draw_boxes.cpu().numpy(),
            confidence=scores.cpu().numpy(),
            class_id=pred_classes.cpu().numpy().astype(int)
        )

        mask = np.array([cid in CLASS_ID for cid in detections.class_id], dtype=bool)

        detections.filter(mask=mask, inplace=True)
        # Rastreia
        tracks = byte_tracker.update(
            output_results=detections2boxes(detections),
            img_info=frame.shape,
            img_size=frame.shape
        )
        tracker_ids = match_detections_with_tracks(detections, tracks,id_map,id_counter)
        detections.tracker_id = np.array(tracker_ids)

        # Remove detecções sem ID de rastreamento
        mask = np.array([tid is not None for tid in detections.tracker_id], dtype=bool)
        detections.filter(mask=mask, inplace=True)

        # Aciona o contador de linha com as detecções rastreadas
        line_counter.update(detections=detections)

        # Labels
        labels = [
            f"#{tracker_id} {CLASS_NAMES_DICT[class_id]} {confidence:0.2f}"
            for _, confidence, class_id, tracker_id in detections
        ]


        # Anota o frame com as caixas delimitadoras e a linha de contagem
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

        if show:
            cv2.imshow("Rastreamento (Detr + BYTETracker)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    return tracker_list, line_counter.out_count