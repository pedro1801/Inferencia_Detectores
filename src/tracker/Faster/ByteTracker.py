import cv2
from ultralytics import YOLO
import os
from yolox.tracker.byte_tracker import BYTETracker, STrack
from onemetric.cv.utils.iou import box_iou_batch
from dataclasses import dataclass
from supervision.draw.color import ColorPalette
from supervision.tools.detections import Detections, BoxAnnotator
from supervision.tools.line_counter import LineCounter, LineCounterAnnotator
from supervision.geometry.dataclasses import Point
from ultralytics import YOLO
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader 
import subprocess
import json
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from tracker.Faster.config import CLASSES
DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

def get_model(num_classes):
    # Load pre-trained Faster R-CNN
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
    # Get the number of input features for the classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    # Replace the pre-trained head with a new one
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model

def prepare_image(frame):
    # Load the image using OpenCV (in BGR format)
    # Convert BGR to RGB (since OpenCV loads images in BGR by default)
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Convert to tensor and normalize
    image_tensor = torch.from_numpy(image_rgb).float() / 255.0  # Normalize the image
    image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)  # Change to CxHxW and add batch dimension
    return image_tensor.to(DEVICE)

def xyxy_to_xywh(boxes):
    """
    Converte caixas delimitadoras no formato xyxy para xywh.

    :param boxes: Lista ou array de caixas no formato [x_min, y_min, x_max, y_max, conf, class].
    :return: Lista de caixas no formato [x, y, w, h, conf, class].
    """
    coco_boxes = []

    for box in boxes:
        x_min, y_min, x_max, y_max, conf, cls = box
        w = x_max - x_min
        h = y_max - y_min
        coco_boxes.append([x_min, y_min, w, h, conf, cls])
    return coco_boxes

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
    # Reinicia o contador de IDs do STrack para garantir que cada vídeo comece com IDs novos.
    id_counter = [1] 
    id_map = {}

    model = get_model(2)
    model.load_state_dict(torch.load(model_name))
    model.to(DEVICE)
    model.eval()  # Set the model to evaluation mode

    # Define quais classes rastrear. O modelo Faster R-CNN usa ID 0 para background.
    # Assumindo que queremos rastrear todas as outras classes (a partir do ID 1).
    CLASS_ID = list(range(1, len(CLASSES)))

    # Vídeo
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Não foi possível abrir o vídeo.")


    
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
    box_annotator = BoxAnnotator(color=ColorPalette(), thickness=2, text_thickness=1, text_scale=0.5)
    line_counter = LineCounter(start=line_start, end=line_end)
    line_annotator = LineCounterAnnotator(thickness=2, text_thickness=1, text_scale=1)
    frame_idx = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break


        frame_idx += 1
        image_tensor = prepare_image(frame)

        with torch.no_grad():
            prediction = model(image_tensor)
        # Converte os tensores para arrays numpy para a classe supervision.Detections
        bbox = prediction[0]['boxes'].cpu().numpy()
        labels = prediction[0]['labels'].cpu().numpy()
        confidence = prediction[0]['scores'].cpu().numpy()

        detections = Detections(
            xyxy=bbox,
            confidence=confidence,
            class_id=labels
        )

        mask = np.array([class_id in CLASS_ID for class_id in detections.class_id], dtype=bool)
        detections.filter(mask=mask, inplace=True)
        # Rastreia
        tracks = byte_tracker.update(
            output_results=detections2boxes(detections),
            img_info=frame.shape,
            img_size=frame.shape
        )
        tracker_ids = match_detections_with_tracks(detections, tracks, id_map, id_counter)
        detections.tracker_id = np.array(tracker_ids)

        # Remove detecções sem ID de rastreamento
        mask = np.array([tid is not None for tid in detections.tracker_id], dtype=bool)
        detections.filter(mask=mask, inplace=True)

        # Aciona o contador de linha com as detecções rastreadas
        line_counter.update(detections=detections)

        # Labels
        labels = [
            f"#{tracker_id} {CLASSES[class_id]} {confidence:0.2f}"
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
            cv2.imshow("Rastreamento (Faster R-CNN + BYTETracker)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    return tracker_list, line_counter.out_count
