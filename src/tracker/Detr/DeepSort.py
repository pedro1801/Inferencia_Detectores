import sys
from pathlib import Path
RAIZ = Path(__file__).resolve().parents[0]  # ajuste o nível conforme sua estrutura
AIZ = Path(__file__).resolve().parents[1]  # ajuste o nível conforme sua estrutura
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
import cv2
import numpy as np
import torch
import torchvision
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
import torch.nn.functional as F

from deep_sort_realtime.deepsort_tracker import DeepSort
DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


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

def tracker(
    video_path,
    model_name,
    show=True,
    conf_thres=0.85
):
    print('Iniciando rastreamento com DeepSORT e Faster R-CNN...')
    args = parse_opt()
    args.weights = model_name
    args.threshold = 0.6

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Não foi possível abrir o vídeo.")

    # Pega as dimensões do vídeo para a linha de contagem
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Inicializa variáveis para a contagem manual
    line_y = height // 2
    object_history = {}  # Dicionário para armazenar a última posição y de cada objeto {track_id: y}
    counted_ids = set()  # Conjunto para armazenar os IDs dos objetos já contados
    in_count = 0

    # Inicializa DeepSORT (deep-sort-realtime)
    ds_tracker = DeepSort(
        max_age=20,
        n_init=5,
        max_iou_distance=0.95,
        nn_budget=100,
        embedder="mobilenet",
        half=False
    )
    
    model,CLASSES = model_load(args,conf_thres)
    CLASS_ID_TO_TRACK = list(range(1, len(CLASSES))) 
    tracker_list = [] 
    frame_idx = -1
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        frame_idx += 1
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = image / 255.0
        image = infer_transforms(image)
        input_tensor = torch.tensor(image, dtype=torch.float32)
        input_tensor = torch.permute(input_tensor, (2, 0, 1))
        input_tensor = input_tensor.unsqueeze(0)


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

        # Formata as detecções para o deep-sort-realtime: [( [x,y,w,h], conf, class_name ), ...]
        detections = []
        if len(draw_boxes) > 0:
            for (box, score, class_id) in zip(draw_boxes, scores, pred_classes):
                # Filtra por confiança e pela classe desejada
                if score < conf_thres or int(class_id) not in CLASS_ID_TO_TRACK:
                    continue

                x1, y1, x2, y2 = box
                w = int(x2 - x1)
                h = int(y2 - y1)
                
                detection_tuple = (
                    [int(x1), int(y1), int(w), int(h)],
                    float(score),
                    CLASSES[int(class_id)]
                )
                detections.append(detection_tuple)

        # Atualiza o tracker
        tracks = ds_tracker.update_tracks(detections, frame=frame)

        # Lista para manter os IDs ativos neste frame
        active_track_ids = set()

        for t in tracks:
            if not t.is_confirmed():
                continue
            if getattr(t, "time_since_update", 1) != 0:
                # sem detecção associada neste frame; pular se precisar de score/caixa observada
                continue

            tid = t.track_id
            active_track_ids.add(tid)

            ltrb = t.to_ltrb(orig=True)
            if ltrb is None:
                ltrb = t.to_ltrb()

            x1, y1, x2, y2 = map(int, ltrb)
            w = x2 - x1
            h = y2 - y1

            score = getattr(t, "det_conf", -1.0)

            # Lógica de cruzamento de linha
            current_center_y = y1 + h // 2

            # Verifica se o objeto já foi rastreado antes
            if tid in object_history:
                prev_center_y = object_history[tid]
                # Se a posição anterior estava acima da linha e a atual está abaixo
                if prev_center_y < line_y and current_center_y >= line_y:
                    if tid not in counted_ids:
                        in_count += 1
                        counted_ids.add(tid) # Adiciona à lista de contados para não contar de novo
            
            # Atualiza o histórico com a posição atual
            object_history[tid] = current_center_y

            if score is not None:
                tracker_list.append([frame_idx, tid, x1, y1, w, h, round(score, 4), -1, -1, -1])

            if show:
                # Desenha a caixa e o rótulo no frame para visualização
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"ID:{tid} C:{score:.2f}"
                text_org = (x1, max(0, y1 - 10))
                cv2.putText(frame, label, text_org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(frame, label, text_org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)

        # Limpa o histórico de objetos que não estão mais sendo rastreados
        object_history = {tid: pos for tid, pos in object_history.items() if tid in active_track_ids}

        if show:
            # Desenha a linha de contagem e o total no frame
            cv2.line(frame, (0, line_y), (width, line_y), (255, 0, 0), 2)
            cv2.putText(frame, f"Contagem: {in_count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 4, cv2.LINE_AA)
            cv2.putText(frame, f"Contagem: {in_count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2, cv2.LINE_AA)

            cv2.imshow("Tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    return tracker_list, in_count  # Retorna a lista de rastreamento