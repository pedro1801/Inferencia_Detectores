import cv2
import numpy as np
import torch
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from tracker.Faster.config import CLASSES
from deep_sort_realtime.deepsort_tracker import DeepSort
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

def tracker(
    video_path,
    model_name,
    show=True,
    conf_thres=0.85
):
    print('Iniciando rastreamento com DeepSORT e Faster R-CNN...')

    model = get_model(2)
    model.load_state_dict(torch.load(model_name))
    model.to(DEVICE)
    model.eval()  # Set the model to evaluation mode

    CLASS_ID_TO_TRACK = list(range(1, len(CLASSES)))  # Rastrear todas as classes exceto background (ID 0)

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

    tracker_list = [] 
    frame_idx = -1
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        frame_idx += 1
        image_tensor = prepare_image(frame)

        with torch.no_grad():
            prediction = model(image_tensor)

        bbox = prediction[0]['boxes'].cpu().numpy()
        labels = prediction[0]['labels'].cpu().numpy()
        confidence = prediction[0]['scores'].cpu().numpy()

        # Formata as detecções para o deep-sort-realtime: [( [x,y,w,h], conf, class_name ), ...]
        detections = []
        if len(bbox) > 0:
            for (box, score, class_id) in zip(bbox, confidence, labels):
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