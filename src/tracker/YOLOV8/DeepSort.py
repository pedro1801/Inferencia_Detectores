import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import time  # <-- adicionado para medir o tempo

def tracker(
    video_path,
    model_name,
    show=True,
    conf_thres=0.25,
):
    """
    Rastreia objetos em um vídeo usando YOLOv8 para detecção e DeepSORT para rastreamento.
    Também calcula a média de FPS e o tempo médio de inferência do modelo.

    Args:
        video_path (str): Caminho para o arquivo de vídeo.
        model_name (str): Caminho para o modelo YOLOv8 treinado (.pt).
        show (bool, optional): Se True, exibe o vídeo com as caixas de rastreamento. Default é False.
        conf_thres (float, optional): Limiar de confiança para as detecções do YOLO. Default é 0.25.

    Returns:
        list: Lista de rastreamentos no formato [frame_idx, track_id, x, y, w, h, score, -1, -1, -1].
        int: Contagem de cruzamentos de linha.
    """
    print('Iniciando rastreamento com DeepSORT e YOLOv8...')

    model = YOLO(model_name)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Não foi possível abrir o vídeo.")

    # Dimensões do vídeo
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Contagem
    line_y = height // 2
    object_history = {}
    counted_ids = set()
    in_count = 0

    # Inicializa DeepSORT
    ds_tracker = DeepSort(
        max_age=20,
        n_init=5,
        max_iou_distance=0.95,
        nn_budget=100,
        embedder="mobilenet",
        half=False,
    )

    tracker_list = []
    frame_idx = 0

    # Variáveis para FPS e inferência
    fps_list = []
    infer_times = []
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        # --- Tempo de inferência ---
        infer_start = time.time()
        results = model(frame, verbose=False, conf=conf_thres)
        infer_end = time.time()
        infer_times.append((infer_end - infer_start) * 1000)  # em milissegundos

        # --- Cálculo de FPS ---
        current_time = time.time()
        fps = 1 / (current_time - prev_time)
        fps_list.append(fps)
        prev_time = current_time

        # --- Processamento das detecções YOLO ---
        detections = []
        if results and results[0].boxes.shape[0] > 0:
            for box_data in results[0].boxes.data:
                x1, y1, x2, y2, conf, cls_id = box_data.cpu().numpy()
                w = x2 - x1
                h = y2 - y1
                detections.append(([int(x1), int(y1), int(w), int(h)], float(conf), int(cls_id)))

        # --- Atualização do DeepSORT ---
        tracks = ds_tracker.update_tracks(detections, frame=frame)
        active_track_ids = set()

        # --- Processa rastreamento ---
        for t in tracks:
            if not t.is_confirmed() or t.time_since_update > 0:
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

            current_center_y = y1 + h // 2
            if tid in object_history:
                prev_center_y = object_history[tid]
                if prev_center_y < line_y and current_center_y >= line_y:
                    if tid not in counted_ids:
                        in_count += 1
                        counted_ids.add(tid)
            object_history[tid] = current_center_y

            if score != -1.0:
                tracker_list.append([frame_idx, tid, x1, y1, w, h, round(score, 4), -1, -1, -1])

            if show:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"ID:{tid} C:{score:.2f}"
                text_org = (x1, max(0, y1 - 10))
                cv2.putText(frame, label, text_org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(frame, label, text_org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)

        object_history = {tid: pos for tid, pos in object_history.items() if tid in active_track_ids}

        if show:
            cv2.line(frame, (0, line_y), (width, line_y), (255, 0, 0), 2)
            cv2.putText(frame, f"Contagem: {in_count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 4, cv2.LINE_AA)
            cv2.putText(frame, f"Contagem: {in_count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2, cv2.LINE_AA)

            cv2.imshow("Tracking (YOLOv8 + DeepSORT)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_idx += 1

    cap.release()
    if show:
        cv2.destroyAllWindows()

    # --- Cálculo das médias ---
    avg_fps = np.mean(fps_list) if fps_list else 0
    avg_infer = np.mean(infer_times) if infer_times else 0

    print(f"\n📊 Média de FPS: {avg_fps:.2f}")
    print(f"🧠 Média de tempo de inferência: {avg_infer:.2f} ms")
    print(f"Rastreamento concluído. Total de frames processados: {frame_idx}")
    input()
    return avg_fps, avg_infer
