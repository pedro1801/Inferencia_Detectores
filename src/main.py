import os
import importlib
import csv

def salvar_dados_csv(caminho_csv, dados, cabecalho=None): 
    """
    Escreve uma lista de listas (dados) em um arquivo CSV.
    Se um cabeçalho for fornecido, ele é escrito como a primeira linha.
    """
    # Abre o arquivo no modo 'w' (write), o que cria/sobrescreve o arquivo.
    with open(caminho_csv, "w", encoding="utf-8", newline='') as f:
        writer = csv.writer(f)
        if cabecalho:
            writer.writerow(cabecalho)
        # writerows espera uma lista de listas, onde cada lista interna é uma linha
        writer.writerows(dados)

def main():
    # Define the path to the directory containing the files
    checkpoint_dir = '../model_checkpoints'
    folds = os.listdir(checkpoint_dir)
    folds.sort()  # Ordena os folds para processamento sequencial

    result_dir = '../results'
    # Garante que o diretório base de resultados exista
    os.makedirs(result_dir, exist_ok=True)

    videos_dir = '../videos'

    # List all files in the directory
    videos = os.listdir(videos_dir)
    videos.sort()

    models_dict = { #"YOLOV8": '../model_checkpoints/fold_1/YOLOV8/train/weights/best.pt',
                    "Faster": '../model_checkpoints/fold_1/Faster/best.pth',
                    #"Detr": '../model_checkpoints/fold_1/Detr/training/best_model.pth',
                   }

    tracker_list = ["BY"]
    
    for fold in folds:
        for model in models_dict.keys():
            # Atualiza o caminho do modelo para o fold atual
            model_name_list = models_dict[model].split('/')    
            model_name_list[2] = fold
            model_name = '/'.join(model_name_list)
            
            for tracker in tracker_list:
                # Esta lista irá acumular os resultados de TODOS os vídeos para este tracker
                list_vid_count = []
                
                module_path = f"tracker.{model}.{tracker}"
                print(f"\n==> Importando módulo: {module_path}")
                try:
                    module = importlib.import_module(module_path)
                except ModuleNotFoundError as e:
                    print(f"Falha ao importar {module_path}: {e}")
                    continue

                tracker_func = getattr(module, "tracker", None)
                if not tracker_func:
                    print(f"Função 'tracker' não encontrada em {module_path}")
                    continue

                # Define o diretório de salvamento para esta combinação
                save_path_dir = os.path.join(result_dir, fold, model, tracker)
                os.makedirs(save_path_dir, exist_ok=True)

                for vid in videos:
                    video_path = os.path.join(videos_dir, vid)
                    print(f"\n[Fold: {fold}] [Modelo: {model}] [Tracker: {tracker}] Vídeo: {video_path}")
                    
                    try:
                        # Chamada ao tracker
                        fps, inference = tracker_func(video_path=video_path, model_name=model_name)
                        
                        # Adiciona os resultados à lista
                        # Adicionei 'fold' e 'model' para ter o contexto completo no CSV
                        list_vid_count.append([fps, inference, vid, tracker, model, fold])
                        
                    except Exception as e:
                        print(f"Erro ao processar o vídeo {vid} com {tracker}: {e}")
                        list_vid_count.append(["ERROR", "ERROR", vid, tracker, model, fold])

                # --- LÓGICA DE SALVAR (MOV DIDA PARA FORA DO LOOP DE VÍDEOS) ---
                if list_vid_count:
                    # Define o nome do arquivo CSV final
                    save_path_csv = os.path.join(save_path_dir, f"resultados_{tracker}.csv")
                    
                    # Define o cabeçalho para o CSV
                    cabecalho = ["FPS", "Inference_Time", "Video", "Tracker", "Model", "Fold"]
                    
                    print(f"\nSalvando resultados consolidados em: {save_path_csv}")
                    salvar_dados_csv(save_path_csv, list_vid_count, cabecalho)
                else:
                    print(f"Nenhum resultado para salvar para {tracker} / {model} / {fold}")

if __name__ == "__main__":
    main()