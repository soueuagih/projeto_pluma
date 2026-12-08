# Projeto pluma: como usar

1. Crie `MyDrive/projeto_pluma/` e coloque nela `pluma_utils.py` e o vídeo em `dados/originais/`.
2. Rode os notebooks na ordem (01 → 05). Use GPU (T4) em 02, 03 e 05.
3. Entre o 01 e o 02: anote as imagens de `yolo_dataset/images/` (Roboflow/CVAT, exportar em formato YOLO) e salve os .txt em `yolo_dataset/labels/<train|val|test>/`.
4. Entre o 03 e o 04: revise as máscaras (`revisao_mascaras.csv`).

| Notebook | Seções do enunciado |
|---|---|
| 01 dados, metadados, quadros, divisão | 3, 4, 5 (registro), 10 |
| 02 YOLO | 6 |
| 03 SAM, atributos, Δc | 7, 8 |
| 04 ERA5 e comparação com vento | 9 |
| 05 super-resolução | 5 |

`pluma_utils.py` tem as funções testadas (atributos da máscara, associação entre quadros, convenções de vento, divisão sem vazamento).
Cada etapa grava em `registro/registro.jsonl` (versões, parâmetros, métricas).
