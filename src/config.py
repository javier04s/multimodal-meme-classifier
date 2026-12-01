from pathlib import Path
import torch

# Rutas base del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
MODELS_DIR = BASE_DIR / "outputs" / "models"

# Archivo CSV procesado esperado
DATASET_CSV_PATH = DATA_PROCESSED_DIR / "memes_dataset.csv"
BEST_MLP_PATH = MODELS_DIR / "best_mlp_model.pth"

# Configuración de hardware
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Mapeo de clases (3 clases según el objetivo del proyecto)
LABEL_MAP = {
    "Ofensivo": 0,
    "Sarcastico": 1,
    "Positivo": 2
}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}
NUM_CLASSES = len(LABEL_MAP)

# Dimensiones de embeddings
IMG_EMBED_DIM = 2048   # Salida de ResNet50 sin capa final
TXT_EMBED_DIM = 768    # Salida de DistilBERT
FUSION_DIM = IMG_EMBED_DIM + TXT_EMBED_DIM  # 2816

# Hiperparámetros de entrenamiento MLP
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
EPOCHS = 25
DROPOUT_RATE = 0.4
RANDOM_SEED = 42

# Modelo VLM para el Duelo de Arquitecturas
VLM_MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"