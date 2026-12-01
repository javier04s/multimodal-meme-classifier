import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from src.config import LABEL_MAP, RANDOM_SEED, FIGURES_DIR, DATASET_CSV_PATH

def load_and_split_data(csv_path=DATASET_CSV_PATH):
    """
    Carga el dataset, guarda la gráfica de distribución de clases en outputs/figures/
    y divide en Train (70%), Val (15%) y Test (15%) de forma estratificada.
    """
    df = pd.read_csv(csv_path)
    
    # Filtrar solo las clases válidas
    df = df[df["label"].isin(LABEL_MAP.keys())].copy()
    df["label_id"] = df["label"].map(LABEL_MAP)
    
    # 1. Análisis Exploratorio (Distribución de clases)
    print("=== Distribución de Clases en el Dataset ===")
    counts = df["label"].value_counts()
    print(counts)
    
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    counts.plot(kind="bar", color=["#e74c3c", "#f39c12", "#2ecc71"], title="Distribución de Clases")
    plt.ylabel("Cantidad de Memes")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "distribucion_clases.png")
    plt.close()
    
    # 2. División estratificada sin fuga de datos (70% Train, 15% Val, 15% Test)
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label_id"], random_state=RANDOM_SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label_id"], random_state=RANDOM_SEED
    )
    
    print(f"\nTamaños -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)