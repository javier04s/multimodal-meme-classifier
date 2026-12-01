import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from src.config import INV_LABEL_MAP, FIGURES_DIR

def evaluate_predictions(y_true, y_pred, y_probs, model_name: str):
    """Calcula e imprime métricas robustas para clases desbalanceadas."""
    target_names = [INV_LABEL_MAP[i] for i in range(len(INV_LABEL_MAP))]
    
    f1_macro = f1_score(y_true, y_pred, average="macro")
    f1_weighted = f1_score(y_true, y_pred, average="weighted")
    
    try:
        auc_ovr = roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro")
    except ValueError:
        auc_ovr = float("nan")
        
    print(f"\n==========================================")
    print(f" RESULTADOS: {model_name}")
    print(f"==========================================")
    print(f"F1-Score (Macro):    {f1_macro:.4f}")
    print(f"F1-Score (Weighted): {f1_weighted:.4f}")
    print(f"ROC-AUC (OvR Macro): {auc_ovr:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=target_names, zero_division=0))
    
    return confusion_matrix(y_true, y_pred)

def plot_comparative_confusion_matrices(cm_mlp, cm_vlm):
    """Genera y guarda las matrices de confusión lado a lado en outputs/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    labels = [INV_LABEL_MAP[i] for i in range(len(INV_LABEL_MAP))]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    sns.heatmap(cm_mlp, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=axes[0])
    axes[0].set_title("Arquitectura Modular (CNN + BERT + MLP)")
    axes[0].set_xlabel("Predicción")
    axes[0].set_ylabel("Clase Real")
    
    sns.heatmap(cm_vlm, annot=True, fmt="d", cmap="Purples", xticklabels=labels, yticklabels=labels, ax=axes[1])
    axes[1].set_title("Modelo Fundacional VLM (Zero-Shot)")
    axes[1].set_xlabel("Predicción")
    axes[1].set_ylabel("Clase Real")
    
    plt.tight_layout()
    save_path = FIGURES_DIR / "comparacion_matrices_confusion.png"
    plt.savefig(save_path)
    plt.close()
    print(f"Gráfico guardado en: {save_path}")