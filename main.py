import torch
import torch.nn.functional as F
from src.config import DEVICE, DATA_PROCESSED_DIR
from src.dataset_utils import load_and_split_data
from src.feature_extractors import MultimodalFeatureExtractor
from src.mlp_model import train_mlp
from src.vlm_zero_shot import VLMZeroShotClassifier
from src.evaluation import evaluate_predictions, plot_comparative_confusion_matrices

CACHE_PATH = DATA_PROCESSED_DIR / "embeddings_cache.pt"

def main():
    # 1. Cargar y dividir datos
    train_df, val_df, test_df = load_and_split_data()
    
    # 2. Extraer características (con caché en disco para no repetir OCR/CNN/BERT)
    if CACHE_PATH.exists():
        print(f"\nCargando embeddings previamente extraídos desde {CACHE_PATH}...")
        cache = torch.load(CACHE_PATH)
        X_img_train, X_txt_train, y_train = cache["train"]
        X_img_val, X_txt_val, y_val = cache["val"]
        X_img_test, X_txt_test, y_test = cache["test"]
    else:
        extractor = MultimodalFeatureExtractor()
        X_img_train, X_txt_train, y_train = extractor.process_dataframe(train_df, "Train Embeddings")
        X_img_val, X_txt_val, y_val = extractor.process_dataframe(val_df, "Val Embeddings")
        X_img_test, X_txt_test, y_test = extractor.process_dataframe(test_df, "Test Embeddings")
        
        torch.save({
            "train": (X_img_train, X_txt_train, y_train),
            "val": (X_img_val, X_txt_val, y_val),
            "test": (X_img_test, X_txt_test, y_test)
        }, CACHE_PATH)
        print(f"Embeddings guardados en caché: {CACHE_PATH}")
    
    # 3. Entrenar MLP de Fusión Multimodal
    print("\n--- Iniciando entrenamiento del MLP Multimodal ---")
    mlp_model = train_mlp(X_img_train, X_txt_train, y_train, X_img_val, X_txt_val, y_val)
    
    mlp_model.eval()
    with torch.no_grad():
        logits = mlp_model(X_img_test.to(DEVICE), X_txt_test.to(DEVICE))
        probs_mlp = F.softmax(logits, dim=1).cpu().numpy()
        preds_mlp = logits.argmax(dim=1).cpu().numpy()
        
    # 4. El Duelo de Arquitecturas: VLM Zero-Shot en el mismo conjunto de prueba
    print("\n--- Iniciando inferencia Zero-Shot con VLM ---")
    vlm_classifier = VLMZeroShotClassifier()
    preds_vlm, probs_vlm = vlm_classifier.predict_test_set(test_df)
    
    # 5. Evaluación y comparación final
    y_test_np = y_test.numpy()
    cm_mlp = evaluate_predictions(y_test_np, preds_mlp, probs_mlp, "Arquitectura Modular (MLP)")
    cm_vlm = evaluate_predictions(y_test_np, preds_vlm, probs_vlm, "Modelo Fundacional VLM (Zero-Shot)")
    
    plot_comparative_confusion_matrices(cm_mlp, cm_vlm)

if __name__ == "__main__":
    main()