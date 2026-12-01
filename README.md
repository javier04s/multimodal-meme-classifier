# Multimodal Meme Classifier: Feature Fusion vs. Zero-Shot VLM

Sistema de inteligencia artificial multimodal para clasificar memes en tres categorías (**Ofensivo**, **Sarcástico**, **Positivo**), comparando dos paradigmas:
1. **Arquitectura Modular Clásica:** Extracción de texto mediante OCR (`EasyOCR`), embeddings visuales (`ResNet50` congelada), embeddings textuales (`DistilBERT` congelado) y fusión temprana mediante un Perceptrón Multicapa (`MLP`).
2. **Modelo Fundacional Multimodal (Zero-Shot):** Inferencia directa mediante ingeniería de prompts utilizando un Vision-Language Model (`Qwen2-VL` / `PaliGemma`).

## Estructura del Proyecto
- `data/`: Datasets crudos (`raw/`) y procesados (`processed/`).
- `src/`: Módulos de extracción de características, entrenamiento MLP, inferencia VLM y evaluación.
- `outputs/`: Gráficas de exploración, curvas de entrenamiento, matrices de confusión (`figures/`) y pesos entrenados (`models/`).
- `main.py`: Script principal de ejecución del pipeline completo.

## Instalación
```bash
python -m venv venv
# Windows: venv\Scripts\activate | Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```