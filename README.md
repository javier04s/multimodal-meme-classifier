| | |
|---|---|
| **Materia** | Inteligencia Artificial: Aprendizaje Automático |
| **Universidad** | Universidad Católica Andrés Bello (UCAB) |
| **Profesor** | Gustavo La Fontaine |
| **Integrantes** | Antonela Lauria C.I: 30.969.781; Fernando Gil C.I: 29.965.270; Melanie Gamboa C.I: 31.082.086; Javier Delmoral C.I:30.823.959|

---
# Clasificador Multimodal de Memes: Arquitectura Modular vs. VLM Zero-Shot

Proyecto de Inteligencia Artificial Multimodal enfocado en la clasificación de memes en tres categorías semánticas (**Ofensivo**, **Sarcástico** y **Positivo**), comparando el rendimiento de una arquitectura de fusión clásica entrenada localmente frente a un Modelo Fundacional Visión-Lenguaje (VLM) en modo *zero-shot*.

---

## 1. Arquitectura del Proyecto

El experimento implementa un duelo controlado bajo las mismas particiones estratificadas (**70% Train / 15% Validation / 15% Test**) sobre una muestra balanceada de 900 memes extraídos de **Memotion Dataset 7k**:

1. **Arquitectura Modular (Fusión Temprana):**
   * **Extracción Visual:** `ResNet50` preentrenada (congelada, sin capa final) $\rightarrow$ embedding de $2048$ dimensiones.
   * **Extracción Textual:** `EasyOCR` para lectura del texto incrustado en la imagen + `DistilBERT` preentrenado (congelado) $\rightarrow$ embedding de $768$ dimensiones.
   * **Clasificador:** Perceptrón Multicapa (`MLP`) sobre el vector concatenado de $2816$ dimensiones, entrenado con *Weighted Cross-Entropy Loss*, *BatchNorm* y *Dropout*.
2. **Modelo Fundacional Multimodal (Zero-Shot):**
   * **Modelo:** `Qwen/Qwen2-VL-2B-Instruct` evaluado directamente sobre las imágenes del conjunto de prueba sin ajuste fino (*fine-tuning*), guiado mediante ingeniería de *prompts* estricta.

---

## 2. Estructura del Repositorio

```text
multimodal-meme-classifier/
├── data/
│   ├── raw/                  # Dataset original descargado (ignorado en Git)
│   └── processed/            # Dataset filtrado y caché de embeddings (ignorado en Git)
├── outputs/
│   ├── figures/              # Gráficas de distribución, pérdida y matrices de confusión
│   └── models/               # Pesos entrenados del mejor modelo MLP (ignorado en Git)
├── src/
│   ├── config.py             # Rutas centralizadas e hiperparámetros
│   ├── dataset_utils.py      # EDA y partición estratificada sin fuga de datos
│   ├── feature_extractors.py # Pipeline EasyOCR + ResNet50 + DistilBERT
│   ├── mlp_model.py          # Definición y entrenamiento del MLP de fusión
│   ├── vlm_zero_shot.py      # Inferencia zero-shot con Qwen2-VL-2B
│   └── evaluation.py         # Cálculo de F1-Score, ROC-AUC y matrices de confusión
├── prepare_data.py           # Limpieza y balanceo del dataset
├── main.py                   # Orquestador principal del experimento
├── requirements.txt          # Dependencias del entorno virtual
└── README.md                 # Documentación del proyecto
```

---

## 3. Resultados Experimentales (Conjunto de Prueba: 135 memes)

| Métrica / Clase | Arquitectura Modular (CNN + BERT + MLP) | Modelo Fundacional VLM (`Qwen2-VL-2B` Zero-Shot) |
| :--- | :---: | :---: |
| **F1-Score (Macro)** | `0.2890` | **`0.3153`** |
| **F1-Score (Weighted)** | `0.2890` | **`0.3153`** |
| **ROC-AUC (OvR Macro)** | `0.4784` | **`0.5000`** |
| **Accuracy Global** | `29%` | **`33%`** |
| **F1 — Ofensivo** | `0.32` | **`0.35`** |
| **F1 — Sarcástico** | **`0.26`** | `0.18` |
| **F1 — Positivo** | `0.29` | **`0.42`** |

### Hallazgos Principales
* **Ventaja Zero-Shot en polaridad directa:** El VLM supera ligeramente a la arquitectura modular en F1 Macro (`0.3153` vs. `0.2890`), destacando especialmente en la detección de memes **Positivos** (`F1 = 0.42`, `Recall = 0.49`) sin requerir entrenamiento previo.
* **Complejidad del Sarcasmo:** El VLM cae drásticamente en la clase **Sarcástico** (`Recall = 0.13`), tendiendo a interpretar el humor irónico como positivo cuando no cuenta con ejemplos de contexto (*few-shot*). La arquitectura modular entrenada mantiene un comportamiento más uniforme entre las tres clases (`Recall` entre `0.24` y `0.33`).
* **Ambigüedad semántica de los memes:** En *Memotion 7k*, las etiquetas originales presentan alto solapamiento entre humor, ironía y ofensa leve, lo que convierte la clasificación estrictamente excluyente en un problema de alta complejidad semántica.

---

## 4. Visualizaciones Generadas

Las figuras generadas automáticamente se encuentran en `outputs/figures/`:

### Figura 1: Distribución de Clases
<img width="640" height="480" alt="distribucion_clases" src="https://github.com/user-attachments/assets/210edc7e-7078-450b-9a77-51dc7212dea1" />

*Balanceo del conjunto de datos procesado (300 memes por clase).*


### Figura 2: Curvas de Aprendizaje (MLP)
<img width="800" height="500" alt="curvas_perdida_mlp" src="https://github.com/user-attachments/assets/77f78d93-bb19-400e-8afb-8a55cbd8ddd9" />

*Evolución de Training Loss vs. Validation Loss durante las 25 épocas.*


### Figura 3: Matrices de Confusión Comparativas
<img width="1400" height="500" alt="comparacion_matrices_confusion" src="https://github.com/user-attachments/assets/a50552be-2e52-4e65-8ccf-1e477dee212c" />

*Comparativa lado a lado de aciertos y errores por clase entre ambos enfoques.*


---

## 5. Análisis Comparativo (Preguntas Clave)

1. **¿Qué modelo tuvo mejor rendimiento en el conjunto de prueba y por qué?**
   El **Modelo Fundacional VLM (`Qwen2-VL-2B-Instruct` en modo *zero-shot*)** obtuvo el mejor rendimiento global con un **F1-Score Macro de `0.3153`** frente al **`0.2890`** de la arquitectura modular (MLP). Esto se debe a que el VLM posee conocimiento semántico previo aprendido a gran escala sobre cultura visual y lenguaje natural, lo que le permite identificar memes **Positivos** (`F1 = 0.42`, `Recall = 0.49`) sin necesidad de ejemplos de entrenamiento. No obstante, al operar sin ajuste fino (*zero-shot*), cae notablemente en la clase **Sarcástico** (`Recall = 0.13`), ya que suele interpretar la ironía visual como humor positivo. Por su parte, el MLP entrenado muestra un comportamiento más equilibrado entre las tres clases (`Recall` entre `0.24` y `0.33`), pero se ve limitado por el tamaño reducido de la muestra de entrenamiento (`630` memes) y el alto solapamiento semántico entre etiquetas de *Memotion 7k*.

2. **¿Cuáles son las ventajas de entrenar un modelo pequeño fusionado versus usar un modelo gigante preentrenado mediante prompts?**
   * **Ventajas del modelo pequeño fusionado (CNN + Transformer + MLP):**
     * **Bajo costo computacional y latencia:** Una vez extraídos los embeddings, entrenar el MLP toma segundos y su inferencia en producción requiere mínima memoria RAM/VRAM, ejecutándose fácilmente en CPU.
     * **Adaptación al dominio específico:** Puede ajustarse directamente a las definiciones y sesgos particulares de las etiquetas del negocio o dataset mediante función de pérdida ponderada (*Weighted Cross-Entropy*).
     * **Salidas probabilísticas calibradas:** Entrega distribuciones de probabilidad continuas por clase (`Softmax`), ideales para ajustar umbrales de decisión y calcular curvas ROC-AUC reales.
   * **Ventajas del modelo gigante preentrenado (VLM Zero-Shot):**
     * **Cero costo de etiquetado y entrenamiento:** Permite desplegar un clasificador funcional de inmediato sin recolectar ni entrenar sobre datos etiquetados.
     * **Razonamiento cruzado nativo (visión + texto):** A diferencia de la fusión tardía/temprana de vectores congelados, el VLM atiende simultáneamente a la relación espacial entre la imagen y el texto incrustado.

---

## 6. Instrucciones de Ejecución

```bash
# 1. Crear y activar entorno virtual
python -m venv venv
source venv/Scripts/activate   # En Windows (Git Bash)

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Preparar dataset (requiere Memotion Dataset 7k en data/raw/)
python prepare_data.py

# 4. Ejecutar extracción, entrenamiento y evaluación comparativa
python main.py
```
