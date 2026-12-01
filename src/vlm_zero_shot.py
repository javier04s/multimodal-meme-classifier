import re
import torch
import numpy as np
from PIL import Image, ImageFile
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from src.config import VLM_MODEL_ID, LABEL_MAP, DEVICE

ImageFile.LOAD_TRUNCATED_IMAGES = True

class VLMZeroShotClassifier:
    def __init__(self, model_id=VLM_MODEL_ID):
        print(f"Cargando VLM fundacional ({model_id}) en modo Zero-Shot...")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None
        )
        if not torch.cuda.is_available():
            self.model = self.model.to(DEVICE)
        self.model.eval()
        
        self.system_prompt = (
            "Eres un clasificador estricto de memes. Analiza tanto la imagen como el texto "
            "incrustado en ella. Clasifica el meme en exactamente una de estas tres categorías: "
            "Ofensivo, Sarcastico, Positivo.\n"
            "REGLA: Responde ÚNICAMENTE con una sola palabra (Ofensivo, Sarcastico o Positivo). "
            "No agregues puntos, explicaciones ni texto adicional."
        )

    def _parse_response(self, raw_text: str) -> int:
        clean = raw_text.strip().lower()
        clean = re.sub(r"[^\w\s]", "", clean)
        
        if "ofensivo" in clean:
            return LABEL_MAP["Ofensivo"]
        elif "sarcastico" in clean or "sarcástico" in clean:
            return LABEL_MAP["Sarcastico"]
        elif "positivo" in clean:
            return LABEL_MAP["Positivo"]
        else:
            return LABEL_MAP["Positivo"]

    @torch.no_grad()
    def predict_test_set(self, test_df):
        """Evalúa el conjunto de prueba sin entrenamiento previo."""
        y_pred = []
        y_probs = []
        
        for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Inferencia VLM Zero-Shot"):
            image = Image.open(row["image_path"]).convert("RGB")
            image.thumbnail((384, 384))
            
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": self.system_prompt},
                    ],
                }
            ]
            
            text_input = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(
                text=[text_input], images=[image], padding=True, return_tensors="pt"
            ).to(DEVICE)
            
            generated_ids = self.model.generate(**inputs, max_new_tokens=10, do_sample=False)
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True
            )[0]
            
            pred_id = self._parse_response(output_text)
            y_pred.append(pred_id)
            
            prob_vec = np.zeros(len(LABEL_MAP))
            prob_vec[pred_id] = 1.0
            y_probs.append(prob_vec)
            
        return np.array(y_pred), np.array(y_probs)