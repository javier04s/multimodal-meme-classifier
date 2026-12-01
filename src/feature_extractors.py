import torch
import torch.nn as nn
from torchvision import models, transforms
from transformers import DistilBertTokenizer, DistilBertModel
from PIL import Image, ImageFile
import numpy as np
import easyocr
from tqdm import tqdm
from src.config import DEVICE

# Permite cargar imágenes parcialmente truncadas sin lanzar OSError
ImageFile.LOAD_TRUNCATED_IMAGES = True

class MultimodalFeatureExtractor:
    def __init__(self):
        print(f"Inicializando extractores de características en {DEVICE}...")
        
        self.ocr_reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
        
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        resnet.fc = nn.Identity()
        for param in resnet.parameters():
            param.requires_grad = False
        self.cnn = resnet.to(DEVICE).eval()
        
        self.img_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        model_name = "distilbert-base-uncased"
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        self.bert = DistilBertModel.from_pretrained(model_name)
        for param in self.bert.parameters():
            param.requires_grad = False
        self.bert = self.bert.to(DEVICE).eval()

    def extract_text_ocr(self, pil_img: Image.Image) -> str:
        try:
            img_copy = pil_img.copy()
            img_copy.thumbnail((512, 512))
            results = self.ocr_reader.readtext(np.array(img_copy), detail=0)
            text = " ".join(results).strip()
            return text if len(text) > 0 else "[SIN_TEXTO]"
        except Exception:
            return "[SIN_TEXTO]"

    @torch.no_grad()
    def extract_image_embedding(self, pil_img: Image.Image) -> torch.Tensor:
        tensor_img = self.img_transform(pil_img).unsqueeze(0).to(DEVICE)
        return self.cnn(tensor_img).squeeze(0).cpu()

    @torch.no_grad()
    def extract_text_embedding(self, text: str) -> torch.Tensor:
        inputs = self.tokenizer(
            text, return_tensors="pt", padding=True, truncation=True, max_length=128
        ).to(DEVICE)
        outputs = self.bert(**inputs)
        return outputs.last_hidden_state[:, 0, :].squeeze(0).cpu()

    def process_dataframe(self, df, desc="Extrayendo características"):
        img_embeddings, txt_embeddings, ocr_texts = [], [], []
        
        for _, row in tqdm(df.iterrows(), total=len(df), desc=desc):
            try:
                pil_img = Image.open(row["image_path"]).convert("RGB")
            except Exception as e:
                print(f"\nImagen corrupta omitida ({row['image_path']}): {e}")
                pil_img = Image.new("RGB", (224, 224), color=(0, 0, 0))
            
            img_emb = self.extract_image_embedding(pil_img)
            extracted_txt = self.extract_text_ocr(pil_img)
            txt_emb = self.extract_text_embedding(extracted_txt)
            
            img_embeddings.append(img_emb)
            txt_embeddings.append(txt_emb)
            ocr_texts.append(extracted_txt)
            
        df["ocr_text"] = ocr_texts
        return (
            torch.stack(img_embeddings),
            torch.stack(txt_embeddings),
            torch.tensor(df["label_id"].values, dtype=torch.long)
        )