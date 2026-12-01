import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
from src.config import (
    FUSION_DIM, NUM_CLASSES, DROPOUT_RATE, BATCH_SIZE,
    LEARNING_RATE, EPOCHS, DEVICE, FIGURES_DIR, MODELS_DIR, BEST_MLP_PATH
)

class MultimodalFusionMLP(nn.Module):
    def __init__(self, input_dim=FUSION_DIM, num_classes=NUM_CLASSES, dropout=DROPOUT_RATE):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            
            nn.Linear(128, num_classes)
        )

    def forward(self, img_emb, txt_emb):
        # Fusión temprana por concatenación: [batch, 2048] + [batch, 768] -> [batch, 2816]
        fused = torch.cat((img_emb, txt_emb), dim=1)
        return self.classifier(fused)

def train_mlp(X_img_train, X_txt_train, y_train, X_img_val, X_txt_val, y_val):
    """Entrena el MLP con pesos balanceados y guarda las curvas de pérdida."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    train_ds = TensorDataset(X_img_train, X_txt_train, y_train)
    val_ds = TensorDataset(X_img_val, X_txt_val, y_val)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    # Calcular pesos inversos a la frecuencia para combatir el desbalanceo de clases
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train.numpy()),
        y=y_train.numpy()
    )
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
    
    model = MultimodalFusionMLP().to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    
    train_losses, val_losses = [], []
    best_val_loss = float("inf")
    
    for epoch in range(EPOCHS):
        # --- Entrenamiento ---
        model.train()
        running_train_loss = 0.0
        for img_b, txt_b, y_b in train_loader:
            img_b, txt_b, y_b = img_b.to(DEVICE), txt_b.to(DEVICE), y_b.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(img_b, txt_b)
            loss = criterion(outputs, y_b)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item() * y_b.size(0)
            
        epoch_train_loss = running_train_loss / len(train_ds)
        
        # --- Validación ---
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for img_b, txt_b, y_b in val_loader:
                img_b, txt_b, y_b = img_b.to(DEVICE), txt_b.to(DEVICE), y_b.to(DEVICE)
                outputs = model(img_b, txt_b)
                loss = criterion(outputs, y_b)
                running_val_loss += loss.item() * y_b.size(0)
                
        epoch_val_loss = running_val_loss / len(val_ds)
        
        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)
        
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), BEST_MLP_PATH)
            
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Época [{epoch+1}/{EPOCHS}] | Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f}")

    # Graficar curvas de pérdida
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Training Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.title("Curvas de Aprendizaje - MLP Multimodal")
    plt.xlabel("Épocas")
    plt.ylabel("Weighted Cross-Entropy Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "curvas_perdida_mlp.png")
    plt.close()
    
    model.load_state_dict(torch.load(BEST_MLP_PATH, map_location=DEVICE))
    return model