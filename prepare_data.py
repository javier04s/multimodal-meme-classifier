import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW_DIR / "labels.csv")

def map_to_three_classes(row):
    if str(row.get("offensive", "")).lower() in ["very_offensive", "hateful_offensive", "slight"]:
        return "Ofensivo"
    if str(row.get("sarcasm", "")).lower() in ["general", "twisted_meaning", "very_twisted"]:
        return "Sarcastico"
    if str(row.get("overall_sentiment", "")).lower() in ["positive", "very_positive"]:
        return "Positivo"
    return None

df["label"] = df.apply(map_to_three_classes, axis=1)
df["image_path"] = df["image_name"].apply(lambda name: str(RAW_DIR / "images" / str(name)))

df_clean = df.dropna(subset=["label"]).copy()
df_clean = df_clean[df_clean["image_path"].apply(lambda p: Path(p).exists())]

# Muestra balanceada de 300 por clase (900 memes en total) compatible con pandas reciente
df_clean = (
    df_clean.sample(frac=1, random_state=42)
    .groupby("label", as_index=False)
    .head(300)
    .reset_index(drop=True)
)

output_file = PROCESSED_DIR / "memes_dataset.csv"
df_clean[["image_path", "label"]].to_csv(output_file, index=False)
print("Dataset reducido guardado:", df_clean["label"].value_counts().to_dict())