from pathlib import Path

SAMPLE_RATE = 22050
DURATION = 30
N_MFCC = 20

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "genres_original"
PROCESSED_DIR = ROOT / "data" / "processed"
FEATURES_CSV = PROCESSED_DIR / "features.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "genre_pipeline.joblib"