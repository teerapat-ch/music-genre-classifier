import joblib
import pandas as pd

from .config import MODEL_PATH
from .features import extract_features, feature_names

_pipeline = None


def _get_pipeline():
    global _pipeline
    if _pipeline is None:          # โหลดครั้งเดียว ไม่ต้องโหลดใหม่ทุกครั้งที่ predict
        _pipeline = joblib.load(MODEL_PATH)
    return _pipeline


def predict_genre(audio_path: str) -> dict[str, float]:
    """คืน {genre: probability} เรียงจากมากไปน้อย"""
    pipe = _get_pipeline()
    vec = extract_features(audio_path)

    # ใช้ DataFrame ที่มีชื่อคอลัมน์ให้ตรงกับตอนเทรน
    X = pd.DataFrame([vec], columns=feature_names())
    proba = pipe.predict_proba(X)[0]

    result = dict(zip(pipe.classes_, map(float, proba)))
    return dict(sorted(result.items(), key=lambda kv: kv[1], reverse=True))


if __name__ == "__main__":
    import sys
    for genre, p in predict_genre(sys.argv[1]).items():
        print(f"{genre:10s} {p:.1%}")