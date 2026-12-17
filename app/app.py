import sys
import tempfile
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from genre_classifier.predict import predict_genre

st.set_page_config(page_title="Music Genre Classifier", page_icon="🎵")
st.title("🎵 Music Genre Classifier")
st.caption("Upload a song to predict its genre.")

uploaded = st.file_uploader("Upload a song", type=["wav", "mp3", "ogg", "flac"])

if uploaded is not None:
    st.audio(uploaded)

    suffix = Path(uploaded.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getbuffer())
        tmp_path = tmp.name

    try:
        with st.spinner("Analyzing..."):
            result = predict_genre(tmp_path)
    except Exception as e:
        st.error(f"Analyze failed: {e}")
    else:
        top_genre, top_p = next(iter(result.items()))
        st.subheader(f"Prediction: {top_genre} ({top_p:.1%})")

        df = pd.DataFrame(
            {"genre": list(result.keys()), "probability": list(result.values())}
        ).set_index("genre")
        st.bar_chart(df)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

st.info("The model can only predict GTZAN's 10 genres, others will be categorized to the closest genre.")