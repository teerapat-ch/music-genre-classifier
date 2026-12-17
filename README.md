# Music Genre Classifier

A web app that predicts a song's genre by analyzing its audio features with machine learning. Built with Streamlit, it uses the trained model saved at `models/genre_pipeline.joblib` and displays genre predictions with probability scores.

## Dataset

This project uses the [GTZAN Genre Collection](https://www.tensorflow.org/datasets/catalog/gtzan), which contains music from 10 genres: blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, and rock.

To build a feature dataset from the audio files, place GTZAN files under `data/raw/genres_original/<genre>/` and run `python -m genre_classifier.build_dataset`. The script saves the results to `data/processed/features.csv`. The `data/` directory is not included in Git.

## How It Works

1. Upload an audio file through the web app.
2. Load and convert the audio to mono at a sample rate of 22,050 Hz. If it is longer than 30 seconds, the middle 30 seconds are used.
3. Use [librosa](https://librosa.org/) to extract features such as MFCCs, chroma, spectral contrast, zero-crossing rate, and tempo.
4. Pass the features to the saved pipeline and display the predictions ranked by probability score.

## Limitations

The model can predict only the 10 genres in GTZAN. Songs from other genres will be assigned to whichever supported genre the model considers the closest. Probability scores are model outputs and are not a guarantee of how listeners will perceive the music.

## Installation and Local Setup

You need Python, FFmpeg, and libsndfile installed. The system packages are listed in `packages.txt`.

```bash
git clone https://github.com/teerapat-ch/music-genre-classifier.git
cd music-genre-classifier

python -m venv .venv
```

Activate the virtual environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the dependencies and start the app:

```bash
python -m pip install -r requirements.txt
streamlit run app/app.py
```

Open the URL shown in the terminal to use the app.

## Project Structure

```text
music-genre-classifier/
├── app/
│   └── app.py                     # Streamlit app for uploading audio and viewing predictions
├── genre_classifier/
│   ├── build_dataset.py            # Extracts features from GTZAN and builds a CSV
│   ├── config.py                   # Default settings and file paths
│   ├── features.py                 # Loads audio and extracts features with librosa
│   └── predict.py                  # Loads the model and predicts music genres
├── models/
│   └── genre_pipeline.joblib       # Trained and saved model pipeline
├── notebooks/
│   ├── 01_explore_audio.ipynb      # Audio data exploration
│   └── 02_model_comparison.ipynb   # Model experiments and comparison
├── requirements.txt               # App dependencies
├── requirements-dev.txt           # Development dependencies
└── packages.txt                    # Required system packages
```

## Credits

- **GTZAN Genre Collection** — George Tzanetakis and Perry Cook, *Musical genre classification of audio signals* (2002). [Dataset details](https://www.tensorflow.org/datasets/catalog/gtzan)
- **librosa** — A Python library for audio and music analysis. [Documentation](https://librosa.org/)
