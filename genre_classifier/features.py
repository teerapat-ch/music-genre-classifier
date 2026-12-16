import numpy as np
import librosa

from .config import SAMPLE_RATE, DURATION, N_MFCC


def _mean_std(feat: np.ndarray) -> np.ndarray:
  """feat shape: (n_features, n_frames) -> เวกเตอร์ [means..., stds...]"""
  return np.concatenate([feat.mean(axis=1), feat.std(axis=1)])


def load_audio(path: str) -> np.ndarray:
  """โหลดเสียงแล้วตัดเหลือ DURATION วินาทีจากช่วงกลางเพลง"""
  y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
  target = SAMPLE_RATE * DURATION
  if len(y) > target:
    start = (len(y) - target) // 2
    y = y[start:start + target]
  return y


def extract_features(path: str) -> np.ndarray:
  y = load_audio(path)
  sr = SAMPLE_RATE

  mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
  chroma = librosa.feature.chroma_stft(y=y, sr=sr)
  contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
  centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
  rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
  zcr = librosa.feature.zero_crossing_rate(y)
  rms = librosa.feature.rms(y=y)

  tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
  tempo = float(np.atleast_1d(tempo)[0])

  return np.concatenate([
    _mean_std(mfcc),      # 20*2 = 40
    _mean_std(chroma),    # 12*2 = 24
    _mean_std(contrast),  #  7*2 = 14
    _mean_std(centroid),  #  2
    _mean_std(rolloff),   #  2
    _mean_std(zcr),       #  2
    _mean_std(rms),       #  2
    [tempo],              #  1
  ])                        # รวม 87 ค่า