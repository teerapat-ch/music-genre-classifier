import numpy as np
import librosa

from .config import SAMPLE_RATE, DURATION, N_MFCC


def _mean_std(feat: np.ndarray) -> np.ndarray:
	return np.concatenate([feat.mean(axis=1), feat.std(axis=1)])


def load_audio(path: str) -> np.ndarray:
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
		_mean_std(mfcc),
		_mean_std(chroma),
		_mean_std(contrast),
		_mean_std(centroid),
		_mean_std(rolloff),
		_mean_std(zcr),
		_mean_std(rms),
		[tempo],
	])

def feature_names() -> list[str]:
	def ms(name: str, n: int) -> list[str]:
		return [f"{name}_mean_{i}" for i in range(n)] + [f"{name}_std_{i}" for i in range(n)]

	return (
		ms("mfcc", N_MFCC)
		+ ms("chroma", 12)
		+ ms("contrast", 7)
		+ ms("centroid", 1)
		+ ms("rolloff", 1)
		+ ms("zcr", 1)
		+ ms("rms", 1)
		+ ["tempo"]
	)