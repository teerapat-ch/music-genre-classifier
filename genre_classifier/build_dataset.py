import pandas as pd
from tqdm import tqdm

from .config import RAW_DIR, PROCESSED_DIR, FEATURES_CSV
from .features import extract_features, feature_names


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(RAW_DIR.glob("*/*.wav"))
    print(f"{len(files)} audio files found.")

    rows, skipped = [], []
    for path in tqdm(files):
        try:
            vec = extract_features(str(path))
        except Exception as e:
            skipped.append((path.name, repr(e)))
            continue
        rows.append([path.name, path.parent.name, *vec])

    df = pd.DataFrame(rows, columns=["filename", "genre", *feature_names()])
    df.to_csv(FEATURES_CSV, index=False)

    print(f"Saved: {FEATURES_CSV}  shape={df.shape}")
    if skipped:
        print(f"Skipped {len(skipped)} files:")
        for name, err in skipped:
            print(f"  - {name}: {err}")


if __name__ == "__main__":
    main()