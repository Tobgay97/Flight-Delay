import pandas as pd
from pathlib import Path

def load_month(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path, low_memory=False)
    return df

def main():
    raw_dir = Path('data_compressed')
    out_dir = Path('data')
    out_dir.mkdir(parents=True, exist_ok=True)
    # Example: take a small sample for dev runs
    sampled = []
    for f in sorted(raw_dir.glob('*.csv'))[:2]:
        df = load_month(str(f))
        sampled.append(df.sample(n=min(5000, len(df)), random_state=42))
    if sampled:
        sample_df = pd.concat(sampled, ignore_index=True)
        sample_df.to_parquet(out_dir / 'sample.parquet', index=False)
        print('Wrote data/sample.parquet')
    else:
        print('No CSV files found in data_compressed/.')

if __name__ == '__main__':
    main()
