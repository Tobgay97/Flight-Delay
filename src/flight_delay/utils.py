from typing import Iterable
import pandas as pd

def to_bool(series: pd.Series, true_values: Iterable[str] = ('Y','YES','TRUE','1')) -> pd.Series:
    return series.astype(str).str.upper().isin(set(v.upper() for v in true_values)).astype(int)
