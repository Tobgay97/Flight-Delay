from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier

TARGET = "ArrDel15"  # 0/1 flag already in your data

# Columns you can know BEFORE the flight departs (safe to use)
SAFE_FEATURES = [
    # calendar
    "Year","Quarter","Month","DayofMonth","DayOfWeek",
    # schedule
    "CRSDepTime","CRSArrTime","CRSElapsedTime",
    # airline/route
    "IATA_CODE_Reporting_Airline","Reporting_Airline",
    "Origin","OriginState","Dest","DestState","Distance","DistanceGroup",
    # IDs are okay as proxies for airports/carriers
    "DOT_ID_Reporting_Airline","OriginAirportID","OriginAirportSeqID",
    "OriginCityMarketID","OriginCityName","OriginStateFips","OriginStateName","OriginWac",
    "DestAirportID","DestAirportSeqID","DestCityMarketID","DestCityName",
    "DestStateFips","DestStateName","DestWac",
    # time blocks
    "DepTimeBlk","ArrTimeBlk","Flights"
]

# Anything containing these substrings is considered leakage for an arrival-delay target
LEAKY_SUBSTRINGS = [
    "ArrDelay", "ArrTime", "ArrivalDelayGroups", "WheelsOn", "TaxiIn",
    "AirTime", "ActualElapsedTime", "DepDelay", "DepDel15", "WheelsOff",
    "TaxiOut", "FirstDepTime", "TotalAddGTime", "LongestAddGTime",
    "Div", "CancellationCode", "Cancelled", "Diverted"
]

def drop_leaky_columns(df: pd.DataFrame) -> pd.DataFrame:
    leaky = [c for c in df.columns if any(s.lower() in c.lower() for s in LEAKY_SUBSTRINGS)]
    keep = [c for c in SAFE_FEATURES if c in df.columns]
    # start from SAFE_FEATURES only (prevents sneaky leaks)
    clean = df[keep].copy()
    return clean

def main():
    data_path = Path("data") / "sample.parquet"
    if not data_path.exists():
        raise SystemExit("Run scripts/prepare_data.py first to create data/sample.parquet")

    df = pd.read_parquet(data_path)
    if TARGET not in df.columns:
        raise SystemExit(f"Target '{TARGET}' not found.")

    # Keep rows with known target and cast to int
    df = df[df[TARGET].notna()].copy()
    df[TARGET] = df[TARGET].astype(int)

    # Build feature table WITHOUT leaks
    X = drop_leaky_columns(df)
    y = df[TARGET]

    # One-hot encode categoricals
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    if cat_cols:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

    # Clean NA/Inf
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Baseline model
    clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)

    print("Features used:", X.shape[1])
    print("Accuracy :", round(accuracy_score(y_test, preds), 4))
    print("Precision:", round(precision_score(y_test, preds, zero_division=0), 4))
    print("Recall   :", round(recall_score(y_test, preds, zero_division=0), 4))
    print("F1       :", round(f1_score(y_test, preds, zero_division=0), 4))

if __name__ == "__main__":
    main()
