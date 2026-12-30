from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "Datasets" / "raw"
CLEAN = ROOT / "Datasets" / "clean"
CLEAN.mkdir(parents=True, exist_ok=True)


def _report(name, field, df_raw, X, y, class_names, notes):
    counts = np.bincount(y)
    return {
        "name": name,
        "field": field,
        "samples_raw": len(df_raw),
        "samples": len(X),
        "features": X.shape[1],
        "classes": len(class_names),
        "class_names": class_names,
        "class_counts": counts.tolist(),
        "missing_pct": round(100 * df_raw.isna().sum().sum() / df_raw.size, 2),
        "duplicates_removed": int(len(df_raw) - len(X)),
        "minority_pct": round(100 * counts.min() / counts.sum(), 2),
        "feature_range_ratio": float(
            np.log10(X.abs().max().max() / X.abs().replace(0, np.nan).min().min())),
        "notes": notes,
    }


def load_hcv():
    raw = pd.read_csv(RAW / "hcv_data.csv")
    df = raw.copy()
    df = df.drop(columns=[c for c in df.columns if c.lower() in ("id", "unnamed: 0")])
    df["Sex"] = df["Sex"].map({"m": 1, "f": 0})
    df["target"] = df["Category"].str.startswith("0").map({True: 0, False: 1})
    df = df.drop(columns=["Category"]).drop_duplicates()
    invalid = int((df.drop(columns="target") < 0).sum().sum())
    X, y = df.drop(columns="target"), df["target"].to_numpy()
    df.to_csv(CLEAN / "hcv_clean.csv", index=False)
    info = _report("HCV (Hepatitis C)", "Medicine", raw, X, y, ["Healthy", "Liver disease"],
                   f"Sex encoded 1/0; 5 categories merged to healthy vs disease; "
                   f"{invalid} negative (invalid) values; missing values imputed by median inside CV")
    info["invalid_pct"] = 0.0
    return X, y, info


def load_wdbc():
    path = RAW / "wdbc.csv"
    if not path.exists():
        from sklearn.datasets import load_breast_cancer
        d = load_breast_cancer(as_frame=True)
        tmp = d.frame.copy()
        tmp.insert(0, "ID", range(1, len(tmp) + 1))
        tmp["Diagnosis"] = np.where(d.target == 0, "M", "B")
        tmp = tmp.drop(columns="target")
        tmp.to_csv(path, index=False)
    raw = pd.read_csv(path)
    df = raw.drop(columns=["ID"]).drop_duplicates()
    df["target"] = (df["Diagnosis"] == "M").astype(int)
    df = df.drop(columns="Diagnosis")
    X, y = df.drop(columns="target"), df["target"].to_numpy()
    df.to_csv(CLEAN / "wdbc_clean.csv", index=False)
    info = _report("Breast Cancer (WDBC)", "Medicine", raw, X, y, ["Benign", "Malignant"],
                   "ID removed; diagnosis encoded malignant = 1")
    info["invalid_pct"] = 0.0
    return X, y, info


def load_raisin():
    raw = pd.read_csv(RAW / "raisin.csv")
    df = raw.drop_duplicates().copy()
    df["target"] = (df["Class"] == "Besni").astype(int)
    df = df.drop(columns="Class")
    X, y = df.drop(columns="target"), df["target"].to_numpy()
    df.to_csv(CLEAN / "raisin_clean.csv", index=False)
    info = _report("Raisin", "Agriculture", raw, X, y, ["Kecimen", "Besni"],
                   "Class encoded Kecimen = 0, Besni = 1")
    info["invalid_pct"] = 0.0
    return X, y, info


def load_dropout():
    path = RAW / "students_dropout.csv"
    with open(path, encoding="utf-8-sig") as f:
        sep = ";" if f.readline().count(";") > 5 else ","
    raw = pd.read_csv(path, sep=sep)
    raw.columns = [c.strip().replace("\t", " ") for c in raw.columns]
    df = raw.drop_duplicates().copy()
    order = {"Dropout": 0, "Enrolled": 1, "Graduate": 2}
    df["target"] = df["Target"].map(order)
    df = df.drop(columns="Target")
    X, y = df.drop(columns="target"), df["target"].to_numpy()
    df.to_csv(CLEAN / "students_dropout_clean.csv", index=False)
    info = _report("Students' Dropout", "Education", raw, X, y, ["Dropout", "Enrolled", "Graduate"],
                   "Target encoded Dropout = 0, Enrolled = 1, Graduate = 2; "
                   "coded categorical attributes kept as provided by UCI")
    info["invalid_pct"] = 0.0
    return X, y, info


LOADERS = {
    "WDBC": load_wdbc,
    "HCV": load_hcv,
    "Raisin": load_raisin,
    "Dropout": load_dropout,
}

if __name__ == "__main__":
    for name, loader in LOADERS.items():
        X, y, info = loader()
        print(name, "| samples:", info["samples"], "| features:", info["features"],
              "| classes:", info["class_counts"], "| missing %:", info["missing_pct"],
              "| duplicates removed:", info["duplicates_removed"])
