import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

from datasets import LOADERS
from scaling_techniques import TECHNIQUES, LectureScaler, default_mode

SEED = 42
N_FOLDS = 10
RESULTS = Path(__file__).resolve().parent.parent / "Results"
RESULTS.mkdir(exist_ok=True)


def make_models():
    return {
        "SVM": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, random_state=SEED, n_jobs=1, verbosity=0),
    }


def scores_for_auc(model, X):
    if hasattr(model, "predict_proba") and not isinstance(model[-1], SVC):
        return model.predict_proba(X)
    return model.decision_function(X)


def macro_auc(y, s, n_classes):
    """ROC-AUC: binary -> usual AUC; multi-class -> one-vs-rest macro average."""
    if n_classes == 2:
        s = s[:, 1] if s.ndim == 2 else s
        return roc_auc_score(y, s)
    return np.mean([roc_auc_score(y == k, s[:, k]) for k in range(n_classes)])


def run_fold(ds, X, y, model_name, model, technique, mode, fold, tr, te):
    n_classes = len(np.unique(y))
    pipe = Pipeline([
        # learned on the training fold
        ("impute", SimpleImputer(strategy="median")),
        ("scale", LectureScaler(technique, mode=mode)),
        ("model", clone(model)),
    ])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        t0 = time.process_time()
        pipe.fit(X[tr], y[tr])
        pred = pipe.predict(X[te])
        cpu = time.process_time() - t0
        pred_tr = pipe.predict(X[tr])
        s = scores_for_auc(pipe, X[te])
    avg = "binary" if n_classes == 2 else "macro"
    return {
        "dataset": ds, "model": model_name, "technique": technique, "mode": mode, "fold": fold,
        "accuracy": accuracy_score(y[te], pred),
        "precision": precision_score(y[te], pred, average=avg, zero_division=0),
        "recall": recall_score(y[te], pred, average=avg, zero_division=0),
        "f1_train": f1_score(y[tr], pred_tr, average=avg),
        "f1_test": f1_score(y[te], pred, average=avg),
        "roc_auc": macro_auc(y[te], s, n_classes),
        "cpu_time": cpu,
    }


def build_tasks(settings, datasets):
    tasks = []
    for ds, (X, y) in datasets.items():
        folds = list(StratifiedKFold(N_FOLDS, shuffle=True,
                     random_state=SEED).split(X, y))
        for m_name, model in make_models().items():
            for tech, mode in settings:
                for k, (tr, te) in enumerate(folds):
                    tasks.append(
                        (ds, X, y, m_name, model, tech, mode, k, tr, te))
    # heavy jobs first (better load balancing)
    tasks.sort(key=lambda t: -len(t[2]))
    return tasks


def load_all():
    data, infos = {}, {}
    for name, loader in LOADERS.items():
        X, y, info = loader()
        data[name] = (X.to_numpy(dtype=float), y)
        infos[name] = info
    return data, infos


def run(settings, out_name, datasets):
    tasks = build_tasks(settings, datasets)
    print(f"{out_name}: {len(tasks)} fits")
    t0 = time.time()
    rows = Parallel(n_jobs=-1, verbose=5)(delayed(run_fold)(*t) for t in tasks)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"{out_name}_per_fold.csv", index=False)
    print(f"{out_name}: done in {time.time() - t0:.0f} s")
    return df


def main_settings():
    return [(t, default_mode(t)) for t in TECHNIQUES]


def extension_settings():
    out = []
    for t in TECHNIQUES:
        if t == "baseline":
            continue
        for mode in ("row", "col", "rowcol"):
            # default mode already in Experiment 1
            if mode != default_mode(t):
                out.append((t, mode))
    return out


def run_tuned_svm(datasets, name="WDBC"):
    """Experiment 3: grid search over C and gamma (same grid as reference [1] of the paper)."""
    X, y = datasets[name]
    grid = {"model__C": 2.0 **
            np.arange(-5, 16, 2), "model__gamma": 2.0 ** np.arange(-15, 4, 2)}
    outer = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED)

    def one(tech, k, tr, te):
        pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", LectureScaler(
            tech, mode=default_mode(tech))), ("model", SVC(kernel="rbf", max_iter=200000))])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t0 = time.process_time()
            gs = GridSearchCV(pipe, grid, cv=inner,
                              scoring="accuracy", n_jobs=1).fit(X[tr], y[tr])
            pred = gs.predict(X[te])
            cpu = time.process_time() - t0
        return {"dataset": name, "technique": tech, "fold": k,
                "accuracy": accuracy_score(y[te], pred), "f1_test": f1_score(y[te], pred),
                "C": gs.best_params_["model__C"], "gamma": gs.best_params_["model__gamma"],
                "cpu_time": cpu}

    jobs = [(t, k, tr, te) for t in TECHNIQUES for k,
            (tr, te) in enumerate(outer.split(X, y))]
    rows = Parallel(n_jobs=-1, verbose=5)(delayed(one)(*j) for j in jobs)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "tuned_svm_per_fold.csv", index=False)
    return df


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    data, infos = load_all()
    if only:
        data = {k: v for k, v in data.items() if k in only}
    (RESULTS / "dataset_info.json").write_text(__import__("json").dumps(infos, indent=2))
    if what in ("main", "all"):
        run(main_settings(), "exp1_main" +
            ("_" + "_".join(only) if only else ""), data)
    if what in ("extension", "all"):
        run(extension_settings(), "exp2_extension" +
            ("_" + "_".join(only) if only else ""), data)
    if what in ("tuned", "all"):
        run_tuned_svm(data)
