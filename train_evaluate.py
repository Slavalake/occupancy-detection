"""Eksperimen benchmark UCI; jalankan dari direktori proyek."""
from pathlib import Path
import json
import platform
import time
import hashlib
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, make_scorer)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "Occupancy Detection"
OUT = ROOT / "hasil_eksperimen"
FEATURES = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]


def main():
    OUT.mkdir(exist_ok=True)
    datasets, audits = {}, []
    for name in ["datatraining", "datatest", "datatest2"]:
        file = DATA / f"{name}.txt"
        df = pd.read_csv(file, index_col=0)
        df["date"] = pd.to_datetime(df["date"])
        if not df["date"].is_monotonic_increasing:
            raise ValueError(f"Timestamp tidak berurutan: {name}")
        if not df["Occupancy"].isin([0, 1]).all():
            raise ValueError(f"Label tidak valid: {name}")
        if not np.isfinite(df[FEATURES].dropna().to_numpy()).all():
            raise ValueError(f"Nilai tak hingga: {name}")
        datasets[name] = df
        audits.append({"file": file.name, "rows": len(df),
                       "empty": int((df.Occupancy == 0).sum()),
                       "occupied": int((df.Occupancy == 1).sum()),
                       "start": str(df.date.min()), "end": str(df.date.max()),
                       "missing": df.isna().sum().to_dict(),
                       "duplicate_timestamps": int(df.date.duplicated().sum()),
                       "duplicate_full_rows": int(df.duplicated().sum()),
                       "sha256": hashlib.sha256(file.read_bytes()).hexdigest()})
    train = datasets["datatraining"]
    X, y = train[FEATURES], train.Occupancy
    splits = list(TimeSeriesSplit(n_splits=5, gap=60).split(X))
    fold_info = []
    for n, (a, b) in enumerate(splits, 1):
        fold_info.append({"fold": n, "train_rows": len(a), "valid_rows": len(b),
                          "train_classes": y.iloc[a].value_counts().to_dict(),
                          "valid_classes": y.iloc[b].value_counts().to_dict(),
                          "train_end": str(train.date.iloc[a[-1]]),
                          "valid_start": str(train.date.iloc[b[0]])})
        if y.iloc[a].nunique() < 2:
            raise ValueError(f"Fold {n}: data latih hanya satu kelas.")
    scorer = make_scorer(f1_score, average="macro", labels=[0, 1], zero_division=0)
    candidates = {
        "Baseline": (DummyClassifier(strategy="most_frequent"), {}),
        "Extra Trees": (ExtraTreesClassifier(random_state=42, n_jobs=1), {
            "model__n_estimators": [100, 300], "model__max_depth": [None, 10],
            "model__min_samples_leaf": [1, 3]}),
        "AdaBoost": (AdaBoostClassifier(estimator=DecisionTreeClassifier(random_state=42), random_state=42), {
            "model__n_estimators": [50, 100], "model__learning_rate": [0.1, 1.0],
            "model__estimator__max_depth": [1, 2]})}
    summaries, models = [], {}
    for name, (estimator, grid) in candidates.items():
        print(f"Melatih {name}...", flush=True)
        pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", estimator)])
        search = GridSearchCV(pipeline, grid, scoring=scorer, cv=splits,
                              n_jobs=2, refit=True, error_score="raise")
        start = time.perf_counter()
        search.fit(X, y)
        elapsed = time.perf_counter() - start
        slug = name.lower().replace(" ", "_")
        pd.DataFrame(search.cv_results_).to_csv(OUT / f"cv_{slug}.csv", index=False)
        models[name] = search.best_estimator_
        joblib.dump(search.best_estimator_, OUT / f"model_{slug}.joblib")
        for test_name in ["datatest", "datatest2"]:
            test = datasets[test_name]
            pred = search.predict(test[FEATURES])
            report = classification_report(test.Occupancy, pred, labels=[0, 1],
                                           output_dict=True, zero_division=0)
            cm = confusion_matrix(test.Occupancy, pred, labels=[0, 1])
            (OUT / f"report_{slug}_{test_name}.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8")
            record = {"model": name, "test": test_name,
                      "cv_macro_f1_mean": search.best_score_,
                      "cv_macro_f1_std": search.cv_results_["std_test_score"][search.best_index_],
                      "search_and_refit_seconds": elapsed,
                      "best_params": json.dumps(search.best_params_),
                      "accuracy": report["accuracy"], "macro_f1": report["macro avg"]["f1-score"],
                      "tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                      "fn": int(cm[1, 0]), "tp": int(cm[1, 1])}
            for cls in ["0", "1"]:
                for metric in ["precision", "recall", "f1-score"]:
                    record[f"class_{cls}_{metric}"] = report[cls][metric]
            summaries.append(record)
            ConfusionMatrixDisplay(cm, display_labels=["Kosong", "Terisi"]).plot(cmap="Blues", colorbar=False)
            plt.title(f"{name} — {test_name}")
            plt.tight_layout()
            plt.savefig(OUT / f"cm_{slug}_{test_name}.png", dpi=200)
            plt.close()
            pd.DataFrame({"date": test.date, "actual": test.Occupancy, "predicted": pred}).to_csv(
                OUT / f"predictions_{slug}_{test_name}.csv", index=False)
    results = pd.DataFrame(summaries)
    results.to_csv(OUT / "ringkasan_evaluasi.csv", index=False)
    # Pemilihan hanya dari CV data latih, tidak memakai skor uji.
    valid = results[results.model != "Baseline"].drop_duplicates("model")
    winner = valid.sort_values(["cv_macro_f1_mean", "model"], ascending=[False, True]).iloc[0].model
    joblib.dump({"model": models[winner], "features": FEATURES, "name": winner}, OUT / "model_terpilih.joblib")
    metadata = {"python": platform.python_version(), "platform": platform.platform(),
                "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                "features": FEATURES, "seed": 42, "gap_records": 60,
                "selected_by_training_cv": winner, "audit": audits, "folds": fold_info,
                "note": "Benchmark UCI saja; bukan validasi UHO atau bukti penghematan energi."}
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    for test_name in ["datatest", "datatest2"]:
        subset = results[results.test == test_name].set_index("model")
        subset[["class_1_precision", "class_1_recall", "macro_f1"]].plot.bar(ylim=(0, 1.05), rot=0)
        plt.title(f"Evaluasi {test_name}")
        plt.ylabel("Skor")
        plt.tight_layout()
        plt.savefig(OUT / f"perbandingan_{test_name}.png", dpi=200)
        plt.close()
    print(results[["model", "test", "cv_macro_f1_mean", "accuracy", "macro_f1", "class_1_recall"]].to_string(index=False))
    print(f"Model terpilih berdasarkan CV: {winner}")


if __name__ == "__main__":
    main()
