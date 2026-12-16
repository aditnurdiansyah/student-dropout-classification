import argparse
import json
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

TARGET = "Target"
SEEDS = list(range(42, 52))   # 10 split acak; seed 42 dipakai untuk analisis rinci
TEST_SIZE = 0.20
CV_FOLDS = 5
SCORING = "f1_macro"          # kriteria pemilihan hiperparameter pada Grid Search

# Definisi model dan ruang pencarian Grid Search
def get_models(seed):
    """Return: {nama: (estimator, perlu_standardisasi, param_grid)}"""
    return {
        "Decision Tree": (
            DecisionTreeClassifier(random_state=seed), False,
            {"clf__criterion": ["gini", "entropy"],
             "clf__max_depth": [3, 5, 7, 10, None],
             "clf__min_samples_leaf": [1, 5, 10, 20]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=seed, n_jobs=1), False,
            {"clf__n_estimators": [100, 300],
             "clf__max_depth": [10, None],
             "clf__min_samples_leaf": [1, 3]},
        ),
        "K-Nearest Neighbors": (
            KNeighborsClassifier(), True,
            {"clf__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31],
             "clf__weights": ["uniform", "distance"],
             "clf__metric": ["euclidean", "manhattan"]},
        ),
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, random_state=seed), True,
            {"clf__C": [0.01, 0.1, 1, 10, 100]},
        ),
        "SVM (RBF)": (
            SVC(kernel="rbf", random_state=seed), True,
            {"clf__C": [0.1, 1, 10],
             "clf__gamma": ["scale", 0.01, 0.001]},
        ),
        "Gradient Boosting": (
            HistGradientBoostingClassifier(random_state=seed), False,
            {"clf__learning_rate": [0.05, 0.1],
             "clf__max_iter": [100, 200],
             "clf__max_depth": [3, None]},
        ),
    }

def build_pipeline(estimator, scale):
    """Imputer (pengaman bila ada NaN) -> StandardScaler (bila perlu) -> model."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler() if scale else "passthrough"),
        ("clf", estimator),
    ])

# Data
def load_data(path):
    # sep=None: otomatis mengenali pemisah koma atau titik koma
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    if TARGET not in df.columns:
        raise SystemExit(f"Kolom '{TARGET}' tidak ditemukan. Kolom yang ada: {list(df.columns)}")
    X = df.drop(columns=TARGET).apply(pd.to_numeric, errors="raise")
    y = df[TARGET].astype(str).str.strip()
    return X, y

# Satu seed = satu split acak, semua model
def run_seed(X, y, seed, classes):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=seed)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    rows, cms, importance = [], {}, None

    for name, (est, scale, grid) in get_models(seed).items():
        # --- 1) parameter bawaan
        base = build_pipeline(est, scale).fit(X_tr, y_tr)
        p0 = base.predict(X_te)

        # --- 2) Grid Search (data latih saja)
        t0 = time.time()
        gs = GridSearchCV(build_pipeline(est, scale), grid, cv=cv,
                          scoring=SCORING, n_jobs=-1, refit=True)
        gs.fit(X_tr, y_tr)
        tuning_s = time.time() - t0
        p1 = gs.predict(X_te)

        per_class = f1_score(y_te, p1, labels=classes, average=None)
        row = {
            "seed": seed, "model": name,
            "acc_default": accuracy_score(y_te, p0),
            "f1macro_default": f1_score(y_te, p0, average="macro"),
            "acc_tuned": accuracy_score(y_te, p1),
            "f1macro_tuned": f1_score(y_te, p1, average="macro"),
            "cv_f1macro_best": gs.best_score_,
            "tuning_seconds": tuning_s,
            "n_train": len(X_tr), "n_test": len(X_te),
            "best_params": json.dumps({k.replace("clf__", ""): v for k, v in gs.best_params_.items()}),
        }
        for c, v in zip(classes, per_class):
            row[f"f1_{c.lower()}"] = v
        rows.append(row)

        if seed == SEEDS[0]:
            cms[name] = confusion_matrix(y_te, p1, labels=classes).tolist()
            if name == "Random Forest":
                rf = gs.best_estimator_.named_steps["clf"]
                importance = pd.Series(rf.feature_importances_, index=X.columns) \
                               .sort_values(ascending=False)
        print(f"   {name:22s} default {row['acc_default']:.4f} | tuned {row['acc_tuned']:.4f} "
              f"| macro-F1 {row['f1macro_default']:.4f} -> {row['f1macro_tuned']:.4f} "
              f"({tuning_s:.0f} dtk)", flush=True)
    return rows, cms, importance

# Ringkasan dan grafik
def summarize(res):
    g = res.groupby("model")
    s = g.agg(
        n_seeds=("seed", "nunique"),
        acc_default_mean=("acc_default", "mean"), acc_default_std=("acc_default", "std"),
        f1macro_default_mean=("f1macro_default", "mean"), f1macro_default_std=("f1macro_default", "std"),
        acc_tuned_mean=("acc_tuned", "mean"), acc_tuned_std=("acc_tuned", "std"),
        f1macro_tuned_mean=("f1macro_tuned", "mean"), f1macro_tuned_std=("f1macro_tuned", "std"),
        f1_dropout_mean=("f1_dropout", "mean"), f1_enrolled_mean=("f1_enrolled", "mean"),
        f1_graduate_mean=("f1_graduate", "mean"),
        tuning_seconds_mean=("tuning_seconds", "mean"),
    )
    s["delta_acc_tuned_vs_default"] = s["acc_tuned_mean"] - s["acc_default_mean"]
    s["delta_f1macro_tuned_vs_default"] = s["f1macro_tuned_mean"] - s["f1macro_default_mean"]
    return s.sort_values("f1macro_tuned_mean", ascending=False)

def paired_tests(res, best):
    """Uji t berpasangan antar-seed: model terbaik vs model lain (indikatif)."""
    out = []
    for metric in ["acc_tuned", "f1macro_tuned"]:
        p = res.pivot(index="seed", columns="model", values=metric)
        for m in p.columns:
            if m == best:
                continue
            d = p[best] - p[m]
            pv = stats.ttest_rel(p[best], p[m]).pvalue if len(d) > 1 else np.nan
            out.append({"metric": metric, "best_model": best, "other_model": m,
                        "mean_diff": d.mean(), "p_value": pv,
                        "best_wins": int((d > 0).sum()), "n_seeds": len(d)})
    return pd.DataFrame(out)

def plot_class_distribution(y, out):
    vc = y.value_counts().reindex(["Graduate", "Dropout", "Enrolled"])
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    bars = ax.bar(vc.index, vc.values, color=["#2a9d8f", "#d1495b", "#edae49"])
    for b, v in zip(bars, vc.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 25, f"{v} ({v / len(y) * 100:.1f}%)", ha="center", fontsize=9)
    ax.set_ylabel("Jumlah mahasiswa"); ax.set_ylim(0, vc.max() * 1.15)
    ax.set_title("Distribusi kelas target")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_class_distribution.png"), dpi=170); plt.close(fig)

def plot_model_comparison(s, out):
    names = list(s.index)
    x = np.arange(len(names)); w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, (m, title) in zip(axes, [("acc", "Akurasi data uji (%)"), ("f1macro", "Macro-F1 data uji (%)")]):
        ax.bar(x - w / 2, s[f"{m}_default_mean"] * 100, w, yerr=s[f"{m}_default_std"] * 100,
               capsize=3, label="Parameter bawaan", color="#edae49")
        ax.bar(x + w / 2, s[f"{m}_tuned_mean"] * 100, w, yerr=s[f"{m}_tuned_std"] * 100,
               capsize=3, label="Grid Search", color="#00798c")
        ax.set_xticks(x); ax.set_xticklabels([n.replace(" ", "\n", 1) for n in names], fontsize=7.5)
        lo = min(s[f"{m}_default_mean"].min(), s[f"{m}_tuned_mean"].min()) * 100
        ax.set_ylim(max(0, lo - 12), 90 if m == "acc" else 85)
        ax.set_title(title, fontsize=10); ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Perbandingan model (rata-rata dan simpangan baku antar-seed)", fontsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_model_comparison.png"), dpi=170); plt.close(fig)

def plot_importance(imp, out, top=12):
    top_imp = imp.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.barh(top_imp.index, top_imp.values, color="#00798c")
    ax.set_xlabel("Feature importance (Random Forest)")
    ax.set_title(f"{top} fitur terpenting")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_feature_importance.png"), dpi=170); plt.close(fig)

def plot_confusion(cm, classes, name, out):
    cm = np.array(cm); norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n({norm[i, j] * 100:.0f}%)", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Sebenarnya")
    ax.set_title(f"Confusion matrix - {name}\n(split seed {SEEDS[0]})", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_confusion_matrix.png"), dpi=170); plt.close(fig)

# Main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/dataset.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--repeats", type=int, default=len(SEEDS), help="jumlah split acak (maks. 10)")
    ap.add_argument("--max-new", type=int, default=None, help="batasi jumlah seed baru per eksekusi")
    args = ap.parse_args()

    if not os.path.isfile(args.csv):
        raise SystemExit(f"File '{args.csv}' tidak ditemukan.\n"
                         "Letakkan dataset Kaggle di folder data/ atau tentukan lokasinya dengan --csv.")
    os.makedirs(args.out, exist_ok=True)

    X, y = load_data(args.csv)
    classes = sorted(y.unique())
    print("=" * 68)
    print(f"Dataset: {len(X)} baris, {X.shape[1]} fitur, kelas = {classes}")
    print("Distribusi kelas:", y.value_counts().to_dict())
    print(f"Nilai hilang: {int(X.isna().sum().sum())} | baris duplikat: {int(X.duplicated().sum())}")
    print("=" * 68)
    plot_class_distribution(y, args.out)

    res_path = os.path.join(args.out, "results_per_seed.csv")
    res = pd.read_csv(res_path) if os.path.isfile(res_path) else pd.DataFrame()
    done = set(res["seed"].unique()) if len(res) else set()

    todo = [s for s in SEEDS[: args.repeats] if s not in done]
    if args.max_new is not None:
        todo = todo[: args.max_new]
    t0 = time.time()
    for seed in todo:
        print(f"[seed {seed}] mulai", flush=True)
        rows, cms, importance = run_seed(X, y, seed, classes)
        res = pd.concat([res, pd.DataFrame(rows)], ignore_index=True)
        res.to_csv(res_path, index=False)          # simpan setiap selesai satu seed
        if cms:
            json.dump({"classes": classes, "cm": cms}, open(os.path.join(args.out, "confusion_matrices_seed42.json"), "w"))
        if importance is not None:
            importance.to_csv(os.path.join(args.out, "rf_feature_importance_seed42.csv"), header=["importance"])
        print(f"[seed {seed}] selesai (total {time.time() - t0:.0f} dtk)\n", flush=True)

    if res.empty:
        raise SystemExit("Belum ada hasil.")
    res = res[res["seed"].isin(SEEDS[: args.repeats])]

    # ---- ringkasan
    s = summarize(res)
    s.to_csv(os.path.join(args.out, "summary.csv"))
    best = s.index[0]
    tests = paired_tests(res, best)
    tests.to_csv(os.path.join(args.out, "paired_tests.csv"), index=False)
    plot_model_comparison(s, args.out)

    imp_path = os.path.join(args.out, "rf_feature_importance_seed42.csv")
    if os.path.isfile(imp_path):
        plot_importance(pd.read_csv(imp_path, index_col=0)["importance"], args.out)
    cm_path = os.path.join(args.out, "confusion_matrices_seed42.json")
    if os.path.isfile(cm_path):
        d = json.load(open(cm_path))
        if best in d["cm"]:
            plot_confusion(d["cm"][best], d["classes"], best, args.out)

    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print("=" * 68)
    print(f"RINGKASAN ({res['seed'].nunique()} seed; diurutkan menurut macro-F1 setelah Grid Search)")
    show = s[["acc_default_mean", "acc_default_std", "acc_tuned_mean", "acc_tuned_std",
              "f1macro_default_mean", "f1macro_tuned_mean", "f1macro_tuned_std"]].round(4)
    print(show.to_string())
    print(f"\nModel terbaik (macro-F1 rata-rata): {best}")
    print(f"Hasil lengkap tersimpan di folder: {args.out}/")

if __name__ == "__main__":
    main()