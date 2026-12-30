from scaling_techniques import TECHNIQUES, default_mode
from scipy import stats
import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")


ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "Results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

DATASETS = ["WDBC", "HCV", "Raisin", "Dropout"]
DS_TITLE = {"WDBC": "Breast Cancer (WDBC)", "HCV": "Hepatitis C (HCV)",
            "Raisin": "Raisin", "Dropout": "Students' Dropout"}
MODELS = ["SVM", "KNN", "XGBoost"]
TECH_ORDER = list(TECHNIQUES)
SHORT = {"baseline": "Baseline (no scaling)", "norm_01": "Normalisation [0,1]", "norm_m11": "Normalisation [-1,1]", "equilibration": "Equilibration", "arithmetic_mean": "Arithmetic mean", "geometric_mean": "Geometric mean",
         "debuchet_p1": "de Buchet p=1", "debuchet_p2": "de Buchet p=2", "debuchet_pinf": "de Buchet p=inf", "ibm_mpsx": "IBM MPSX", "lp_norm_p1": "Lp-norm p=1", "lp_norm_p2": "Lp-norm p=2", "lp_norm_pinf": "Lp-norm p=inf", "zscore": "Z-score"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                    "axes.spines.top": False, "axes.spines.right": False})


def load_main():
    parts = [pd.read_csv(p)
             for p in sorted(RES.glob("exp1_main*_per_fold.csv"))]
    return pd.concat(parts, ignore_index=True)


def summarise(df):
    """mean and std over the 10 folds, metrics in %."""
    met = ["accuracy", "precision", "recall", "f1_train", "f1_test", "roc_auc"]
    g = df.groupby(["dataset", "model", "technique"])
    mean = g[met].mean() * 100
    std = g[met].std() * 100
    cpu = g["cpu_time"].mean()
    out = mean.join(std, rsuffix="_std")
    out["overfit_gap"] = out["f1_train"] - out["f1_test"]
    out["cpu_time"] = cpu
    return out.reset_index()


# ---------------------------------------------------------------- charts --
def chart_target_distribution(infos):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
    colors = ["#2b5c8a", "#e07b39", "#4c9a5f"]
    for ax, ds in zip(axes, DATASETS):
        info = infos[ds]
        names, counts = info["class_names"], info["class_counts"]
        bars = ax.bar(names, counts, color=colors[:len(names)], width=0.6)
        for b, c in zip(bars, counts):
            ax.text(b.get_x() + b.get_width() / 2, c, f"{c}\n({100*c/sum(counts):.0f}%)",
                    ha="center", va="bottom", fontsize=8.5)
        ax.set_title(
            f"{DS_TITLE[ds]}\n({info['field']}, n = {sum(counts)})", fontsize=10)
        ax.set_ylim(0, max(counts) * 1.3)
        ax.tick_params(axis="x", labelsize=8.5)
        ax.set_ylabel("Samples" if ds == DATASETS[0] else "")
    fig.suptitle(
        "Target (class) distribution of the four datasets", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_target_distribution.png", dpi=200)
    plt.close(fig)
    # one chart per dataset too (for slides)
    for ds in DATASETS:
        info = infos[ds]
        fig, ax = plt.subplots(figsize=(4, 3.2))
        names, counts = info["class_names"], info["class_counts"]
        bars = ax.bar(names, counts, color=colors[:len(names)], width=0.6)
        for b, c in zip(bars, counts):
            ax.text(b.get_x() + b.get_width() / 2, c, f"{c} ({100*c/sum(counts):.0f}%)",
                    ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, max(counts) * 1.2)
        ax.set_title(f"{DS_TITLE[ds]}: target distribution", fontsize=10)
        fig.tight_layout()
        fig.savefig(FIG / f"target_distribution_{ds}.png", dpi=200)
        plt.close(fig)


def chart_heatmaps(summ):
    for metric, label, cmap in [("accuracy", "Accuracy (%)", "YlGnBu"), ("f1_test", "F1-score (%)", "YlOrBr")]:
        for ds in DATASETS:
            d = summ[summ.dataset == ds].pivot(
                index="technique", columns="model", values=metric)
            d = d.loc[TECH_ORDER, MODELS]
            d.index = [SHORT[t] for t in d.index]
            fig, ax = plt.subplots(figsize=(6.2, 6.4))
            sns.heatmap(d, annot=True, fmt=".2f", cmap=cmap, cbar_kws={"label": label},
                        linewidths=0.5, linecolor="white", ax=ax, annot_kws={"size": 9})
            # mark the best technique per model
            for j, m in enumerate(MODELS):
                i = int(np.argmax(d[m].to_numpy()))
                ax.add_patch(plt.Rectangle(
                    (j, i), 1, 1, fill=False, edgecolor="red", lw=2))
            ax.set_title(
                f"{DS_TITLE[ds]}: {label.split(' ')[0]} per technique and model\n(red box = best technique for that model)", fontsize=10)
            ax.set_xlabel("Model")
            ax.set_ylabel("Scaling technique")
            fig.tight_layout()
            fig.savefig(FIG / f"heatmap_{metric}_{ds}.png", dpi=200)
            plt.close(fig)


def chart_heatmaps_combined(summ):
    """Accuracy and F1 heatmaps side by side (one figure per dataset, for the paper)."""
    for ds in DATASETS:
        fig, axes = plt.subplots(1, 2, figsize=(12, 6.2))
        for ax, (metric, label, cmap) in zip(axes, [("accuracy", "Accuracy (%)", "YlGnBu"), ("f1_test", "F1-score (%)", "YlOrBr")]):
            d = summ[summ.dataset == ds].pivot(
                index="technique", columns="model", values=metric).loc[TECH_ORDER, MODELS]
            d.index = [SHORT[t] for t in d.index]
            sns.heatmap(d, annot=True, fmt=".2f", cmap=cmap, cbar_kws={"label": label, "shrink": 0.8},
                        linewidths=0.5, linecolor="white", ax=ax, annot_kws={"size": 9})
            for j, m in enumerate(MODELS):
                i = int(np.argmax(d[m].to_numpy()))
                ax.add_patch(plt.Rectangle(
                    (j, i), 1, 1, fill=False, edgecolor="red", lw=2))
            ax.set_title(label, fontsize=11, fontweight="bold")
            ax.set_xlabel("Model")
            ax.set_ylabel("Scaling technique" if metric == "accuracy" else "")
            if metric != "accuracy":
                ax.set_yticklabels([])
        fig.suptitle(
            f"{DS_TITLE[ds]}: performance of every scaling technique and model (red box = best per model)", fontsize=11)
        fig.tight_layout()
        fig.savefig(FIG / f"heatmaps_{ds}.png", dpi=200)
        plt.close(fig)


def chart_delta(summ):
    """Gain over the baseline (accuracy points) for every dataset x model."""
    base = summ[summ.technique == "baseline"].set_index(["dataset", "model"])[
        "accuracy"]
    s = summ.copy()
    s["delta"] = s.apply(lambda r: r["accuracy"] -
                         base[(r["dataset"], r["model"])], axis=1)
    fig, axes = plt.subplots(1, 4, figsize=(15, 5), sharey=True)
    for ax, ds in zip(axes, DATASETS):
        d = s[(s.dataset == ds) & (s.technique != "baseline")].pivot(
            index="technique", columns="model", values="delta")
        d = d.loc[TECH_ORDER[1:], MODELS]
        d.index = [SHORT[t] for t in d.index]
        lim = max(5, np.abs(s[s.technique != "baseline"]["delta"]).max())
        sns.heatmap(d, annot=True, fmt="+.1f", cmap="RdBu", center=0, vmin=-lim, vmax=lim,
                    cbar=ds == DATASETS[-1], cbar_kws={"label": "Accuracy change vs baseline (points)"},
                    linewidths=0.5, ax=ax, annot_kws={"size": 8})
        ax.set_title(DS_TITLE[ds])
        ax.set_xlabel("")
    fig.suptitle(
        "Scaling can help (blue) or hurt (red): accuracy change against the unscaled baseline", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig_delta_vs_baseline.png", dpi=200)
    plt.close(fig)
    return s


# ------------------------------------------------------------ statistics --
def friedman(summ, metric="accuracy"):
    """Blocks = 12 (dataset, model) pairs; treatments = 14 settings."""
    piv = summ.pivot_table(
        index=["dataset", "model"], columns="technique", values=metric)[TECH_ORDER]
    stat, p = stats.friedmanchisquare(*[piv[c] for c in piv.columns])
    ranks = piv.rank(axis=1, ascending=False).mean().sort_values()
    k, n = piv.shape[1], piv.shape[0]
    q = 3.354  # Nemenyi q_0.05 for k = 14 (Demsar 2006)
    cd = q * np.sqrt(k * (k + 1) / (6 * n))
    # Wilcoxon signed-rank test of every technique against the baseline
    wil = {}
    for t in TECH_ORDER[1:]:
        diff = piv[t] - piv["baseline"]
        if np.allclose(diff, 0):
            wil[t] = (np.nan, 1.0)
        else:
            w = stats.wilcoxon(piv[t], piv["baseline"], zero_method="zsplit")
            wil[t] = (w.statistic, w.pvalue)
    return {"chi2": stat, "p": p, "ranks": ranks, "cd": cd, "n": n, "k": k, "wilcoxon": wil, "table": piv}


def chart_ranks(fr):
    r = fr["ranks"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    colors = ["#c0392b" if t == "baseline" else "#2b5c8a" for t in r.index]
    ax.barh([SHORT[t] for t in r.index][::-1],
            r.values[::-1], color=colors[::-1])
    for i, v in enumerate(r.values[::-1]):
        ax.text(v + 0.1, i, f"{v:.2f}", va="center", fontsize=9)
    ax.set_xlabel(
        f"Average rank across {fr['n']} dataset-model pairs (1 = best)")
    ax.set_title(
        f"Average rank of each technique (Friedman p = {fr['p']:.3g}, Nemenyi CD = {fr['cd']:.2f})", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig_average_rank.png", dpi=200)
    plt.close(fig)


def chart_model_sensitivity(summ):
    """Spread between best and worst technique per model (how sensitive)."""
    g = summ.groupby(["dataset", "model"])["accuracy"]
    spread = (g.max() - g.min()).unstack("model")[MODELS].loc[DATASETS]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    spread.index = [DS_TITLE[d] for d in spread.index]
    spread.plot(kind="bar", ax=ax, color=[
                "#2b5c8a", "#e07b39", "#8e44ad"], width=0.75)
    ax.set_ylabel("Best - worst accuracy (points)")
    ax.set_title(
        "How sensitive is each model to the choice of scaling technique?", fontsize=10)
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Model", ncols=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_model_sensitivity.png", dpi=200)
    plt.close(fig)
    return spread


# ----------------------------------------------------- extension (RQ2) --
def extension_table():
    parts = [pd.read_csv(p) for p in sorted(
        RES.glob("exp2_extension*_per_fold.csv"))]
    if not parts:
        return None
    ext = pd.concat(parts + [load_main()], ignore_index=True)
    ext = ext[ext.technique != "baseline"]
    t = ext.groupby(["dataset", "model", "mode"])[
        "accuracy"].mean().unstack("mode") * 100
    t = t[["row", "col", "rowcol"]]
    # best mode counts per technique
    tt = ext.groupby(["dataset", "model", "technique", "mode"])[
        "accuracy"].mean().unstack("mode")[["row", "col", "rowcol"]]
    wins = tt.idxmax(axis=1).value_counts()
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=False)
    for ax, ds in zip(axes, DATASETS):
        plot = t.loc[ds].loc[MODELS].copy()
        plot.columns = ["Row only", "Column only", "Row + column"]
        plot.plot(kind="bar", ax=ax, color=[
                  "#e07b39", "#2b5c8a", "#4c9a5f"], width=0.8, legend=False)
        ax.set_title(DS_TITLE[ds], fontsize=10)
        ax.set_ylim(max(0, plot.min().min() - 8),
                    min(100, plot.max().max() + 3))
        ax.tick_params(axis="x", rotation=0)
        ax.set_xlabel("")
    axes[0].set_ylabel("Mean accuracy over 13 techniques (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=3, loc="lower center",
               fontsize=9, frameon=False)
    fig.suptitle(
        "Second research question: scale rows only, columns only, or both?", fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "fig_row_vs_col.png", dpi=200)
    plt.close(fig)
    return t, wins, tt


SYMBOL = {"baseline": "S0", "norm_01": "S1", "norm_m11": "S2", "equilibration": "S3", "geometric_mean": "S4", "arithmetic_mean": "S5", "debuchet_p1": "S6",
          "debuchet_p2": "S7", "ibm_mpsx": "S8", "lp_norm_p1": "S9", "lp_norm_p2": "S10", "debuchet_pinf": "S11", "lp_norm_pinf": "S12", "zscore": "S13"}


def chart_tuned(g, folds):
    """Charts of Experiment 3 drawn like Figures 4-6 of reference [1] of the paper."""
    for col, label, fname, color in [("acc", "Accuracy (%)", "fig_gridsearch_accuracy.png", "#2b5c8a"), ("cpu", "CPU time per fold (s)", "fig_gridsearch_cpu.png", "#e07b39")]:
        d = g.sort_values(col, ascending=(col == "cpu"))
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        ax.bar([SYMBOL[t] for t in d.index], d[col], color=color, width=0.6)
        for i, v in enumerate(d[col]):
            ax.text(i, v, f"{v:.2f}", ha="center",
                    va="bottom", fontsize=7, rotation=90)
        if col == "acc":
            ax.set_ylim(d[col].min() - 1.5, d[col].max() + 1.2)
        else:
            ax.set_ylim(0, d[col].max() * 1.25)
        ax.set_ylabel(label)
        ax.set_title(
            f"WDBC, SVM with grid search: {label.split(' (')[0].lower()} of every technique", fontsize=10)
        fig.tight_layout()
        fig.savefig(FIG / fname, dpi=200)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for t, c, m in [("baseline", "#c0392b", "o"), ("norm_01", "#2b5c8a", "s"),
                    ("norm_m11", "#4c9a5f", "^"), ("equilibration", "#8e44ad", "D")]:
        f = folds[folds.technique == t].sort_values("fold")
        ax.plot(f.fold + 1, f.accuracy * 100, marker=m, color=c, lw=1.2, ms=4,
                label=f"{SYMBOL[t]} {SHORT[t]}")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Fold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(
        "WDBC, SVM with grid search: accuracy in every fold", fontsize=10)
    ax.legend(fontsize=7.5, ncols=2, loc="lower right")
    ax.set_ylim(84, 101)
    fig.tight_layout()
    fig.savefig(FIG / "fig_gridsearch_folds.png", dpi=200)
    plt.close(fig)


def tuned_table():
    p = RES / "tuned_svm_per_fold.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    g = d.groupby("technique").agg(acc=("accuracy", "mean"), acc_std=("accuracy", "std"),
                                   f1=("f1_test", "mean"), cpu=("cpu_time", "mean"))
    g[["acc", "acc_std", "f1"]] *= 100
    g = g.loc[TECH_ORDER]
    chart_tuned(g, d)
    return g


def fill_workbook(summ, infos, best):
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
    # the empty course template (kept next to the code)
    src = Path(__file__).parent / "Model_Results_template.xlsx"
    dst = RES / "Model Results.xlsx"
    shutil.copy(src, dst)
    wb = openpyxl.load_workbook(dst)
    thin = Side(style="thin", color="999999")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)

    def put(ws, cell, val, bold=False, fill=None):
        c = ws[cell]
        c.value = val
        c.alignment = center
        c.border = border
        if bold:
            c.font = Font(bold=True)
        if fill:
            c.fill = PatternFill("solid", fgColor=fill)

    # --- Dataset Characteristics
    ws = wb["Dataset Characteristics"]
    for j, ds in enumerate(DATASETS):
        col = openpyxl.utils.get_column_letter(3 + j)
        i = infos[ds]
        counts = " / ".join(f"{n} {c}" for n,
                            c in zip(i["class_names"], i["class_counts"]))
        put(ws, f"{col}2", f"Dataset {j+1}: {DS_TITLE[ds]}", bold=True)
        put(ws, f"{col}3", f"{i['field']}")
        put(ws, f"{col}4", i["samples"])
        put(ws, f"{col}5", i["features"])
        put(ws, f"{col}6", f"{i['classes']} ({counts})")
        put(ws, f"{col}7", f"{i['missing_pct']}%")
        put(ws, f"{col}8", f"{i.get('invalid_pct', 0)}%")
        put(ws, f"{col}9", f"minority class = {i['minority_pct']}%")
        put(ws, f"{col}10", i["duplicates_removed"])
        ws.column_dimensions[col].width = 30
    ws.column_dimensions["B"].width = 20

    # --- Scaling techniques description
    ws = wb["Scaling Techniques Description"]
    desc = {
        "norm_01": "a' = (a - min_k)/(max_k - min_k) per feature k (MinMax to [0, 1])",
        "norm_m11": "a' = 2(a - min_k)/(max_k - min_k) - 1 per feature k (to [-1, 1])",
        "equilibration": "r_i = 1/max_j|a_ij| ; s_j = 1/max_i|a^R_ij|  (all entries in [-1, 1])",
        "arithmetic_mean": "r_i = n_i / sum_j|a_ij| ; s_j = m_j / sum_i|a^R_ij|",
        "geometric_mean": "r_i = (max_j|a_ij| * min_j|a_ij|)^(-1/2) ; same rule on columns of A^R",
        "debuchet_p1": "r_i = (sum 1/|a_ij| / sum |a_ij|)^(1/2) ; same rule on columns of A^R",
        "debuchet_p2": "r_i = (sum 1/a_ij^2 / sum a_ij^2)^(1/4) ; same rule on columns of A^R",
        "debuchet_pinf": "Similar to the Geometric Mean (min max |log(a_ij r_i s_j)|)",
        "ibm_mpsx": "Geometric mean up to 4 passes (until variance of non-zeros < eps = 10), then Equilibration",
        "lp_norm_p1": "r_i = 1/median_j|a_ij| ; s_j = 1/median_i|a^R_ij|",
        "lp_norm_p2": "r_i = 1/(prod_j|a_ij|)^(1/n_i) ; s_j = 1/(prod_i|a^R_ij|)^(1/m_j)",
        "lp_norm_pinf": "Similar to the Geometric Mean",
        "zscore": "z = (a - mean_k)/std_k per feature k (StandardScaler)",
    }
    for r, t in enumerate(TECH_ORDER[1:], start=3):
        put(ws, f"C{r}", desc[t])
        ws[f"C{r}"].alignment = Alignment(wrap_text=True, vertical="center")
    ws.column_dimensions["C"].width = 80

    # --- Classification models
    ws = wb["Classification Models"]
    mdesc = [
        ("SVM (RBF kernel)", "Support Vector Machine: finds the maximum-margin boundary; RBF kernel, C = 1, gamma = 'scale'. Distance/kernel based."),
        ("KNN", "k-Nearest Neighbours: majority vote of the k = 5 closest training samples (Euclidean distance). Purely distance based."),
        ("XGBoost", "Extreme Gradient Boosting: 200 boosted decision trees, max depth 4, learning rate 0.1. Tree based (split thresholds)."),
    ]
    for r, (m, d) in enumerate(mdesc, start=3):
        put(ws, f"B{r}", m, bold=True)
        put(ws, f"C{r}", d)
        ws[f"C{r}"].alignment = Alignment(wrap_text=True, vertical="center")
        ws.row_dimensions[r].height = 32
    ws.column_dimensions["B"].width = 20
    ws.column_dimensions["C"].width = 90
    # template has room for 4 models; we use 3
    ws.delete_rows(3 + len(mdesc), ws.max_row)

    # --- Classification performance results (one block per dataset)
    ws = wb["Classification Perf. Results"]
    # the template has blocks for 2 datasets (rows 2 and 56); we rebuild the sheet
    for rng in list(ws.merged_cells.ranges):
        ws.unmerge_cells(str(rng))
    ws.delete_rows(1, ws.max_row)
    headers = ["Model", "Technique", "Accuracy (Mean ± std)", "Precision (Mean ± std)", "Recall (Mean ± std)",
               "Train F1 Score (Mean ± std)", "Test F1 Score (Mean ± std)", "ROC_AUC (Mean ± std)", "Overfit Gap (%)", "CPU Time (s)"]
    row = 2
    for j, ds in enumerate(DATASETS):
        ws.merge_cells(start_row=row, start_column=2,
                       end_row=row + 2, end_column=11)
        put(ws, f"B{row}",
            f"Dataset {j+1}: {DS_TITLE[ds]}", bold=True, fill="D9E1F2")
        row += 3
        for k, h in enumerate(headers):
            put(ws, f"{openpyxl.utils.get_column_letter(2+k)}{row}",
                h, bold=True, fill="F2F2F2")
        row += 1
        for m in MODELS:
            sub = summ[(summ.dataset == ds) & (summ.model == m)
                       ].set_index("technique").loc[TECH_ORDER]
            best_t = sub["accuracy"].idxmax()
            start = row
            for t, r in sub.iterrows():
                f = "E2EFDA" if t == best_t else None
                put(ws, f"B{row}", m, bold=True)
                put(ws, f"C{row}", TECHNIQUES[t], fill=f)
                vals = [
                    f"{r.accuracy:.2f} ± {r.accuracy_std:.2f}", f"{r.precision:.2f} ± {r.precision_std:.2f}",
                    f"{r.recall:.2f} ± {r.recall_std:.2f}", f"{r.f1_train:.2f} ± {r.f1_train_std:.2f}",
                    f"{r.f1_test:.2f} ± {r.f1_test_std:.2f}", f"{r.roc_auc:.2f} ± {r.roc_auc_std:.2f}",
                    round(r.overfit_gap, 2), round(r.cpu_time, 4)]
                for k, v in enumerate(vals):
                    put(ws, f"{openpyxl.utils.get_column_letter(4+k)}{row}", v, fill=f)
                row += 1
            ws.merge_cells(start_row=start, start_column=2,
                           end_row=row - 1, end_column=2)
        row += 2
    for k, w in enumerate([3, 12, 24] + [22] * 6 + [14, 12]):
        ws.column_dimensions[openpyxl.utils.get_column_letter(1 + k)].width = w

    # --- Best technique per model
    ws = wb["Best Technique Per Model"]
    for rng in list(ws.merged_cells.ranges):
        ws.unmerge_cells(str(rng))
    ws.delete_rows(1, ws.max_row)
    hdr = ["Dataset", "Model", "Baseline Accuracy (%)", "Baseline F1-Score (%)", "Best Scaling Techniques",
           "Technique Accuracy (%)", "Technique F1-Score (%)", "Δ Accuracy (%)", "Δ F1-Score (%)", "Error Reduction (%)"]
    for k, h in enumerate(hdr):
        put(ws, f"{openpyxl.utils.get_column_letter(2+k)}2",
            h, bold=True, fill="F2F2F2")
    row = 3
    for ds in DATASETS:
        start = row
        for m in MODELS:
            b = best[(best.dataset == ds) & (best.model == m)].iloc[0]
            vals = [DS_TITLE[ds], m, round(b.base_acc, 2), round(b.base_f1, 2), b.best_names,
                    round(b.best_acc, 2), round(b.best_f1, 2), round(
                        b.d_acc, 2), round(b.d_f1, 2),
                    round(b.err_red, 2)]
            for k, v in enumerate(vals):
                put(ws, f"{openpyxl.utils.get_column_letter(2+k)}{row}", v)
            row += 1
        ws.merge_cells(start_row=start, start_column=2,
                       end_row=row - 1, end_column=2)
    for k, w in enumerate([3, 22, 12, 14, 14, 34, 14, 14, 12, 12, 14]):
        ws.column_dimensions[openpyxl.utils.get_column_letter(1 + k)].width = w
    wb.save(dst)
    return dst


def best_per_model(summ):
    rows = []
    for ds in DATASETS:
        for m in MODELS:
            sub = summ[(summ.dataset == ds) & (
                summ.model == m)].set_index("technique")
            base = sub.loc["baseline"]
            scaled = sub.drop(index="baseline")
            top = scaled["accuracy"].max()
            ties = scaled[np.isclose(scaled["accuracy"], top, atol=1e-9)]
            t = ties["f1_test"].idxmax()
            names = ", ".join(TECHNIQUES[x] for x in ties.index)
            err_b, err_t = 100 - base.accuracy, 100 - top
            rows.append({"dataset": ds, "model": m, "base_acc": base.accuracy, "base_f1": base.f1_test, "best": t, "best_names": names, "best_acc": top,
                        "best_f1": sub.loc[t, "f1_test"], "d_acc": top - base.accuracy, "d_f1": sub.loc[t, "f1_test"] - base.f1_test, "err_red": 100 * (err_b - err_t) / err_b if err_b > 0 else 0.0, "worst": scaled["accuracy"].idxmin(), "worst_acc": scaled["accuracy"].min()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    infos = json.loads((RES / "dataset_info.json").read_text())
    main = load_main()
    summ = summarise(main)
    summ.to_csv(RES / "summary_main.csv", index=False)
    best = best_per_model(summ)
    best.to_csv(RES / "best_per_model.csv", index=False)
    chart_target_distribution(infos)
    chart_heatmaps(summ)
    chart_heatmaps_combined(summ)
    chart_delta(summ)
    fr = friedman(summ)
    chart_ranks(fr)
    spread = chart_model_sensitivity(summ)
    fr_f1 = friedman(summ, "f1_test")
    # the same test on the two scale-sensitive models only (SVM and KNN)
    fr_sk = friedman(summ[summ.model.isin(["SVM", "KNN"])])
    ext = extension_table()
    tuned = tuned_table()
    out = {
        "friedman_acc": {"chi2": fr["chi2"], "p": fr["p"], "cd": fr["cd"], "ranks": fr["ranks"].round(2).to_dict()},
        "friedman_f1": {"chi2": fr_f1["chi2"], "p": fr_f1["p"], "ranks": fr_f1["ranks"].round(2).to_dict()},
        "friedman_svm_knn": {"chi2": fr_sk["chi2"], "p": fr_sk["p"], "ranks": fr_sk["ranks"].round(2).to_dict(), "wilcoxon_vs_baseline": {t: float(p) for t, (w, p) in fr_sk["wilcoxon"].items()}},
        "wilcoxon_vs_baseline": {t: {"W": (None if np.isnan(w) else float(w)), "p": float(p)} for t, (w, p) in fr["wilcoxon"].items()},
        "sensitivity": spread.round(2).to_dict(),
    }
    delta = summ[summ.technique != "baseline"].merge(
        summ[summ.technique == "baseline"][["dataset", "model", "accuracy"]],
        on=["dataset", "model"], suffixes=("", "_base"))
    # |change| < 0.01 point = unchanged
    dd = delta.accuracy - delta.accuracy_base
    out["effect_counts"] = {"cases": int(len(dd)), "improved": int((dd >= 0.01).sum()),
                            "unchanged": int((dd.abs() < 0.01).sum()), "worse": int((dd <= -0.01).sum())}
    out["mean_change_by_dataset"] = delta.assign(d=dd).groupby("dataset")[
        "d"].mean().round(2).to_dict()
    if ext is not None:
        t, wins, tt = ext
        t.round(2).to_csv(RES / "extension_mode_means.csv")
        tt.mul(100).round(2).to_csv(RES / "extension_by_technique.csv")
        out["extension_wins"] = wins.to_dict()
        fx = stats.friedmanchisquare(tt["row"], tt["col"], tt["rowcol"])
        out["extension_tests"] = {
            "mean": tt.mean().mul(100).round(2).to_dict(), "n_cases": int(len(tt)),
            "friedman_chi2": float(fx.statistic), "friedman_p": float(fx.pvalue),
            "wilcoxon_col_vs_rowcol_p": float(stats.wilcoxon(tt["col"], tt["rowcol"]).pvalue),
            "wilcoxon_row_vs_col_p": float(stats.wilcoxon(tt["row"], tt["col"]).pvalue),
            "wilcoxon_row_vs_rowcol_p": float(stats.wilcoxon(tt["row"], tt["rowcol"]).pvalue)}
    if tuned is not None:
        tuned.round(3).to_csv(RES / "tuned_svm_summary.csv")
    (RES / "stats.json").write_text(json.dumps(out, indent=2, default=float))
    # the Excel workbook is optional: it needs the empty template next to this file
    if (Path(__file__).parent / "Model_Results_template.xlsx").exists():
        print(fill_workbook(summ, infos, best))
    print(best.round(2).to_string())
    print(json.dumps(out, indent=1, default=float)[:3000])
