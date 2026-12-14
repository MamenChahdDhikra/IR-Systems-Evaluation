# -*- coding: utf-8 -*-
"""
ÉVALUATION de tous les modèles (Lab 5, Task 1).

Entrées : results/rankings/<modèle>.csv (qid, rank, doc_id, score) et data/MED.REL
Sorties : results/metrics/*.csv, results/metrics/tables.md, results/figures/*.png

    python evaluate.py                       (P/R/F1 à 20 documents, DCG log2(i))
    python evaluate.py --cutoff 10
    python evaluate.py --dcg log2_i_plus_1

Tout fichier CSV ajouté dans results/rankings/ (ex. LTR.csv) est évalué automatiquement.
Pour l'interface : from evaluate import load_rankings, load_qrels, evaluate_all
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import metrics_part1 as m1
import metrics_part2 as m2

BASE = Path(__file__).resolve().parent
RANKINGS = BASE / "results" / "rankings"
METRICS = BASE / "results" / "metrics"
FIGURES = BASE / "results" / "figures"

N_DOCS = 1033
CUTOFF = 20                       # ensemble retrouvé pour Précision / Rappel / F1
GAIN_QUERIES = range(1, 11)       # I1 à I10 (Lab 5)
BASELINE = "VSM"

MODEL_ORDER = ["VSM", "LSI", "BIR_Classic_NoLearning", "BIR_Classic_Learning",
               "BIR_Extended_NoLearning", "BIR_Extended_Learning", "BM25",
               "LM_MLE", "LM_Laplace", "LM_JelinekMercer", "LM_Dirichlet","LTR"]
# Modèles dont les poids sont appris avec les jugements utilisés pour évaluer
USES_QRELS = {"BIR_Classic_Learning", "BIR_Extended_Learning"}


def load_qrels(path=BASE / "data" / "MED.REL"):
    """{qid: set(doc_id)} à partir de MED.REL (lignes : qid 0 docid 1)."""
    qrels = {}
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if len(p) >= 4 and int(p[3]) > 0:
            qrels.setdefault(int(p[0]), set()).add(int(p[2]))
    return qrels


def load_rankings(folder=RANKINGS, qrels=None):
    """{modèle: {qid: [doc_id, ...]}} dans l'ordre de la colonne rank, avec contrôles."""
    qrels = qrels or load_qrels()
    files = {f.stem: f for f in Path(folder).glob("*.csv")}
    missing = [m for m in MODEL_ORDER if m not in files]
    if missing:
        raise FileNotFoundError(f"Classements manquants : {missing}")
    names = MODEL_ORDER + sorted(set(files) - set(MODEL_ORDER))
    out = {}
    for name in names:
        df = pd.read_csv(files[name]).sort_values(["qid", "rank"])
        runs = {int(q): g["doc_id"].astype(int).tolist() for q, g in df.groupby("qid")}
        if set(runs) != set(qrels):
            raise ValueError(f"{name} : requêtes différentes de celles de MED.REL")
        for q, docs in runs.items():
            if len(docs) != len(set(docs)):
                raise ValueError(f"{name}, requête {q} : document en double")
            # les 11 modèles du lab classent toute la collection
            if name in MODEL_ORDER and len(docs) != N_DOCS:
                raise ValueError(f"{name}, requête {q} : {len(docs)} documents au lieu de {N_DOCS}")
        out[name] = runs
    return out


def evaluate_query(ranked, relevant, cutoff=CUTOFF, dcg=m2.DEFAULT_DCG):
    p, r, f1 = m1.precision_recall_f1(ranked, relevant, cutoff)
    return {
        "Precision": p, "Recall": r, "F1": f1,
        "AP": m1.average_precision(ranked, relevant),
        "AP_interp": m1.interpolated_average_precision(ranked, relevant),
        "P@5": m2.precision_at_k(ranked, relevant, 5),
        "P@10": m2.precision_at_k(ranked, relevant, 10),
        "R-Precision": m2.r_precision(ranked, relevant),
        "RR": m2.reciprocal_rank(ranked, relevant),
        "DCG@20": m2.dcg_at_k(ranked, relevant, 20, dcg),
        "nDCG@20": m2.ndcg_at_k(ranked, relevant, 20, dcg),
    }


def evaluate_all(rankings, qrels, cutoff=CUTOFF, dcg=m2.DEFAULT_DCG):
    """Renvoie (per_query, summary). summary = moyennes sur les requêtes."""
    rows = [{"model": m, "qid": q, **evaluate_query(runs[q], qrels[q], cutoff, dcg)}
            for m, runs in rankings.items() for q in sorted(runs)]
    per_query = pd.DataFrame(rows)
    summary = (per_query.drop(columns="qid").groupby("model", sort=False).mean()
               .rename(columns={"AP": "MAP", "AP_interp": "MAP_interp", "RR": "MRR"}))
    return per_query, summary


def mean_curves(rankings, qrels):
    """Courbes moyennes sur les requêtes.
    brute        : moyenne de P(i) et de R(i) à chaque rang i
    interpolée   : moyenne de P_interp à chacun des 11 niveaux de rappel
    Renvoie aussi les valeurs interpolées par requête."""
    raw, interp, per_q = [], [], []
    for name, runs in rankings.items():
        qs = sorted(runs)
        n = min(len(runs[q]) for q in qs)
        pr = [m1.pr_curve(runs[q][:n], qrels[q]) for q in qs]
        P = np.mean([p for p, _ in pr], axis=0)
        R = np.mean([r for _, r in pr], axis=0)
        raw += [{"model": name, "rank": i + 1, "recall": R[i], "precision": P[i]} for i in range(n)]
        I = np.array([m1.interpolated_pr(runs[q], qrels[q]) for q in qs])
        interp += [{"model": name, "recall": lv, "precision": v}
                   for lv, v in zip(m1.RECALL_LEVELS, I.mean(axis=0))]
        per_q += [{"model": name, "qid": q, "recall": lv, "precision": v}
                  for q, row in zip(qs, I) for lv, v in zip(m1.RECALL_LEVELS, row)]
    return pd.DataFrame(raw), pd.DataFrame(interp), pd.DataFrame(per_q)


def gain_tables(per_query):
    """Gain (%) sur le nDCG@20 moyen des requêtes I1 à I10.
    matrix.loc[A, B] = gain du modèle A par rapport à la référence B."""
    ndcg = (per_query[per_query.qid.isin(GAIN_QUERIES)]
            .pivot(index="qid", columns="model", values="nDCG@20"))
    ndcg = ndcg[list(per_query.model.unique())]
    mean = ndcg.mean()
    matrix = pd.DataFrame({b: {a: m2.gain_percent(mean[a], mean[b]) for a in mean.index}
                           for b in mean.index})
    vs_base = pd.DataFrame({"mean_nDCG@20_Q1_Q10": mean,
                            f"Gain_vs_{BASELINE}_%": matrix[BASELINE]})
    return ndcg, matrix, vs_base.sort_values("mean_nDCG@20_Q1_Q10", ascending=False)


def md_table(df, digits=4):
    head = [df.index.name or "model"] + list(df.columns)
    lines = ["| " + " | ".join(map(str, head)) + " |", "|" + "---|" * len(head)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [f"{v:.{digits}f}" for v in row]) + " |")
    return "\n".join(lines)


def plot_curves(data, title, path, markers=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 6.5))
    colors = plt.get_cmap("tab20").colors
    order = [0, 2, 4, 6, 8, 10, 12, 16, 18, 14, 1, 3, 5, 7]
    styles = ["-", "--", "-.", ":"]
    for i, (name, g) in enumerate(data.groupby("model", sort=False)):
        ax.plot(g.recall, g.precision, label=name, color=colors[order[i % len(order)]],
                linestyle=styles[i % 4], marker="o" if markers else None, markersize=3.5)
    ax.set(title=title, xlabel="Rappel", ylabel="Précision", xlim=(0, 1.01), ylim=(0, 1.03))
    ax.grid(alpha=.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, .5), fontsize=9)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_figures(rankings, qrels, raw, interp, per_q):
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_curves(raw, "Courbes Précision-Rappel (moyenne sur 30 requêtes)",
                FIGURES / "pr_curve_mean.png")
    plot_curves(interp, "Courbes Précision-Rappel interpolées (moyenne sur 30 requêtes)",
                FIGURES / "pr_curve_interpolated_mean.png", markers=True)
    q1 = []
    for name, runs in rankings.items():
        r, p = m1.pr_points(runs[1], qrels[1])     # un point par document pertinent
        q1.append(pd.DataFrame({"model": name, "recall": r, "precision": p}))
    plot_curves(pd.concat(q1), "Courbes Précision-Rappel - requête 1", FIGURES / "pr_curve_q1.png",
                markers=True)
    plot_curves(per_q[per_q.qid == 1], "Courbes interpolées - requête 1",
                FIGURES / "pr_curve_interpolated_q1.png", markers=True)


def main():
    ap = argparse.ArgumentParser(description="Évaluation des modèles de RI sur MEDLINE")
    ap.add_argument("--cutoff", type=int, default=CUTOFF, help="k pour Précision/Rappel/F1")
    ap.add_argument("--dcg", choices=m2.DCG_FORMULAS, default=m2.DEFAULT_DCG)
    args = ap.parse_args()
    if args.cutoff < 1:
        ap.error("--cutoff doit être >= 1")

    qrels = load_qrels()
    rankings = load_rankings(qrels=qrels)
    per_query, summary = evaluate_all(rankings, qrels, args.cutoff, args.dcg)
    raw, interp, per_q = mean_curves(rankings, qrels)
    ndcg, matrix, vs_base = gain_tables(per_query)

    METRICS.mkdir(parents=True, exist_ok=True)
    save = lambda df, name, **kw: df.to_csv(METRICS / name, float_format="%.6f", **kw)
    save(per_query, "per_query.csv", index=False)
    save(summary, "summary.csv")
    save(raw, "pr_curves_mean.csv", index=False)
    save(interp, "pr_interpolated_mean.csv", index=False)
    save(per_q, "pr_interpolated_per_query.csv", index=False)
    save(ndcg, "ndcg20_Q1_Q10.csv")
    save(matrix, "gain_matrix_Q1_Q10.csv", index_label="model \\ reference")
    save(vs_base, "gain_vs_baseline_Q1_Q10.csv")

    part1 = summary[["Precision", "Recall", "F1", "MAP", "MAP_interp"]]
    part2 = summary[["P@5", "P@10", "R-Precision", "MRR", "DCG@20", "nDCG@20"]]
    ranking = summary[["MAP", "nDCG@20"]].sort_values("MAP", ascending=False)
    it = interp.pivot(index="model", columns="recall", values="precision").loc[list(rankings)]
    it.columns = [f"{c:.1f}" for c in it.columns]
    q1 = per_query[per_query.qid == 1].drop(columns="qid").set_index("model")
    notes = (f"Précision / Rappel / F1 : {args.cutoff} premiers documents. DCG : {args.dcg}. "
             f"Modèles utilisant MED.REL pour leurs poids : {', '.join(sorted(USES_QRELS))}.")
    sections = [
        ("Partie 1 (moyennes sur 30 requêtes)", md_table(part1)),
        ("Partie 2 (moyennes sur 30 requêtes)", md_table(part2)),
        ("Classement des modèles par MAP", md_table(ranking)),
        ("Précision interpolée aux 11 niveaux de rappel", md_table(it, 3)),
        ("Requête 1", md_table(q1)),
        (f"Gain (%) nDCG@20, requêtes I1-I10, référence {BASELINE}", md_table(vs_base)),
        ("Gain (%) entre tous les modèles (ligne par rapport à colonne)", md_table(matrix, 2)),
    ]
    (METRICS / "tables.md").write_text(
        notes + "\n\n" + "\n\n".join(f"## {t}\n\n{b}" for t, b in sections) + "\n", encoding="utf-8")
    make_figures(rankings, qrels, raw, interp, per_q)

    pd.set_option("display.width", 200)
    print(notes, part1.round(4), part2.round(4), vs_base.round(4), sep="\n\n")
    print(f"\nRésultats : {METRICS}\nFigures   : {FIGURES}")


if __name__ == "__main__":
    main()
