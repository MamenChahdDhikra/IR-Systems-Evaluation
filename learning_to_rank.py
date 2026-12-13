# -*- coding: utf-8 -*-
"""LAB 5 - Bonus : Pointwise Learning to Rank (régression logistique).

À placer à la racine de IR-Systems-Evaluation, à côté de evaluate.py.
Exécution : python learning_to_rank.py
Les modèles et métriques existants sont réutilisés sans les modifier.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

BASE = Path(__file__).resolve().parent
RANKINGS = BASE / "results" / "rankings"
OUTPUT = BASE / "results" / "ltr"
N_DOCS = 1033
N_QUERIES = 30
N_FOLDS = 5
SEED = 42

# Les deux modèles BIR avec pertinence utilisent les qrels de la requête
# évaluée : ils sont exclus des features pour éviter une fuite de données.
FEATURE_MODELS = [
    "VSM", "LSI", "BIR_Classic_NoLearning", "BIR_Extended_NoLearning",
    "BM25", "LM_MLE", "LM_Laplace", "LM_JelinekMercer", "LM_Dirichlet",
]
ORACLE_MODELS = {"BIR_Classic_Learning", "BIR_Extended_Learning"}


def load_model_scores(name, folder, query_ids, doc_ids):
    """Lit un classement existant et vérifie tous les couples (q, d)."""
    path = Path(folder) / f"{name}.csv"
    df = pd.read_csv(path, dtype={"qid": int, "rank": int,
                                 "doc_id": int, "score": float})
    required = {"qid", "rank", "doc_id", "score"}
    if not required.issubset(df.columns):
        raise ValueError(f"Colonnes manquantes : {path}")
    if df.duplicated(["qid", "doc_id"]).any():
        raise ValueError(f"Couples requête-document dupliqués : {path}")
    expected = pd.MultiIndex.from_product([query_ids, doc_ids],
                                          names=["qid", "doc_id"])
    scores = df.set_index(["qid", "doc_id"])["score"].sort_index()
    if not scores.index.equals(expected):
        raise ValueError(f"Couverture requête-document incorrecte : {path}")
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError(f"Scores non finis : {path}")
    # Les rangs d'origine sont conservés pour comparer les modèles classiques.
    ordered = df.sort_values(["qid", "rank"])
    runs = {}
    for qid, group in ordered.groupby("qid"):
        if group["rank"].tolist() != list(range(1, len(doc_ids) + 1)):
            raise ValueError(f"Rangs invalides : {path}, Q{qid}")
        runs[int(qid)] = group["doc_id"].tolist()
    return scores.rename(name), runs


def build_dataset(folder, qrels, model_order, n_docs=N_DOCS,
                  n_queries=N_QUERIES):
    """Construit une ligne par couple (qid, doc_id), sans utiliser le rang
    comme feature (les égalités de scores restent des égalités).
    """
    query_ids = sorted(qrels)
    doc_ids = list(range(1, n_docs + 1))
    if query_ids != list(range(1, n_queries + 1)):
        raise ValueError("Identifiants de requêtes inattendus dans MED.REL")
    if any(not set(relevant).issubset(doc_ids) for relevant in qrels.values()):
        raise ValueError("MED.REL contient un identifiant de document inconnu")
    if not set(FEATURE_MODELS + list(ORACLE_MODELS)).issubset(model_order):
        raise ValueError("La liste des modèles du projet est incomplète")

    columns, baselines = {}, {}
    for name in model_order:
        scores, baselines[name] = load_model_scores(name, folder, query_ids, doc_ids)
        if name in FEATURE_MODELS:
            columns[name] = scores

    data = pd.DataFrame(columns)[FEATURE_MODELS].reset_index()
    # Normalisation min-max par requête : les scores BM25, cosinus et log-LM
    # n'ont pas la même échelle. Aucun label n'intervient dans cette étape.
    # Si tous les scores d'un modèle sont identiques, la feature vaut 0.
    groups = data.groupby("qid")[FEATURE_MODELS]
    low, high = groups.transform("min"), groups.transform("max")
    width = (high - low).replace(0, np.nan)
    data[FEATURE_MODELS] = ((data[FEATURE_MODELS] - low) / width).fillna(0.0)

    # MED.REL fournit la classe cible : pertinent (1), sinon (0).
    data["label"] = [int(d in qrels[q])
                     for q, d in zip(data["qid"], data["doc_id"])]
    return data, baselines


def cross_validate_ltr(data, n_splits=N_FOLDS):
    """Prédit chaque requête uniquement avec un modèle qui ne l'a jamais vue.
    Retourne les scores out-of-fold et les informations de validation.
    """
    X = data[FEATURE_MODELS].to_numpy(dtype=float)
    y = data["label"].to_numpy(dtype=int)
    groups = data["qid"].to_numpy()
    if not np.isfinite(X).all() or not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Features ou labels invalides")
    probabilities = np.full(len(data), np.nan)
    fold_ids = np.zeros(len(data), dtype=int)
    fold_rows, weights = [], []
    splitter = GroupKFold(n_splits=n_splits)

    for fold, (train, test) in enumerate(splitter.split(X, y, groups), 1):
        train_queries = sorted(set(groups[train]))
        test_queries = sorted(set(groups[test]))
        if set(train_queries) & set(test_queries):
            raise RuntimeError("Fuite de données entre train et test")
        if np.unique(y[train]).size != 2:
            raise ValueError(f"Fold {fold} : deux classes nécessaires")
        # Les documents pertinents sont minoritaires : équilibrage des classes.
        model = LogisticRegression(C=1.0, class_weight="balanced",
                                   solver="lbfgs", max_iter=2000,
                                   tol=1e-9, random_state=SEED)
        model.fit(X[train], y[train])
        # La probabilité estimée de la classe 1 devient le score LTR.
        probabilities[test] = model.predict_proba(X[test])[:, 1]
        if np.any(fold_ids[test]):
            raise RuntimeError("Un couple a déjà été évalué")
        fold_ids[test] = fold
        fold_rows.append({"fold": fold, "train_queries": " ".join(map(str, train_queries)),
                          "test_queries": " ".join(map(str, test_queries)),
                          "train_pairs": len(train), "test_pairs": len(test)})
        weights.append({"fold": fold, "intercept": model.intercept_[0],
                        **dict(zip(FEATURE_MODELS, model.coef_[0]))})

    if not np.isfinite(probabilities).all() or np.any(fold_ids == 0):
        raise RuntimeError("Certains couples n'ont pas été évalués")
    predictions = data.copy()
    predictions["fold"] = fold_ids
    predictions["score"] = probabilities
    return predictions, pd.DataFrame(fold_rows), pd.DataFrame(weights)


def make_ranking(predictions):
    """Classe les documents par score décroissant, puis doc_id en cas d'égalité."""
    ranking = predictions[["qid", "doc_id", "score"]].sort_values(
        ["qid", "score", "doc_id"], ascending=[True, False, True])
    ranking.insert(1, "rank", ranking.groupby("qid").cumcount() + 1)
    return ranking.reset_index(drop=True)[["qid", "rank", "doc_id", "score"]]


def main():
    # Import des fonctions d'évaluation déjà écrites par le groupe.
    from evaluate import (MODEL_ORDER, load_qrels, evaluate_all,
                          mean_curves, gain_tables)

    qrels = load_qrels(BASE / "data" / "MED.REL")
    data, rankings = build_dataset(RANKINGS, qrels, MODEL_ORDER)
    print(f"Dataset : {len(data)} couples, {int(data.label.sum())} pertinents.")
    predictions, folds, weights = cross_validate_ltr(data)
    ranking = make_ranking(predictions)
    rankings["LTR"] = {int(q): g["doc_id"].tolist()
                       for q, g in ranking.groupby("qid")}

    # Même protocole et mêmes fonctions que les 11 modèles du groupe.
    per_query, summary = evaluate_all(rankings, qrels)
    raw, interp, per_q = mean_curves(rankings, qrels)
    _, gain_matrix, gain_vs_vsm = gain_tables(per_query)
    # Identifier les deux modèles bénéficiant des qrels de test, afin de ne
    # pas les présenter comme des baselines strictement comparables au LTR.
    summary["uses_test_qrels"] = summary.index.isin(ORACLE_MODELS)
    summary = summary.sort_values("MAP", ascending=False)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    # Seul LTR.csv est ajouté au dossier commun des classements.
    # Les autres fichiers sont séparés dans results/ltr/.
    ranking.to_csv(RANKINGS / "LTR.csv", index=False, float_format="%.17g")
    predictions.to_csv(OUTPUT / "features.csv", index=False, float_format="%.10g")
    folds.to_csv(OUTPUT / "folds.csv", index=False)
    weights.to_csv(OUTPUT / "coefficients.csv", index=False)
    per_query.to_csv(OUTPUT / "per_query.csv", index=False)
    summary.to_csv(OUTPUT / "summary.csv", float_format="%.6f")
    raw[raw.model == "LTR"].to_csv(OUTPUT / "pr_curve.csv", index=False)
    interp[interp.model == "LTR"].to_csv(OUTPUT / "pr_interpolated.csv", index=False)
    per_q[per_q.model == "LTR"].to_csv(OUTPUT / "pr_interpolated_per_query.csv", index=False)
    gain_matrix.to_csv(OUTPUT / "gain_matrix_Q1_Q10.csv")
    gain_vs_vsm.to_csv(OUTPUT / "gain_vs_VSM_Q1_Q10.csv")

    print("\nComparaison des 12 modèles (mêmes métriques et requêtes) :")
    print(summary[["MAP", "nDCG@20", "P@5", "P@10", "uses_test_qrels"]]
          .round(4).to_string())
    print("\nBIR avec pertinence : utilisent les qrels de test.")
    print("LTR : chaque score est issu d'un fold de test indépendant.")
    print(f"\nClassement : {RANKINGS / 'LTR.csv'}\nRésultats : {OUTPUT}")


if __name__ == "__main__":
    main()
