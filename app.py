import os
import json

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "output")
RES_DIR = os.path.join(BASE, "results")
DATA_DIR = os.path.join(BASE, "data")

# Model names: keep IDENTICAL to the ones written in the CSV files
MODELS = [
    "VSM", "LSI",
    "BIR_Classic_NoLearning", "BIR_Classic_Learning",
    "BIR_Extended_NoLearning", "BIR_Extended_Learning",
    "BM25", "LM_MLE", "LM_Laplace", "LM_JelinekMercer", "LM_Dirichlet",
    "LTR",  # optional (bonus)
]

st.set_page_config(page_title="RI models evaluation", layout="wide")

# Move the content (and the title) higher by reducing the default top padding
st.markdown(
    """
    <style>
    .block-container { padding-top: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# Loading (cached: each file is read only once)
@st.cache_data
def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_csv(name):
    path = os.path.join(RES_DIR, name)
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


@st.cache_data
def load_doc_texts():
    """Document texts from MED.ALL (optional, to display a document)."""
    path = os.path.join(DATA_DIR, "MED.ALL")
    if not os.path.exists(path):
        return {}
    docs, cur, buf, in_w = {}, None, [], False
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith(".I"):
                if cur is not None:
                    docs[cur] = " ".join(buf).strip()
                cur, buf, in_w = int(line.split()[1]), [], False
            elif line.startswith(".W"):
                in_w = True
            elif line.startswith("."):
                in_w = False
            elif in_w:
                buf.append(line.strip())
    if cur is not None:
        docs[cur] = " ".join(buf).strip()
    return docs


@st.cache_data
def load_ranking(model_name):
    """Ranking file of ONE model: results/rankings/<model>.csv"""
    path = os.path.join(RES_DIR, "rankings", model_name + ".csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def not_ready(what):
    st.info(f"Results not ready yet: `{what}` not found in `results/`.")


# Data
queries = load_json(os.path.join(OUT_DIR, "queries_preprocessed.json")) or {}
qrels = load_json(os.path.join(OUT_DIR, "qrels.json")) or {}

m_query = load_csv("metrics/per_query.csv")
m_mean = load_csv("metrics/summary.csv")
gain = load_csv("metrics/gain_vs_baseline_Q1_Q10.csv")
gain_matrix = load_csv("metrics/gain_matrix_Q1_Q10.csv")
pr_mean = load_csv("metrics/pr_curves_mean.csv")
pr_i_mean = load_csv("metrics/pr_interpolated_mean.csv")
pr_i_query = load_csv("metrics/pr_interpolated_per_query.csv")
# first column of these two files has no usable name: call it "model"
if gain is not None:
    gain = gain.rename(columns={gain.columns[0]: "model"})
if gain_matrix is not None:
    gain_matrix = gain_matrix.rename(columns={gain_matrix.columns[0]: "model"})


ltr_sum = load_csv("ltr/summary.csv")             # 12 models + column uses_test_qrels
ltr_coef = load_csv("ltr/coefficients.csv")       # logistic regression weights per fold
ltr_folds = load_csv("ltr/folds.csv")             # train / test queries of each fold
ltr_pr_i = load_csv("ltr/pr_interpolated.csv")    # interpolated mean curve of the LTR

# Sidebar
st.sidebar.title("Settings")

qids = sorted(queries.keys(), key=int) if queries else [str(i) for i in range(1, 31)]
qid = st.sidebar.selectbox("Query", qids, format_func=lambda q: f"Q{q}")

RANK_DIR = os.path.join(RES_DIR, "rankings")
available = MODELS
if os.path.isdir(RANK_DIR):
    available = [m for m in MODELS
                 if os.path.exists(os.path.join(RANK_DIR, m + ".csv"))] or MODELS
model = st.sidebar.selectbox("Model", available)
top_n = st.sidebar.slider("Number of results displayed", 10, 100, 20, step=10)

relevant = set(int(d) for d in qrels.get(str(qid), []))

# Title and tabs
st.title("RI models evaluation")
st.subheader("MEDLINE collection")
st.markdown("**1,033 documents**, **30 queries** and their relevance judgments (MED.ALL, MED.QRY, MED.REL).")

tab_rank, tab_metrics, tab_curves, tab_ltr = st.tabs(
    ["Ranking", "Metrics", "Precision-Recall Curves", "Learning to Rank"])

# ---------------- Ranking ----------------
with tab_rank:
    st.subheader(f"Query Q{qid} - {model}")

    rankings = load_ranking(model)
    df = None
    if rankings is not None:
        df = rankings[rankings["qid"].astype(str) == str(qid)]
        df = df.sort_values("rank").head(top_n).copy()
        df["relevant"] = df["doc_id"].isin(relevant).map({True: "yes", False: "no"})

    # Query text and document text are displayed BEFORE the table
    with st.expander("Query text", expanded=False):
        st.write(queries[qid]["text"] if qid in queries else "(not found)")

    texts = load_doc_texts()
    if texts and df is not None and not df.empty:
        with st.expander("Document text", expanded=False):
            doc_choice = st.selectbox("Select a document", df["doc_id"].tolist())
            st.text_area("Text", texts.get(int(doc_choice), "(not found)"), height=200)

    if df is None:
        not_ready(f"rankings/{model}.csv")
    else:
        def color_rel(r):
            color = "background-color: #c8f7c5" if r["relevant"] == "yes" else ""
            return [color] * len(r)

        st.dataframe(df[["rank", "doc_id", "score", "relevant"]].style.apply(color_rel, axis=1),
                     use_container_width=True, hide_index=True)

# ---------------- Metrics ----------------
with tab_metrics:
    with st.expander("Mean metrics over the 30 queries", expanded=True):
        if m_mean is None:
            not_ready("metrics/summary.csv")
        else:
            num_cols = [c for c in m_mean.columns if c != "model"]
            st.dataframe(m_mean.style.highlight_max(subset=num_cols, color="#c8f7c5")
                         .format({c: "{:.4f}" for c in num_cols}),
                         use_container_width=True, hide_index=True)

            st.caption("Precision, Recall and F1 are computed on the top 20 documents. "
                       "MAP, MRR and the others use the full ranking.")
            metric = st.selectbox("Metric to plot", num_cols)
            st.bar_chart(m_mean.set_index("model")[metric])

    with st.expander("Metrics per query", expanded=False):
        if m_query is None:
            not_ready("metrics/per_query.csv")
        else:
            mode = st.radio("Show", ["One query, all models", "One model, all queries"],
                            horizontal=True)
            if mode.startswith("One query"):
                sub = m_query[m_query["qid"].astype(str) == str(qid)]
            else:
                sub = m_query[m_query["model"] == model]
            st.dataframe(sub, use_container_width=True, hide_index=True)
            st.download_button("Download as CSV", sub.to_csv(index=False).encode("utf-8"),
                               file_name="metrics_selection.csv", mime="text/csv")

    with st.expander("Gain % (queries I1 to I10, nDCG@20)", expanded=False):
        if gain is None:
            not_ready("metrics/gain_vs_baseline_Q1_Q10.csv")
        else:
            st.dataframe(gain, use_container_width=True, hide_index=True)
            st.caption("Baseline: VSM. A gain of 5% or more is considered a real improvement.")
        if gain_matrix is not None:
            st.markdown("**Gain % between all models** (row model compared to column model)")
            st.dataframe(gain_matrix, use_container_width=True, hide_index=True)


# ---------------- Curves ----------------
def query_pr_points(model_name, q):
    """Precision-Recall points of ONE query: one point per relevant document retrieved.
    Computed from the ranking file and the qrels (one model, one query: instant)."""
    rk = load_ranking(model_name)
    if rk is None or not relevant:
        return None
    docs = rk[rk["qid"].astype(str) == str(q)].sort_values("rank")["doc_id"].to_numpy()
    is_rel = np.array([int(d) in relevant for d in docs])
    hits = np.cumsum(is_rel)
    ranks = np.arange(1, len(docs) + 1)
    return hits[is_rel] / len(relevant), hits[is_rel] / ranks[is_rel]   # recall, precision


def plot_series(series, title, step=False, marker=False):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    colors = plt.get_cmap("tab20").colors
    styles = ["-", "--", "-.", ":"]
    single = len(series) == 1
    for name, x, y in series:
        i = MODELS.index(name) if name in MODELS else 0
        kw = dict(label=name, color=colors[i % 20], linewidth=1.5,
                  linestyle="-" if single else styles[i % 4],
                  marker="o" if (marker and single) else None, markersize=4)
        if step:
            ax.step(x, y, where="post", **kw)
        else:
            ax.plot(x, y, **kw)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    return fig


def show_figure(fig):
    """Display the figure in a column (about 60% of the page) so it is not oversized."""
    col, _ = st.columns([9, 1])
    with col:
        st.pyplot(fig)


with tab_curves:
    c_scope, c_models = st.columns(2)
    scope = c_scope.radio("Scope", ["Selected query", "Mean over the 30 queries"], horizontal=True)
    which = c_models.radio("Models", ["Selected model", "All models"], horizontal=True)
    by_query = scope.startswith("Selected")
    show_all = which == "All models"
    names = available if show_all else [model]
    label = f"Q{qid}" if by_query else "mean (30 queries)"
    who = "all models" if show_all else model

    with st.expander("Precision-Recall curve", expanded=True):
        series = []
        if by_query:                                   # computed from the ranking files
            for m in names:
                pts = query_pr_points(m, qid)
                if pts is not None:
                    series.append((m, pts[0], pts[1]))
            missing = "rankings/<model>.csv"
        else:                                          # precomputed mean curve
            missing = "metrics/pr_curves_mean.csv"
            if pr_mean is not None:
                for m in names:
                    d = pr_mean[pr_mean["model"] == m]
                    if not d.empty:
                        series.append((m, d["recall"], d["precision"]))
        if series:
            show_figure(plot_series(series, f"Precision-Recall - {who} - {label}",
                                    marker=by_query))
        else:
            not_ready(missing)

    with st.expander("Interpolated Precision-Recall curve", expanded=False):
        data = pr_i_query if by_query else pr_i_mean
        series = []
        if data is not None:
            if by_query:
                data = data[data["qid"].astype(str) == str(qid)]
            for m in names:
                d = data[data["model"] == m].sort_values("recall")
                if not d.empty:
                    series.append((m, d["recall"], d["precision"]))
        if series:
            show_figure(plot_series(series, f"Interpolated P-R - {who} - {label}",
                                    step=False, marker=True))
        else:
            not_ready("metrics/pr_interpolated_per_query.csv" if by_query
                      else "metrics/pr_interpolated_mean.csv")



# ---------------- LTR ----------------
with tab_ltr:
    best = None
    if ltr_sum is not None and "LTR" in set(ltr_sum["model"]):
        base = ltr_sum[(ltr_sum["model"] != "LTR") & (~ltr_sum["uses_test_qrels"].astype(bool))]
        best = base.sort_values("MAP", ascending=False).iloc[0]["model"]

    with st.expander("Learned weights", expanded=False):
        if ltr_coef is None:
            not_ready("ltr/coefficients.csv")
        else:
            w = ltr_coef.drop(columns=["fold", "intercept"]).mean().sort_values()
            st.bar_chart(w)
            st.caption("Mean logistic regression coefficient over the 5 folds. Features are "
                       "normalised, so the weights are comparable. A larger positive weight means "
                       "the model's score pushes the document up in the LTR ranking.")

    with st.expander("Cross-validation folds", expanded=False):
        if ltr_folds is None:
            not_ready("ltr/folds.csv")
        else:
            st.dataframe(ltr_folds, use_container_width=True, hide_index=True)