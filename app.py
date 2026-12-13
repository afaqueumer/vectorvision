"""VectorVision — Interactive Vector Index Learning Playground (Milestone 1: Flat)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core
from lessons.hnsw import render_hnsw_lesson
from lessons.ivf import render_ivf_lesson
from lessons.lsh import render_lsh_lesson

# ---------------------------------------------------------------------------
# Page Config & Design System
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="VectorVision — Flat Index Lesson",
    page_icon="🔭",
    layout="wide",
    initial_sidebar_state="expanded",
)

HERO_IMAGE_PATH = Path(__file__).parent / "assets" / "flat_index_flow.png"

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg: #070B16;
    --surface: #0F172A;
    --surface-2: #141F38;
    --border: rgba(148, 163, 184, 0.16);
    --text: #E2E8F0;
    --muted: #94A3B8;
    --cyan: #22D3EE;
    --indigo: #818CF8;
    --emerald: #34D399;
    --amber: #F59E0B;
}

.stApp {
    background: radial-gradient(circle at 12% 0%, rgba(34, 211, 238, 0.08), transparent 36%),
                radial-gradient(circle at 88% 8%, rgba(129, 140, 248, 0.09), transparent 36%),
                var(--bg);
    color: var(--text);
    font-family: 'Inter', system-ui, -apple-system, sans-serif;
}

code, pre, .mono {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;
}

[data-testid="stSidebar"] {
    background: #0A1020;
    border-right: 1px solid var(--border);
}

.vl-kicker {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--cyan);
    background: rgba(34, 211, 238, 0.10);
    border: 1px solid rgba(34, 211, 238, 0.28);
    border-radius: 999px;
    padding: 0.28rem 0.75rem;
    margin-bottom: 0.65rem;
}

.vl-hero-title {
    font-size: 2.35rem;
    font-weight: 800;
    line-height: 1.12;
    letter-spacing: -0.025em;
    color: #F8FAFC;
    margin: 0 0 0.5rem 0;
}

.vl-hero-sub {
    font-size: 1.03rem;
    color: var(--muted);
    max-width: 780px;
    line-height: 1.6;
    margin: 0 0 1.25rem 0;
}

.vl-section-header {
    margin: 2rem 0 0.9rem 0;
    padding-bottom: 0.45rem;
    border-bottom: 1px solid var(--border);
}

.vl-step-pill {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--indigo);
}

.vl-section-title {
    font-size: 1.45rem;
    font-weight: 750;
    color: #F8FAFC;
    margin: 0.15rem 0 0.15rem 0;
    letter-spacing: -0.015em;
}

.vl-section-desc {
    font-size: 0.92rem;
    color: var(--muted);
    margin: 0;
}

.vl-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.75rem 0 1.25rem 0;
}

.vl-kpi-card {
    background: linear-gradient(180deg, rgba(20, 31, 56, 0.92), rgba(15, 23, 42, 0.92));
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 0.95rem 1.05rem;
}

.vl-kpi-label {
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
}

.vl-kpi-value {
    font-size: 1.55rem;
    font-weight: 800;
    color: #F8FAFC;
    margin-top: 0.2rem;
    font-family: 'JetBrains Mono', monospace;
}

.vl-kpi-foot {
    font-size: 0.76rem;
    color: var(--cyan);
    margin-top: 0.15rem;
}

.vl-flow-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.5rem 0 1rem 0;
}

.vl-flow-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 3px solid var(--cyan);
    border-radius: 14px;
    padding: 1rem 1rem 0.95rem 1rem;
    position: relative;
}

.vl-flow-card.store { border-top-color: var(--indigo); }
.vl-flow-card.query { border-top-color: var(--amber); }
.vl-flow-card.retrieve { border-top-color: var(--emerald); }

.vl-flow-stage {
    font-size: 0.68rem;
    font-weight: 800;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--muted);
}

.vl-flow-name {
    font-size: 1.08rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0.2rem 0 0.45rem 0;
}

.vl-flow-body {
    font-size: 0.84rem;
    color: #CBD5E1;
    line-height: 1.5;
    margin-bottom: 0.6rem;
}

.vl-flow-formula {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    color: var(--cyan);
    background: rgba(7, 11, 22, 0.75);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.4rem 0.55rem;
}

.vl-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.85rem;
}

.vl-hit-card {
    background: linear-gradient(90deg, rgba(52, 211, 153, 0.12), rgba(15, 23, 42, 0.95));
    border: 1px solid rgba(52, 211, 153, 0.35);
    border-radius: 12px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.55rem;
}

.vl-miss-card {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.72rem 1rem;
    margin-bottom: 0.45rem;
    opacity: 0.86;
}

.vl-badge {
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 700;
    padding: 0.16rem 0.52rem;
    border-radius: 999px;
    margin-right: 0.4rem;
}

.vl-roadmap-item {
    font-size: 0.82rem;
    padding: 0.38rem 0.6rem;
    border-radius: 8px;
    margin-bottom: 0.3rem;
    border: 1px solid transparent;
}

.vl-roadmap-active {
    background: rgba(34, 211, 238, 0.12);
    border-color: rgba(34, 211, 238, 0.35);
    color: #F8FAFC;
    font-weight: 600;
}

.vl-roadmap-soon {
    color: var(--muted);
    background: rgba(148, 163, 184, 0.05);
}

.vl-def-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.65rem;
}

.vl-def-item {
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.65rem 0.85rem;
    font-size: 0.84rem;
    line-height: 1.48;
}

.vl-def-term {
    font-family: 'JetBrains Mono', monospace;
    color: var(--cyan);
    font-weight: 600;
}

@media (max-width: 960px) {
    .vl-kpi-grid, .vl-flow-grid, .vl-def-grid {
        grid-template-columns: 1fr;
    }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session State Defaults
# ---------------------------------------------------------------------------

if "corpus_text" not in st.session_state:
    st.session_state.corpus_text = "\n".join(core.DEFAULT_CORPUS)
if "query_text" not in st.session_state:
    st.session_state.query_text = core.DEFAULT_QUERY
if "embedding_mode" not in st.session_state:
    st.session_state.embedding_mode = (
        core.EMBEDDING_MINILM
        if core.is_sentence_transformers_available()
        else core.EMBEDDING_HASH_10
    )
if "use_full_minilm" not in st.session_state:
    st.session_state.use_full_minilm = False
if "minilm_target_dim" not in st.session_state:
    st.session_state.minilm_target_dim = 6
if "minilm_reduction" not in st.session_state:
    st.session_state.minilm_reduction = core.REDUCTION_TRUNCATE
LESSON_FLAT = "1. Flat (IndexFlat)"
LESSON_IVF = "2. IVF Flat (IndexIVFFlat)"
LESSON_HNSW = "3. HNSW (IndexHNSWFlat)"
LESSON_LSH = "4. LSH (IndexLSH)"
ACTIVE_LESSONS = [LESSON_FLAT, LESSON_IVF, LESSON_HNSW, LESSON_LSH]

if "active_lesson" not in st.session_state:
    st.session_state.active_lesson = LESSON_FLAT


def _load_preset_16() -> None:
    st.session_state.corpus_text = "\n".join(core.PRESET_CORPUS_16)


def _load_preset_56() -> None:
    st.session_state.corpus_text = "\n".join(core.PRESET_CORPUS_56)


if "metric_mode" not in st.session_state:
    st.session_state.metric_mode = core.METRIC_COSINE


def _reset_defaults() -> None:
    st.session_state.corpus_text = "\n".join(core.DEFAULT_CORPUS)
    st.session_state.query_text = core.DEFAULT_QUERY
    st.session_state.embedding_mode = (
        core.EMBEDDING_MINILM
        if core.is_sentence_transformers_available()
        else core.EMBEDDING_HASH_10
    )
    st.session_state.use_full_minilm = False
    st.session_state.minilm_target_dim = 6
    st.session_state.minilm_reduction = core.REDUCTION_TRUNCATE
    st.session_state.metric_mode = core.METRIC_COSINE


def _parse_corpus(raw: str) -> list[str]:
    return [line.strip() for line in raw.splitlines() if line.strip()]


def _topic_map_for_corpus(corpus: list[str]) -> list[str]:
    lookup = {item["text"]: item["topic"] for item in core.DEFAULT_CORPUS_ITEMS}
    return [lookup.get(text, "Custom") for text in corpus]


def _section_header(step_label: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="vl-section-header">
            <div class="vl-step-pill">{step_label}</div>
            <div class="vl-section-title">{title}</div>
            <p class="vl-section-desc">{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Plotly Chart Builders
# ---------------------------------------------------------------------------

PLOTLY_BASE_LAYOUT: dict[str, Any] = {
    "paper_bgcolor": "rgba(15, 23, 42, 0.55)",
    "plot_bgcolor": "rgba(7, 11, 22, 0.65)",
    "font": {"family": "Inter, sans-serif", "color": "#E2E8F0", "size": 12},
    "margin": {"l": 48, "r": 24, "t": 46, "b": 46},
}


def make_similarity_bar_chart(
    corpus: list[str],
    topics: list[str],
    artifact: core.FlatIndexArtifact,
    search_result: core.FlatSearchResult,
) -> go.Figure:
    meta = core.METRIC_METADATA[artifact.metric]
    score_label = str(meta["score_label"])
    direction = "higher is closer" if artifact.higher_is_better else "lower is closer"

    ranked = search_result.ranked_ids
    top_set = set(search_result.returned_ids)

    labels = [f"Doc {i} · {topics[i]}" for i in ranked][::-1]
    scores = [float(search_result.all_scores[i]) for i in ranked][::-1]
    hover_texts = [
        f"<b>Doc {i} ({topics[i]})</b><br>{corpus[i]}<br><b>{score_label}:</b> {search_result.all_scores[i]:.4f}"
        for i in ranked
    ][::-1]
    colors = ["#34D399" if i in top_set else "#334155" for i in ranked][::-1]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(226,232,240,0.22)", width=1)),
            text=[f"{s:.3f}" for s in scores],
            textposition="outside",
            hovertext=hover_texts,
            hoverinfo="text",
        )
    )

    k = search_result.top_k
    if 0 < k < len(ranked):
        cutoff_score = float(search_result.all_scores[ranked[k - 1]])
        fig.add_vline(
            x=cutoff_score,
            line_dash="dash",
            line_color="#22D3EE",
            line_width=1.5,
            annotation_text=f"Top-{k} cutoff",
            annotation_position="top right",
            annotation_font_color="#22D3EE",
        )

    max_score = max(scores) if scores else 1.0
    min_score = min(scores) if scores else 0.0
    x_low = 0.0 if (not artifact.higher_is_better or min_score >= 0.0) else min_score - 0.12
    x_high = max(max_score * 1.18, max_score + 0.16, 0.35)
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=f"Exhaustive Flat Scores — {score_label} (all {len(corpus)} vectors)",
        xaxis_title=f"{score_label} ({direction})",
        xaxis=dict(range=[x_low, x_high], gridcolor="rgba(148,163,184,0.12)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.08)"),
        height=max(320, 42 * len(corpus) + 90),
        showlegend=False,
    )
    return fig


def make_pca_map_chart(
    corpus: list[str],
    topics: list[str],
    query_text: str,
    pca_data: dict[str, Any],
    search_result: core.FlatSearchResult,
) -> go.Figure:
    c2d = pca_data["corpus_2d"]
    q2d = pca_data["query_2d"]
    rx, ry = pca_data["explained_ratio"]
    top_set = set(search_result.returned_ids)

    fig = go.Figure()

    # Rays from query to every stored vector (subtle for non-Top-K, glowing for Top-K)
    for i in range(len(corpus)):
        is_hit = i in top_set
        fig.add_trace(
            go.Scatter(
                x=[float(q2d[0]), float(c2d[i, 0])],
                y=[float(q2d[1]), float(c2d[i, 1])],
                mode="lines",
                line=dict(
                    color="rgba(52, 211, 153, 0.72)" if is_hit else "rgba(148, 163, 184, 0.22)",
                    width=2.2 if is_hit else 1.0,
                    dash="solid" if is_hit else "dot",
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Corpus points grouped by topic
    unique_topics = sorted(set(topics))
    for topic in unique_topics:
        idxs = [i for i, t in enumerate(topics) if t == topic]
        color = core.stable_color_hash(topic)
        fig.add_trace(
            go.Scatter(
                x=[float(c2d[i, 0]) for i in idxs],
                y=[float(c2d[i, 1]) for i in idxs],
                mode="markers+text",
                name=topic,
                text=[f"D{i}" for i in idxs],
                textposition="top center",
                textfont=dict(size=11, color="#F8FAFC"),
                marker=dict(
                    size=[19 if i in top_set else 12 for i in idxs],
                    color=color,
                    line=dict(
                        color=["#34D399" if i in top_set else "#0F172A" for i in idxs],
                        width=[3.2 if i in top_set else 1.5 for i in idxs],
                    ),
                ),
                hovertext=[
                    f"<b>Doc {i} ({topic})</b>{' · TOP-K' if i in top_set else ''}"
                    f"<br>{corpus[i]}<br><b>True D-dim Score:</b> {search_result.all_scores[i]:.4f}"
                    for i in idxs
                ],
                hoverinfo="text",
            )
        )

    # Query star marker
    fig.add_trace(
        go.Scatter(
            x=[float(q2d[0])],
            y=[float(q2d[1])],
            mode="markers+text",
            name="Query q",
            text=["Query"],
            textposition="bottom center",
            textfont=dict(size=12, color="#22D3EE"),
            marker=dict(
                size=21,
                symbol="star",
                color="#22D3EE",
                line=dict(color="#F8FAFC", width=1.6),
            ),
            hovertext=[f"<b>Query q</b><br>{query_text}"],
            hoverinfo="text",
        )
    )

    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=f"2D PCA Projection of Corpus + Query ({pca_data['total_explained']*100:.1f}% variance shown)",
        xaxis=dict(title=f"PC1 ({rx*100:.1f}% var)", gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.2)"),
        yaxis=dict(title=f"PC2 ({ry*100:.1f}% var)", gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.2)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        height=440,
    )
    return fig


def make_vector_heatmap(
    artifact: core.FlatIndexArtifact,
    query_vec: np.ndarray,
) -> tuple[go.Figure, bool]:
    c_slice, q_slice, labels, is_subset = core.select_heatmap_dims(
        artifact.stored_vectors,
        query_vec,
        artifact.corpus_embeddings.feature_labels,
        max_dims=16,
    )
    matrix = np.vstack([c_slice, q_slice.reshape(1, -1)])
    row_names = [f"Doc {i}" for i in range(artifact.ntotal)] + ["Query q"]

    show_text = matrix.shape[1] <= 12
    norm_tag = "normalized" if artifact.uses_normalization else "raw"
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=labels,
            y=row_names,
            colorscale=[
                [0.0, "#0F172A"],
                [0.35, "#1D4ED8"],
                [0.7, "#22D3EE"],
                [1.0, "#34D399"],
            ]
            if float(matrix.min()) >= 0.0
            else "RdBu",
            text=np.round(matrix, 2) if show_text else None,
            texttemplate="%{text}" if show_text else None,
            textfont={"size": 10},
            colorbar=dict(title="val"),
            hovertemplate="Row: %{y}<br>Dim: %{x}<br>Value: %{z:.4f}<extra></extra>",
        )
    )
    subtitle = " (top 16 variance dims)" if is_subset else " (all dimensions)"
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=f"Stored {norm_tag.title()} Vector Matrix ({artifact.ntotal} × {artifact.dim}){subtitle}",
        xaxis=dict(title="Vector Dimension"),
        yaxis=dict(autorange="reversed"),
        height=max(320, 36 * (artifact.ntotal + 1) + 95),
    )
    return fig, is_subset


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 🔭 VectorVision")
    st.caption("Learn how vector indexes are built, stored, and searched — one index at a time.")
    st.markdown("---")

    st.markdown("**Index Lessons**")
    selected_lesson = st.radio(
        "Choose index lesson",
        options=ACTIVE_LESSONS,
        index=ACTIVE_LESSONS.index(st.session_state.active_lesson)
        if st.session_state.active_lesson in ACTIVE_LESSONS
        else 0,
        label_visibility="collapsed",
    )
    st.session_state.active_lesson = selected_lesson

    st.markdown("---")
    st_ready = core.is_sentence_transformers_available()

    st.markdown("**Embedding Mode**")
    mode_index = (
        core.EMBEDDING_MODES.index(st.session_state.embedding_mode)
        if st.session_state.embedding_mode in core.EMBEDDING_MODES
        else 0
    )
    selected_mode = st.radio(
        "Choose how text becomes vectors",
        options=core.EMBEDDING_MODES,
        index=mode_index,
        label_visibility="collapsed",
    )
    st.session_state.embedding_mode = selected_mode

    corpus_preview = _parse_corpus(st.session_state.corpus_text)
    target_dim: int | None = None
    reduction_method = core.REDUCTION_TRUNCATE

    if selected_mode == core.EMBEDDING_MINILM:
        if not st_ready:
            st.warning(
                "`sentence-transformers` is not installed. "
                "Run `uv add sentence-transformers` or switch mode.",
                icon="⚠️",
            )
        else:
            use_full = st.checkbox(
                "Use full native 384-D vectors",
                key="use_full_minilm",
                help="Off = shrink 384-D MiniLM vectors down to D dims for easier inspection & hand math.",
            )
            if not use_full:
                reduction_method = st.selectbox(
                    "Dimension reduction method",
                    options=core.REDUCTION_METHODS,
                    index=core.REDUCTION_METHODS.index(st.session_state.minilm_reduction)
                    if st.session_state.minilm_reduction in core.REDUCTION_METHODS
                    else 0,
                    help=(
                        "'First D dims' lets you pick ANY D from 2 to 384. "
                        "'PCA' packs the most variance into small D, but mathematically caps at N (number of sentences)."
                    ),
                )
                st.session_state.minilm_reduction = reduction_method
                max_slider_dim = (
                    384
                    if reduction_method == core.REDUCTION_TRUNCATE
                    else max(2, min(len(corpus_preview), 384))
                )
                current_val = max(2, min(int(st.session_state.minilm_target_dim), max_slider_dim))
                chosen_dim = st.slider(
                    "Represented dimensions (D)",
                    min_value=2,
                    max_value=max_slider_dim,
                    value=current_val,
                )
                st.session_state.minilm_target_dim = chosen_dim
                target_dim = chosen_dim
                if reduction_method == core.REDUCTION_PCA:
                    st.caption(
                        f"384-D → **PCA ({chosen_dim}-D)**. PCA caps at **N = {len(corpus_preview)}** "
                        "because N sentences can span at most N principal axes. "
                        "Switch to *First D dims* to test e.g. 30 or 64 dims."
                    )
                else:
                    st.caption(
                        f"384-D → **first {chosen_dim} dims** (`d0…d{chosen_dim - 1}`). "
                        "Works for any D from 2 to 384 even with a small corpus."
                    )
            else:
                target_dim = None
                st.success("Full 384-D `all-MiniLM-L6-v2` semantic vectors active.", icon="✅")
    else:
        st.caption(
            "Lexical hashing mode (10 dims): zero external models, small vectors you can verify by hand."
        )

    st.markdown("---")
    selected_metric = st.session_state.metric_mode
    if selected_lesson == LESSON_LSH:
        st.markdown("**Similarity / Distance Metric**")
        st.caption(
            "**Hamming Distance** (fixed for `IndexLSH` — counts differing bits in binary codes; "
            "Cosine / Dot Product / Euclidean L2 do not apply here)."
        )
    else:
        st.markdown("**Similarity / Distance Metric**")
        metric_index = (
            core.METRIC_OPTIONS.index(st.session_state.metric_mode)
            if st.session_state.metric_mode in core.METRIC_OPTIONS
            else 0
        )
        selected_metric = st.radio(
            "Choose comparison metric",
            options=core.METRIC_OPTIONS,
            index=metric_index,
            label_visibility="collapsed",
        )
        st.session_state.metric_mode = selected_metric
        st.caption(str(core.METRIC_METADATA[selected_metric]["description"]))

    max_k = max(1, len(corpus_preview))
    top_k = st.slider("Top-K results to retrieve", min_value=1, max_value=max_k, value=min(3, max_k))

    ivf_nlist = 4
    ivf_nprobe = 1
    hnsw_m = 4
    hnsw_efc = 16
    hnsw_efs = 16
    lsh_nbits = 16
    show_exact_baseline = False
    if selected_lesson == LESSON_IVF:
        st.markdown("---")
        st.markdown("**IVF Parameters**")
        max_nlist = max(2, min(len(corpus_preview), 8))
        ivf_nlist = st.slider(
            "Clusters (nlist)",
            min_value=2,
            max_value=max_nlist,
            value=min(4, max_nlist),
            help="Number of k-means centroids / inverted lists.",
        )
        ivf_nprobe = st.slider(
            "Probed lists (nprobe)",
            min_value=1,
            max_value=ivf_nlist,
            value=1,
            help="How many closest clusters to search per query.",
        )
        show_exact_baseline = st.checkbox(
            "Compare exact Flat baseline & Recall@K",
            value=False,
            help="Optional separate exhaustive Flat search to see if nprobe missed any true neighbors.",
        )
        st.button("Load 16-sentence preset (richer clusters)", on_click=_load_preset_16, width="stretch")
    elif selected_lesson == LESSON_HNSW:
        st.markdown("---")
        st.markdown("**HNSW Parameters**")
        hnsw_m = st.slider(
            "Neighbors per layer (M)",
            min_value=2,
            max_value=16,
            value=4,
            help="Max bidirectional links per node on upper layers (Layer 0 allows 2×M).",
        )
        hnsw_efc = st.slider(
            "Build width (efConstruction)",
            min_value=4,
            max_value=64,
            value=16,
            help="Candidate list size while building the graph.",
        )
        hnsw_efs = st.slider(
            "Query width (efSearch)",
            min_value=1,
            max_value=64,
            value=16,
            help="Candidate list size while searching (tunable without rebuilding).",
        )
        show_exact_baseline = st.checkbox(
            "Compare exact Flat baseline & Recall@K",
            value=False,
            help="Optional separate exhaustive Flat search to check HNSW Recall@K.",
        )
        st.button("Load 16-sentence preset", on_click=_load_preset_16, width="stretch")
        st.button("Load 56-sentence preset (deeper graph)", on_click=_load_preset_56, width="stretch")
    elif selected_lesson == LESSON_LSH:
        st.markdown("---")
        st.markdown("**LSH Parameters**")
        lsh_nbits = st.slider(
            "Binary code length (nbits)",
            min_value=4,
            max_value=128,
            value=16,
            step=4,
            help="Number of random hyperplane bits stored per vector (ceil(nbits/8) bytes).",
        )
        show_exact_baseline = st.checkbox(
            "Compare exact Cosine baseline & Recall@K",
            value=False,
            help="Optional separate exact Cosine Flat search to compare against LSH Hamming ranking.",
        )
        st.button("Load 16-sentence preset", on_click=_load_preset_16, width="stretch")
        st.button("Load 56-sentence preset", on_click=_load_preset_56, width="stretch")

    st.markdown("---")
    st.button("Reset sample sentences & query", on_click=_reset_defaults, width="stretch")

# ---------------------------------------------------------------------------
# Route to Active Index Lesson
# ---------------------------------------------------------------------------

if selected_lesson == LESSON_IVF:
    render_ivf_lesson(
        selected_mode=selected_mode,
        selected_metric=selected_metric,
        target_dim=target_dim,
        reduction_method=reduction_method,
        top_k=top_k,
        nlist=ivf_nlist,
        nprobe=ivf_nprobe,
        show_exact_baseline=show_exact_baseline,
    )
    st.stop()

if selected_lesson == LESSON_HNSW:
    render_hnsw_lesson(
        selected_mode=selected_mode,
        selected_metric=selected_metric,
        target_dim=target_dim,
        reduction_method=reduction_method,
        top_k=top_k,
        m=hnsw_m,
        ef_construction=hnsw_efc,
        ef_search=hnsw_efs,
        show_exact_baseline=show_exact_baseline,
    )
    st.stop()

if selected_lesson == LESSON_LSH:
    render_lsh_lesson(
        selected_mode=selected_mode,
        target_dim=target_dim,
        reduction_method=reduction_method,
        top_k=top_k,
        nbits=lsh_nbits,
        show_exact_baseline=show_exact_baseline,
    )
    st.stop()

# ---------------------------------------------------------------------------
# Lesson 01 — Flat Index Hero Header
# ---------------------------------------------------------------------------

metric_meta = core.METRIC_METADATA[selected_metric]
st.markdown('<span class="vl-kicker">Index Lesson 01 • Exact Baseline</span>', unsafe_allow_html=True)
st.markdown(f'<h1 class="vl-hero-title">Flat Index ({metric_meta["faiss_class"]})</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="vl-hero-sub">The simplest, 100% exact vector index: store every vector '
    "row-by-row in a flat matrix, then compare a query against <strong>every single vector</strong> "
    f"using <strong>{selected_metric}</strong>. Switch between Cosine, Dot Product, and Euclidean (L2) "
    "in the sidebar to see the exact storage and math change live.</p>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Part 1 — Curated Sample Corpus & Query
# ---------------------------------------------------------------------------

_section_header(
    "Part 1 • Data & Query",
    "Curated Sample Corpus & Search Query",
    "Edit the query or sentences below. Every diagram, calculation, and chart updates live.",
)

q_col, info_col = st.columns([3, 1.2])
with q_col:
    query_text = st.text_input(
        "Search query",
        key="query_text",
        placeholder="Type a search query...",
    )
with info_col:
    if selected_mode == core.EMBEDDING_MINILM:
        if target_dim is None:
            mode_badge = "MiniLM (384-D full)"
        elif reduction_method == core.REDUCTION_PCA:
            mode_badge = f"MiniLM ({target_dim}-D PCA)"
        else:
            mode_badge = f"MiniLM ({target_dim}-D trunc)"
    else:
        mode_badge = "Hashing (10-D)"
    st.markdown(
        f'<div class="vl-card" style="padding:0.65rem 0.9rem; margin-top:1.3rem;">'
        f'<span style="font-size:0.75rem; color:#94A3B8;">MODE · METRIC</span><br>'
        f'<span style="font-size:0.84rem; color:#22D3EE; font-weight:600;">{mode_badge}</span><br>'
        f'<span style="font-size:0.76rem; color:#34D399; font-weight:600;">{metric_meta["short_label"]}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

with st.expander("View or edit corpus sentences (one per line)", expanded=False):
    st.text_area(
        "Corpus sentences",
        key="corpus_text",
        height=210,
        label_visibility="collapsed",
        help="Each non-empty line becomes one stored vector in insertion order.",
    )

with st.expander("New here? What do MiniLM, PCA, Truncate & the dimension limit mean?", expanded=False):
    st.markdown(
        f"""
- **`all-MiniLM-L6-v2` (MiniLM):** A Hugging Face sentence-embedding model that turns any sentence into **384 numbers** capturing its *meaning* (so *"dog"* and *"puppy"* land close together).
- **`MiniLM (8-D PCA)`:** Means we took those 384-D meaning vectors and used **PCA** (*Principal Component Analysis*) to find the **8 most informative summary axes** (`pc0…pc7`) where your sentences differ the most.
- **Why does PCA stop at `N` (currently `{len(_parse_corpus(st.session_state.corpus_text))}`)?** Think geometrically: 2 points define a line, 3 points define a plane, and **`N` points can span at most `N` axes**. With 8 sentences, PCA can mathematically extract at most **8** components (`min(N, 384)`). Adding a 9th PCA axis would hold zero extra variance. To raise PCA's limit, add more sentences!
- **`First D dims (truncate)`:** Instead of fitting PCA, simply keeps the first `D` raw dimensions (`d0…d{{D-1}}`) from the 384-D MiniLM vector. Works for **any `D` from 2 to 384** (e.g., 30, 64, 128) even with only 8 sentences—though the first `D` axes aren't ranked by variance like PCA is.
- **`HashingVectorizer (10 dims)`:** No neural network—just counts words/bigrams into 10 hash buckets (`d0…d9`). Great for seeing collisions and checking math by hand, but only matches exact words (not meaning).
- **Display note:** Tables in Part 4 show **all `D` dimensions** (scroll horizontally for large `D`). The worked pair table shows the 12 highest-impact dimensions and the heatmap shows the 16 highest-variance dimensions when `D` is large, while **memory bytes and actual FAISS search always use all `D` dimensions**.
        """
    )

corpus = _parse_corpus(st.session_state.corpus_text)
topics = _topic_map_for_corpus(corpus)

if not corpus:
    st.error("Add at least one sentence to the corpus to build the index.")
    st.stop()
if not query_text.strip():
    st.error("Enter a search query to run retrieval.")
    st.stop()

# ---------------------------------------------------------------------------
# Build Index & Run Search
# ---------------------------------------------------------------------------

try:
    artifact = core.build_flat_index(
        corpus,
        mode=selected_mode,
        target_dim=target_dim,
        reduction_method=reduction_method,
        metric=selected_metric,
    )
    search_result = core.search_flat_index(artifact, query_text=query_text.strip(), top_k=top_k)
except core.ZeroVectorError as exc:
    st.error(str(exc), icon="🚫")
    st.stop()
except RuntimeError as exc:
    st.error(str(exc), icon="⚠️")
    st.stop()

active_query_vec = (
    search_result.query_embedding.vectors[0]
    if artifact.uses_normalization
    else search_result.query_embedding.raw_vectors[0]
)

# Live KPI Row
norm_status = "L2-normalized" if artifact.uses_normalization else "Raw (unnormalized)"
st.markdown(
    f"""
    <div class="vl-kpi-grid">
        <div class="vl-kpi-card">
            <div class="vl-kpi-label">Stored Vectors (N)</div>
            <div class="vl-kpi-value">{artifact.ntotal}</div>
            <div class="vl-kpi-foot">{norm_status}</div>
        </div>
        <div class="vl-kpi-card">
            <div class="vl-kpi-label">Dimensions (D)</div>
            <div class="vl-kpi-value">{artifact.dim}</div>
            <div class="vl-kpi-foot">float32 · 4 bytes / dim</div>
        </div>
        <div class="vl-kpi-card">
            <div class="vl-kpi-label">Raw Index Memory</div>
            <div class="vl-kpi-value">{artifact.total_bytes:,} B</div>
            <div class="vl-kpi-foot">{artifact.ntotal} × {artifact.dim} × 4 bytes</div>
        </div>
        <div class="vl-kpi-card">
            <div class="vl-kpi-label">FAISS Index</div>
            <div class="vl-kpi-value" style="font-size:1.25rem;">{artifact.faiss_class}</div>
            <div class="vl-kpi-foot">{metric_meta["short_label"]}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Part 2 — Hero Algorithm Image
# ---------------------------------------------------------------------------

_section_header(
    "Part 2 • Visual Overview",
    "How Flat Index Works at a Glance",
    "End-to-end visual flow from raw text documents to exact Top-K retrieval.",
)

if HERO_IMAGE_PATH.exists():
    st.markdown('<div class="vl-card" style="padding:0.75rem;">', unsafe_allow_html=True)
    st.image(
        str(HERO_IMAGE_PATH),
        caption="Flat Index (IndexFlatIP): Build → Store in contiguous (N × D) matrix → Exhaustive dot-product scan → Top-K retrieval.",
        width="stretch",
    )
    st.markdown("</div>", unsafe_allow_html=True)
else:
    st.info("Hero diagram image not found at `assets/flat_index_flow.png`.")

# ---------------------------------------------------------------------------
# Part 3 — Structured Flow Diagram & Precise Definitions
# ---------------------------------------------------------------------------

_section_header(
    "Part 3 • Flow & Definitions",
    "Step-by-Step Pipeline & Exact Terminology",
    "Every symbol and mathematical guarantee used by IndexFlatIP.",
)

stage1_title = "Embed &amp; L2-Normalize" if artifact.uses_normalization else "Embed (Raw Vectors)"
stage1_body = (
    f"Convert each sentence into a <b>{artifact.dim}-D</b> vector, then divide by its length so every vector sits on the unit sphere (‖v‖₂ = 1)."
    if artifact.uses_normalization
    else f"Convert each sentence into a <b>{artifact.dim}-D</b> vector and keep its original magnitude (no L2 normalization for {selected_metric})."
)
stage1_formula = "vᵢ = xᵢ / ‖xᵢ‖₂" if artifact.uses_normalization else "vᵢ = xᵢ (raw)"
stage4_formula = "argsort(-s)[:K]" if artifact.higher_is_better else "argsort(+d)[:K]"
stage4_dir = "highest" if artifact.higher_is_better else "lowest"

st.markdown(
    f'<div class="vl-flow-grid">'
    f'<div class="vl-flow-card">'
    f'<div class="vl-flow-stage">Stage 1 • Build</div>'
    f'<div class="vl-flow-name">{stage1_title}</div>'
    f'<div class="vl-flow-body">{stage1_body}</div>'
    f'<div class="vl-flow-formula">{stage1_formula}</div>'
    f'</div>'
    f'<div class="vl-flow-card store">'
    f'<div class="vl-flow-stage">Stage 2 • Store</div>'
    f'<div class="vl-flow-name">Flat Contiguous Matrix</div>'
    f'<div class="vl-flow-body">Append vectors sequentially into a single float32 array of shape <b>({artifact.ntotal}, {artifact.dim})</b> inside <b>{artifact.faiss_class}</b>.</div>'
    f'<div class="vl-flow-formula">bytes = N × D × 4</div>'
    f'</div>'
    f'<div class="vl-flow-card query">'
    f'<div class="vl-flow-stage">Stage 3 • Query</div>'
    f'<div class="vl-flow-name">Exhaustive 1-to-All Scan</div>'
    f'<div class="vl-flow-body">Embed query <b>q</b> with the same model and compute <b>{selected_metric}</b> against every stored vector.</div>'
    f'<div class="vl-flow-formula">{metric_meta["formula"]}</div>'
    f'</div>'
    f'<div class="vl-flow-card retrieve">'
    f'<div class="vl-flow-stage">Stage 4 • Retrieve</div>'
    f'<div class="vl-flow-name">Sort &amp; Return Top-K</div>'
    f'<div class="vl-flow-body">Rank all <b>{artifact.ntotal}</b> results and return the <b>K = {search_result.top_k}</b> {stage4_dir} IDs and scores.</div>'
    f'<div class="vl-flow-formula">Top-K = {stage4_formula}</div>'
    f'</div>'
    f'</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="vl-def-grid">
        <div class="vl-def-item"><span class="vl-def-term">Cosine Similarity</span> — Measures angle only (<code>−1</code> to <code>+1</code>). Implemented in FAISS as <code>IndexFlatIP</code> on <b>L2-normalized</b> vectors.</div>
        <div class="vl-def-item"><span class="vl-def-term">Dot Product (IP)</span> — <code>q · v = Σ qⱼvⱼ</code> on <b>raw</b> vectors. Rewards both alignment and larger magnitude (higher = closer).</div>
        <div class="vl-def-item"><span class="vl-def-term">Euclidean (L2)</span> — Straight-line distance <code>√Σ(qⱼ − vⱼ)²</code> via <code>IndexFlatL2</code> (note: FAISS returns squared L2 <code>‖q−v‖²</code>; we take <code>√</code> for display). Lower = closer.</div>
        <div class="vl-def-item"><span class="vl-def-term">L2 Norm ‖x‖₂</span> — Euclidean length <code>sqrt(x₁² + … + xᴅ²)</code>. Used to unit-normalize for Cosine; preserved in Dot Product &amp; L2.</div>
        <div class="vl-def-item"><span class="vl-def-term">N × D Matrix</span> — Flat stores <code>N</code> float32 vectors of length <code>D</code> sequentially with IDs 0 to N−1 (no tree, graph, or compression).</div>
        <div class="vl-def-item"><span class="vl-def-term">Time Complexity</span> — Exhaustive scan costs <code>O(N × D)</code> per query: 100% exact recall, linear slowdown at huge scale.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Part 4 — How It's Built & Stored
# ---------------------------------------------------------------------------

_section_header(
    "Part 4 • Build & Storage",
    "Inside the Flat Matrix & Sample Normalization Math",
    f"Inspect the exact float32 vectors written into FAISS: {artifact.ntotal} rows × {artifact.dim} dims × 4 bytes = {artifact.total_bytes:,} bytes.",
)

st.caption(artifact.corpus_embeddings.note)

build_tab1, build_tab2, build_tab3 = st.tabs(
    ["1. Stored Matrix (N × D)", "2. Trace One Sentence", "3. L2 Normalization Math"]
)

with build_tab1:
    st.markdown(
        "**What this tab shows:** The exact table saved inside FAISS — **one horizontal row per sentence**, "
        f"with all **{artifact.dim} dimensions** side by side. This is the entire index: no tree, no clusters, no graph."
    )
    all_labels = artifact.corpus_embeddings.feature_labels
    mat_df = pd.DataFrame(
        np.round(artifact.stored_vectors, 4),
        columns=all_labels,
    )
    mat_df.insert(0, "Sentence", [t[:52] + ("…" if len(t) > 52 else "") for t in corpus])
    mat_df.insert(0, "ID", list(range(artifact.ntotal)))
    st.dataframe(
        mat_df,
        width="stretch",
        hide_index=True,
    )
    if artifact.dim > 12:
        st.caption(
            f"Showing **all {artifact.dim}** stored float32 columns from `index.reconstruct_n(0, {artifact.ntotal})` "
            f"(scroll horizontally → to inspect `{all_labels[0]}…{all_labels[-1]}`). Build time: {artifact.build_time_ms:.3f} ms."
        )
    else:
        st.caption(
            f"Exact values read directly from FAISS via `index.reconstruct_n(0, {artifact.ntotal})`. Build time: {artifact.build_time_ms:.3f} ms."
        )

with build_tab2:
    st.markdown(
        "**What this tab shows:** A zoomed-in walkthrough of **one single sentence** from Tab 1 — "
        "how raw text turns into numbers, gets reduced to your chosen `D` dimensions, and is prepared for FAISS."
    )
    chosen_build_doc = st.selectbox(
        "Pick one sentence to trace how it becomes a vector:",
        options=list(range(artifact.ntotal)),
        format_func=lambda i: f"Doc {i} — {corpus[i][:68]}",
        key="build_doc_select",
    )
    if artifact.corpus_embeddings.hash_breakdowns is not None:
        hb = artifact.corpus_embeddings.hash_breakdowns[chosen_build_doc]
        st.caption(
            f"**Hashing trace for Doc {chosen_build_doc}:** Each word/bigram is hashed into one of "
            f"**{artifact.dim}** slots (`d0…d{artifact.dim - 1}`). Counts in the same slot are added together."
        )
        feat_df = pd.DataFrame(
            [{"Feature (token / bigram)": f.feature, "Hash Slot": f"d{f.slot}", "Added Count": int(f.raw_value)} for f in hb.features]
        )
        st.dataframe(feat_df, width="stretch", hide_index=True, height=240)
        if hb.collision_slots:
            collision_str = ", ".join(
                f"`d{slot}` ← {feats}" for slot, feats in hb.collision_slots.items()
            )
            st.info(f"**Hash collisions detected** (multiple features share one slot): {collision_str}", icon="💥")
        else:
            st.success("No hash collisions in this sentence.", icon="✅")
    elif artifact.corpus_embeddings.mode == core.EMBEDDING_MINILM:
        emb = artifact.corpus_embeddings
        raw_doc_vec = emb.raw_vectors[chosen_build_doc]
        stored_doc_vec = artifact.stored_vectors[chosen_build_doc]
        doc_raw_norm = float(emb.norms[chosen_build_doc])
        doc_stored_norm = float(np.linalg.norm(stored_doc_vec))

        if emb.is_compressed and emb.reduction_method == core.REDUCTION_PCA and emb.pca_variance_retained is not None:
            reduce_step = f"PCA → {emb.dim}-D ({emb.pca_variance_retained * 100:.1f}% var)"
        elif emb.is_compressed:
            reduce_step = f"Keep first {emb.dim} dims (d0…d{emb.dim - 1})"
        else:
            reduce_step = f"Keep all {emb.native_dim} dims"

        norm_step = (
            f"Divide by ‖x‖₂ = {doc_raw_norm:.4f}"
            if artifact.uses_normalization
            else f"No L2 norm ({selected_metric})"
        )

        st.markdown(
            f'<div class="vl-card" style="padding:0.75rem 1rem; margin-bottom:0.75rem;">'
            f'<div style="font-size:0.74rem; color:#94A3B8; font-weight:700; letter-spacing:0.06em; margin-bottom:0.35rem;">'
            f'TRANSFORMATION PIPELINE FOR DOC {chosen_build_doc}</div>'
            f'<div style="font-size:0.86rem; color:#E2E8F0; line-height:1.6;">'
            f'<b>1. Text</b> &nbsp;→&nbsp; '
            f'<b>2. MiniLM ({emb.native_dim}-D)</b> &nbsp;→&nbsp; '
            f'<b>3. {reduce_step}</b> &nbsp;→&nbsp; '
            f'<b>4. {norm_step}</b> &nbsp;→&nbsp; '
            f'<span style="color:#34D399; font-weight:700;">5. Stored Row Doc {chosen_build_doc}</span>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f"The table below is **Doc {chosen_build_doc}'s single row from Tab 1 (`Stored Matrix`)**, "
            f"flipped **vertically** — so each row is one of the **{emb.dim} dimensions** (`{emb.feature_labels[0]}…{emb.feature_labels[-1]}`), "
            f"making it easy to compare its value **before** and **after** Step 4."
        )

        if artifact.uses_normalization:
            sq_vals = raw_doc_vec ** 2
            sum_sq_doc = float(np.sum(sq_vals))
            shown_n = min(emb.dim, 8)
            sq_terms = " + ".join(f"{float(v):.6f}" for v in sq_vals[:shown_n])
            if emb.dim > shown_n:
                sq_terms += rf" + \dots \; ({emb.dim - shown_n}\text{{ more}})"
            raw_terms = " + ".join(f"({float(v):.4f})^2" for v in raw_doc_vec[:shown_n])
            if emb.dim > shown_n:
                raw_terms += r" + \dots"

            st.markdown(f"**How did we get the divisor `‖x‖₂ = {doc_raw_norm:.4f}`?**")
            st.latex(
                rf"\lVert x \rVert_2 = \sqrt{{{raw_terms}}} = \sqrt{{{sq_terms}}} = \sqrt{{{sum_sq_doc:.6f}}} = {doc_raw_norm:.4f}"
            )
            trace_df = pd.DataFrame(
                {
                    "Dimension": emb.feature_labels,
                    "After Step 3 (raw x[j])": np.round(raw_doc_vec, 4),
                    "Squared (x[j]²)": np.round(sq_vals, 6),
                    "Divisor (‖x‖₂)": [round(doc_raw_norm, 4)] * emb.dim,
                    "Stored in FAISS (x[j] ÷ ‖x‖₂)": np.round(stored_doc_vec, 4),
                }
            )
            st.dataframe(trace_df, width="stretch", hide_index=True, height=300)
            st.caption(
                f"Sum of the **`Squared (x[j]²)`** column = **`{sum_sq_doc:.6f}`** → "
                f"`√{sum_sq_doc:.6f} = {doc_raw_norm:.4f}`. "
                f"Length check after dividing: `‖v‖₂ = {doc_stored_norm:.4f}`."
            )
        else:
            trace_df = pd.DataFrame(
                {
                    "Dimension": emb.feature_labels,
                    "After Step 3 (raw x[j])": np.round(raw_doc_vec, 4),
                    "Stored in FAISS (unchanged)": np.round(stored_doc_vec, 4),
                }
            )
            st.dataframe(trace_df, width="stretch", hide_index=True, height=300)
            st.caption(
                f"**{selected_metric}** keeps raw vector magnitudes, so `Stored == Raw` "
                f"(`‖x‖₂ = {doc_raw_norm:.4f}`). Switch to **Cosine Similarity** to see L2 normalization divide each value by `{doc_raw_norm:.4f}`."
            )

with build_tab3:
    st.markdown(
        "**What this tab shows:** The exact math behind **L2 normalization** — dividing every number in a vector "
        "by the vector's own length (`‖x‖₂`) so the vector has length `1.0`.\n\n"
        "> **Does the query vector get normalized too?** **Yes!** Just like classical ML preprocessing, "
        "in **Cosine Similarity** mode we L2-normalize **both** every stored document vector (`vᵢ / ‖vᵢ‖₂`) "
        "**and** the incoming query vector (`q / ‖q‖₂`). Pick **`Query q`** below to verify it directly."
    )
    norm_options = ["query"] + list(range(artifact.ntotal))
    norm_choice = st.selectbox(
        "Pick a document — or Query q — to verify its L2 normalization:",
        options=norm_options,
        format_func=lambda i: (
            f"Query q — {query_text.strip()[:68]}"
            if i == "query"
            else f"Doc {i} — {corpus[i][:68]}"
        ),
        key="norm_doc_select",
    )
    if norm_choice == "query":
        raw_v = search_result.query_embedding.raw_vectors[0]
        unit_v = search_result.query_embedding.vectors[0]
        l2_norm = float(search_result.query_embedding.norms[0])
        sym = "q"
        label_name = "Query q"
    else:
        raw_v = artifact.corpus_embeddings.raw_vectors[norm_choice]
        unit_v = artifact.corpus_embeddings.vectors[norm_choice]
        l2_norm = float(artifact.corpus_embeddings.norms[norm_choice])
        sym = f"x_{{{norm_choice}}}"
        label_name = f"Doc {norm_choice}"
    sq_vals_t3 = raw_v ** 2
    sum_sq = float(np.sum(sq_vals_t3))
    shown_t3 = min(artifact.dim, 8)
    raw_terms_t3 = " + ".join(f"({float(v):.4f})^2" for v in raw_v[:shown_t3])
    sq_terms_t3 = " + ".join(f"{float(v):.6f}" for v in sq_vals_t3[:shown_t3])
    if artifact.dim > shown_t3:
        raw_terms_t3 += r" + \dots"
        sq_terms_t3 += rf" + \dots \; ({artifact.dim - shown_t3}\text{{ more}})"

    st.latex(
        rf"\lVert {sym} \rVert_2 = \sqrt{{{raw_terms_t3}}} = \sqrt{{{sq_terms_t3}}} = \sqrt{{{sum_sq:.6f}}} = {l2_norm:.4f}"
    )
    norm_df = pd.DataFrame(
        {
            "Dimension": artifact.corpus_embeddings.feature_labels,
            "Raw x[j]": np.round(raw_v, 4),
            "x[j]²": np.round(sq_vals_t3, 6),
            "Normalized v[j] = x[j] / ‖x‖₂": np.round(unit_v, 4),
        }
    )
    st.dataframe(norm_df, width="stretch", hide_index=True, height=300)
    if artifact.uses_normalization:
        st.caption(
            f"Cosine mode stores & searches the L2-normalized vector for **{label_name}** "
            f"(`‖v‖₂ = {float(np.linalg.norm(unit_v)):.6f}`). Both corpus docs and `Query q` are normalized identically."
        )
    else:
        st.caption(
            f"{selected_metric} mode uses the **raw** vector for **{label_name}** (`‖x‖₂ = {l2_norm:.4f}`). "
            "Switch to **Cosine Similarity** in the sidebar to normalize both corpus docs and `Query q` to length `1.0`."
        )

# ---------------------------------------------------------------------------
# Part 5 — Querying & Retrieval Walkthrough
# ---------------------------------------------------------------------------

_section_header(
    "Part 5 • Query & Retrieval",
    f"Search Execution & Worked {metric_meta['score_label']}",
    f"When the query arrives, {artifact.faiss_class} compares q against every stored vector using {selected_metric}, sorts, and returns Top-K.",
)

res_col, math_col = st.columns([1.08, 1.0], gap="large")

with res_col:
    st.markdown(f"**Ranked Results** *(query searched in {search_result.search_time_ms:.3f} ms — illustrative only)*")
    top_set = set(search_result.returned_ids)
    for rank, doc_id in enumerate(search_result.ranked_ids, start=1):
        score = float(search_result.all_scores[doc_id])
        topic = topics[doc_id]
        color = core.stable_color_hash(topic)
        is_hit = doc_id in top_set
        card_class = "vl-hit-card" if is_hit else "vl-miss-card"
        hit_badge = (
            '<span class="vl-badge" style="background:rgba(52,211,153,0.18);color:#34D399;border:1px solid rgba(52,211,153,0.4);">TOP-K</span>'
            if is_hit
            else ""
        )
        score_color = "#34D399" if is_hit else "#94A3B8"
        card_html = (
            f'<div class="{card_class}">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.25rem;">'
            f'<div>'
            f'<span style="font-weight:700;color:#F8FAFC;">#{rank} · Doc {doc_id}</span>'
            f'<span class="vl-badge" style="background:rgba(255,255,255,0.06);color:{color};border:1px solid {color}55;margin-left:0.35rem;">{topic}</span>'
            f'{hit_badge}'
            f'</div>'
            f'<span class="mono" style="font-weight:700;color:{score_color};">{score:.4f}</span>'
            f'</div>'
            f'<div style="font-size:0.86rem;color:#CBD5E1;">{corpus[doc_id]}</div>'
            f'</div>'
        )
        st.markdown(card_html, unsafe_allow_html=True)

with math_col:
    pair_doc_id = st.selectbox(
        "Worked calculation for query vs:",
        options=search_result.ranked_ids,
        index=0,
        format_func=lambda i: f"Doc {i} ({metric_meta['score_label']} {search_result.all_scores[i]:.4f}) — {corpus[i][:42]}",
    )

    pair = core.compute_pair_calculation(
        query_text=query_text.strip(),
        query_vec=active_query_vec,
        query_raw_norm=float(search_result.query_embedding.norms[0]),
        doc_id=pair_doc_id,
        doc_text=corpus[pair_doc_id],
        doc_vec=artifact.stored_vectors[pair_doc_id],
        doc_raw_norm=float(artifact.corpus_embeddings.norms[pair_doc_id]),
        feature_labels=artifact.corpus_embeddings.feature_labels,
        metric=selected_metric,
        max_dims_shown=12,
    )

    if selected_metric == core.METRIC_L2:
        sq = pair.squared_l2 or 0.0
        st.latex(
            rf"d(q, v_{{{pair.doc_id}}}) = \sqrt{{\sum_{{j=0}}^{{{artifact.dim - 1}}} (q_j - v_{{{pair.doc_id},j}})^2}} = \sqrt{{{sq:.4f}}} = {pair.score:.4f}"
        )
        pair_df = pd.DataFrame(
            {
                "Dim": pair.feature_labels,
                "Query q[j]": np.round(pair.q_vals, 4),
                f"Doc {pair.doc_id} v[j]": np.round(pair.d_vals, 4),
                "Diff (q−v)": np.round(pair.diffs, 4),
                "(q−v)²": np.round(pair.contributions, 4),
            }
        )
        st.dataframe(pair_df, width="stretch", hide_index=True)
        sum_shown = float(np.sum(pair.contributions))
        if pair.is_subset:
            st.caption(
                f"Showing 12 largest squared-diff dimensions (subtotal `{sum_shown:.4f}`). "
                f"Full squared L2 = `{sq:.4f}` → Euclidean distance = `{pair.score:.4f}`."
            )
        else:
            st.caption(
                f"Exact squared L2 = `{sum_shown:.4f}` → `√{sum_shown:.4f} = {pair.score:.4f}`, "
                f"matching FAISS `IndexFlatL2` (`{search_result.all_scores[pair.doc_id]:.4f}`)."
            )
    else:
        st.latex(
            rf"q \cdot v_{{{pair.doc_id}}} = \sum_{{j=0}}^{{{artifact.dim - 1}}} q_j \cdot v_{{{pair.doc_id},j}} = {pair.score:.4f}"
        )
        pair_df = pd.DataFrame(
            {
                "Dim": pair.feature_labels,
                "Query q[j]": np.round(pair.q_vals, 4),
                f"Doc {pair.doc_id} v[j]": np.round(pair.d_vals, 4),
                "Product q[j] × v[j]": np.round(pair.contributions, 4),
            }
        )
        st.dataframe(pair_df, width="stretch", hide_index=True)
        sum_shown = float(np.sum(pair.contributions))
        if pair.is_subset:
            st.caption(
                f"Showing 12 highest-impact dimensions (subtotal `{sum_shown:.4f}`). "
                f"Full {artifact.dim}-D {metric_meta['score_label']} = `{pair.score:.4f}` (cosine = `{pair.cosine_similarity:.4f}`)."
            )
        elif selected_metric == core.METRIC_DOT:
            st.caption(
                f"Raw dot product = `{sum_shown:.4f}` (raw norms: `‖q‖={pair.q_norm:.3f}`, `‖v‖={pair.d_norm:.3f}`; "
                f"normalized cosine would be `{pair.cosine_similarity:.4f}`)."
            )
        else:
            st.caption(
                f"Exact sum of all {artifact.dim} products = `{sum_shown:.4f}` — matches FAISS score "
                f"`{search_result.all_scores[pair.doc_id]:.4f}` and cosine similarity `{pair.cosine_similarity:.4f}`."
            )

    if selected_mode != core.EMBEDDING_MINILM:
        st.info(
            "**Why might 'puppy' miss 'dog' here?** `HashingVectorizer` matches exact words/bigrams. "
            "Switch to **Semantic Search (all-MiniLM-L6-v2)** in the sidebar to see meaning-based matching.",
            icon="💡",
        )

with st.expander("Compare Cosine vs. Dot Product vs. Euclidean (L2) side-by-side", expanded=False):
    compare_rows: list[dict[str, Any]] = []
    cmp_results: dict[str, tuple[core.FlatIndexArtifact, core.FlatSearchResult]] = {}
    for m in core.METRIC_OPTIONS:
        m_art = core.build_flat_index(
            corpus,
            mode=selected_mode,
            target_dim=target_dim,
            reduction_method=reduction_method,
            metric=m,
        )
        m_res = core.search_flat_index(m_art, query_text=query_text.strip(), top_k=artifact.ntotal)
        cmp_results[m] = (m_art, m_res)

    cos_ids = cmp_results[core.METRIC_COSINE][1].ranked_ids
    cos_scores = cmp_results[core.METRIC_COSINE][1].all_scores
    dot_ids = cmp_results[core.METRIC_DOT][1].ranked_ids
    dot_scores = cmp_results[core.METRIC_DOT][1].all_scores
    l2_ids = cmp_results[core.METRIC_L2][1].ranked_ids
    l2_scores = cmp_results[core.METRIC_L2][1].all_scores

    for r in range(min(5, artifact.ntotal)):
        compare_rows.append(
            {
                "Rank": f"#{r + 1}",
                "Cosine (higher = closer)": f"Doc {cos_ids[r]} ({cos_scores[cos_ids[r]]:.3f})",
                "Dot Product (higher = closer)": f"Doc {dot_ids[r]} ({dot_scores[dot_ids[r]]:.3f})",
                "Euclidean L2 (lower = closer)": f"Doc {l2_ids[r]} ({l2_scores[l2_ids[r]]:.3f})",
            }
        )
    st.dataframe(pd.DataFrame(compare_rows), width="stretch", hide_index=True)
    st.caption(
        "Notice how **Dot Product** and **Euclidean (L2)** can reorder results compared to **Cosine** "
        "whenever sentence vectors have different raw lengths (`‖x‖₂`)."
    )

# ---------------------------------------------------------------------------
# Part 6 — Interactive Plotly Visualizations
# ---------------------------------------------------------------------------

_section_header(
    "Part 6 • Interactive Visualizations",
    "Explore Scores, Semantic Geometry & Stored Vectors",
    "Every chart renders live from the actual FAISS vectors and active metric scores.",
)

viz_col1, viz_col2 = st.columns([1.0, 1.15], gap="large")

with viz_col1:
    bar_fig = make_similarity_bar_chart(corpus, topics, artifact, search_result)
    st.plotly_chart(bar_fig, width="stretch")

with viz_col2:
    pca_data = core.compute_pca_projection(
        artifact.stored_vectors,
        active_query_vec,
    )
    pca_fig = make_pca_map_chart(corpus, topics, query_text.strip(), pca_data, search_result)
    st.plotly_chart(pca_fig, width="stretch")
    st.caption(
        "Projection note: 2D PCA is fitted on corpus vectors for visual intuition only. "
        f"Actual FAISS search always runs in full **{artifact.dim}-D** space."
    )

heatmap_fig, is_hm_subset = make_vector_heatmap(artifact, active_query_vec)
st.plotly_chart(heatmap_fig, width="stretch")
if is_hm_subset:
    st.caption("Showing the 16 highest-variance dimensions out of 384 for readability.")

# ---------------------------------------------------------------------------
# Part 7 — Runnable Python Code & Live Output
# ---------------------------------------------------------------------------

_section_header(
    "Part 7 • Code & Live Output",
    "Build & Search This Exact Index in Python",
    "Copy-ready code synced to your current sidebar settings, alongside the real output from this run.",
)

if selected_mode == core.EMBEDDING_MINILM:
    if artifact.corpus_embeddings.is_compressed and artifact.corpus_embeddings.reduction_method == core.REDUCTION_PCA:
        embed_snippet = (
            f"from sentence_transformers import SentenceTransformer\n"
            f"from sklearn.decomposition import PCA\n\n"
            f"model = SentenceTransformer('{core.MINILM_MODEL_NAME}')\n"
            f"raw_docs = model.encode(sentences, convert_to_numpy=True).astype('float32')\n"
            f"pca = PCA(n_components={artifact.dim}, random_state=42)\n"
            f"vectors = pca.fit_transform(raw_docs).astype('float32')\n"
            f"raw_q = model.encode([query], convert_to_numpy=True).astype('float32')\n"
            f"q_vec = pca.transform(raw_q).astype('float32')"
        )
    elif artifact.corpus_embeddings.is_compressed:
        embed_snippet = (
            f"from sentence_transformers import SentenceTransformer\n\n"
            f"model = SentenceTransformer('{core.MINILM_MODEL_NAME}')\n"
            f"vectors = model.encode(sentences, convert_to_numpy=True)[:, :{artifact.dim}].astype('float32')\n"
            f"q_vec = model.encode([query], convert_to_numpy=True)[:, :{artifact.dim}].astype('float32')"
        )
    else:
        embed_snippet = (
            f"from sentence_transformers import SentenceTransformer\n\n"
            f"model = SentenceTransformer('{core.MINILM_MODEL_NAME}')\n"
            f"vectors = model.encode(sentences, convert_to_numpy=True).astype('float32')\n"
            f"q_vec = model.encode([query], convert_to_numpy=True).astype('float32')"
        )
else:
    embed_snippet = (
        f"from sklearn.feature_extraction.text import HashingVectorizer\n\n"
        f"vec = HashingVectorizer(n_features={artifact.dim}, ngram_range=(1, 2),\n"
        f"                        norm=None, alternate_sign=False, lowercase=True)\n"
        f"vectors = vec.transform(sentences).toarray().astype('float32')\n"
        f"q_vec = vec.transform([query]).toarray().astype('float32')"
    )

norm_snippet = (
    "\n# L2-normalize so inner product equals cosine similarity\n"
    "faiss.normalize_L2(vectors)\n"
    "faiss.normalize_L2(q_vec)\n"
    if artifact.uses_normalization
    else "\n# Keeping raw (unnormalized) vectors for this metric\n"
)

post_score_snippet = (
    "distances = np.sqrt(np.maximum(0.0, raw_scores))  # sqrt of squared L2\n"
    if selected_metric == core.METRIC_L2
    else "distances = raw_scores  # inner product\n"
)

python_code = (
    f"import faiss\n"
    f"import numpy as np\n\n"
    f"sentences = {corpus!r}\n"
    f"query = {query_text.strip()!r}\n\n"
    f"# 1. Embed text -> float32 vectors of shape ({artifact.ntotal}, {artifact.dim})\n"
    f"{embed_snippet}\n"
    f"{norm_snippet}\n"
    f"# 2. Build & store Flat index ({artifact.total_bytes:,} raw bytes)\n"
    f"index = faiss.{artifact.faiss_class}({artifact.dim})\n"
    f"index.add(vectors)\n"
    f"print(f'ntotal={{index.ntotal}}, d={{index.d}}')\n\n"
    f"# 3. Search top-{search_result.top_k} exact matches\n"
    f"raw_scores, indices = index.search(q_vec, k={search_result.top_k})\n"
    f"{post_score_snippet}"
    f"for rank, (doc_id, score) in enumerate(zip(indices[0], distances[0]), 1):\n"
    f"    print(f'#{{rank}} Doc {{doc_id}} | score={{score:.4f}} | {{sentences[doc_id]}}')"
)

output_lines = [
    f"ntotal={artifact.ntotal}, d={artifact.dim}",
]
for rank, (doc_id, score) in enumerate(
    zip(search_result.returned_ids, search_result.returned_scores), start=1
):
    output_lines.append(f"#{rank} Doc {doc_id} | score={score:.4f} | {corpus[doc_id]}")
live_output = "\n".join(output_lines)

code_col, out_col = st.columns([1.28, 1.0], gap="large")
with code_col:
    st.markdown("**Python code (matches active controls)**")
    st.code(python_code, language="python")
with out_col:
    st.markdown("**Live output from this exact run**")
    st.code(live_output, language="text")
    st.caption(
        f"Index class: `{artifact.faiss_class}` · Metric: **{selected_metric}** · "
        f"Raw vector bytes: `{artifact.ntotal} × {artifact.dim} × 4 = {artifact.total_bytes:,} B`"
    )

# ---------------------------------------------------------------------------
# Bonus — Scaling Calculator & Key Takeaways
# ---------------------------------------------------------------------------

_section_header(
    "Bridge to Approximate Indexes",
    "Why Can't We Use Flat Forever?",
    "Drag N to feel how Flat's exact O(N × D) scan scales in memory and per-query work.",
)

scale_options = [10_000, 100_000, 1_000_000, 10_000_000, 100_000_000]
scale_labels = {
    10_000: "10K vectors",
    100_000: "100K vectors",
    1_000_000: "1M vectors",
    10_000_000: "10M vectors",
    100_000_000: "100M vectors",
}
chosen_n = st.select_slider(
    "Hypothetical corpus size (N) at your current dimension D",
    options=scale_options,
    value=1_000_000,
    format_func=lambda n: scale_labels[n],
)
raw_bytes_scaled = chosen_n * artifact.dim * 4
ops_per_query = chosen_n * artifact.dim
ram_str = (
    f"{raw_bytes_scaled / (1024 ** 3):.2f} GB"
    if raw_bytes_scaled >= 1024 ** 3
    else f"{raw_bytes_scaled / (1024 ** 2):.1f} MB"
)
ops_str = (
    f"{ops_per_query / 1e9:.2f} B ops"
    if ops_per_query >= 1e9
    else f"{ops_per_query / 1e6:.1f} M ops"
)

st.markdown(
    f'<div class="vl-kpi-grid" style="grid-template-columns: repeat(3, minmax(0, 1fr));">'
    f'<div class="vl-kpi-card"><div class="vl-kpi-label">Raw Matrix RAM (D = {artifact.dim})</div>'
    f'<div class="vl-kpi-value">{ram_str}</div>'
    f'<div class="vl-kpi-foot">{chosen_n:,} × {artifact.dim} × 4 bytes</div></div>'
    f'<div class="vl-kpi-card"><div class="vl-kpi-label">Work per Single Query</div>'
    f'<div class="vl-kpi-value">{ops_str}</div>'
    f'<div class="vl-kpi-foot">Multiply-adds for every search</div></div>'
    f'<div class="vl-kpi-card"><div class="vl-kpi-label">Exact Recall</div>'
    f'<div class="vl-kpi-value">100%</div>'
    f'<div class="vl-kpi-foot">Zero shortcuts • O(N × D)</div></div>'
    f'</div>',
    unsafe_allow_html=True,
)
st.caption(
    "Illustrative estimates for raw float32 vectors only (no OS/index overhead). "
    "This linear wall is exactly why **IVF** (clustered lists), **HNSW** (graphs), and **LSH** (binary codes) exist!"
)

st.markdown("#### Key Takeaways & Common Gotchas")
st.markdown(
    '<div class="vl-def-grid">'
    '<div class="vl-def-item"><span class="vl-def-term">No IndexFlatCosine</span> — FAISS computes cosine similarity using <code>IndexFlatIP</code> on <b>L2-normalized</b> vectors.</div>'
    '<div class="vl-def-item"><span class="vl-def-term">IndexFlatL2 returns L2²</span> — FAISS returns <b>squared</b> Euclidean distance <code>‖q − v‖²</code>; we take <code>√</code> only for human-friendly display.</div>'
    '<div class="vl-def-item"><span class="vl-def-term">PCA vs. Truncate</span> — PCA captures max variance per dim but caps at <code>min(N, 384)</code>. Truncation slices <code>d0…d{D−1}</code> for any <code>D ≤ 384</code>.</div>'
    '<div class="vl-def-item"><span class="vl-def-term">100% Recall Baseline</span> — Flat has zero training and zero approximation. It is the gold-standard baseline we compare approximate indexes against.</div>'
    '</div>',
    unsafe_allow_html=True,
)
