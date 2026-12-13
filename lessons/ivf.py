"""IVF Flat (IndexIVFFlat) — 7-Part Interactive Lesson for VectorVision."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.decomposition import PCA
import streamlit as st

import core

IVF_HERO_IMAGE_PATH = Path(__file__).resolve().parent.parent / "assets" / "ivf_index_flow.png"

CLUSTER_PALETTE = [
    "#22D3EE",
    "#A78BFA",
    "#F59E0B",
    "#34D399",
    "#FB7185",
    "#60A5FA",
    "#E879F9",
    "#FACC15",
]

PLOTLY_BASE_LAYOUT: dict[str, Any] = {
    "paper_bgcolor": "rgba(15, 23, 42, 0.55)",
    "plot_bgcolor": "rgba(7, 11, 22, 0.65)",
    "font": {"family": "Inter, sans-serif", "color": "#E2E8F0", "size": 12},
    "margin": {"l": 48, "r": 24, "t": 46, "b": 46},
}


def _cluster_color(cid: int) -> str:
    return CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)]


def _section_header(step_label: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="vl-section-header">'
        f'<div class="vl-step-pill">{step_label}</div>'
        f'<div class="vl-section-title">{title}</div>'
        f'<p class="vl-section-desc">{description}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _make_centroid_bar_chart(
    artifact: core.IVFIndexArtifact,
    search_result: core.IVFSearchResult,
) -> go.Figure:
    meta = core.METRIC_METADATA[artifact.metric]
    score_label = str(meta["score_label"])
    direction = "higher is closer" if artifact.higher_is_better else "lower is closer"

    ranked = search_result.centroid_ranked_ids
    probed_set = set(search_result.probed_list_ids)

    labels = [f"C{cid} ({len(artifact.list_members[cid])} docs)" for cid in ranked][::-1]
    scores = [float(search_result.centroid_scores[cid]) for cid in ranked][::-1]
    colors = ["#34D399" if cid in probed_set else "#334155" for cid in ranked][::-1]
    hovers = [
        f"<b>Centroid C{cid}</b> ({'PROBED' if cid in probed_set else 'SKIPPED'})"
        f"<br>Docs in list: {artifact.list_members[cid]}"
        f"<br><b>{score_label}:</b> {search_result.centroid_scores[cid]:.4f}"
        for cid in ranked
    ][::-1]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(226,232,240,0.22)", width=1)),
            text=[f"{s:.3f}" for s in scores],
            textposition="outside",
            hovertext=hovers,
            hoverinfo="text",
        )
    )
    if 0 < search_result.nprobe < len(ranked):
        cutoff = float(search_result.centroid_scores[ranked[search_result.nprobe - 1]])
        fig.add_vline(
            x=cutoff,
            line_dash="dash",
            line_color="#22D3EE",
            line_width=1.5,
            annotation_text=f"nprobe={search_result.nprobe}",
            annotation_position="top right",
            annotation_font_color="#22D3EE",
        )

    max_s = max(scores) if scores else 1.0
    min_s = min(scores) if scores else 0.0
    x_low = 0.0 if (not artifact.higher_is_better or min_s >= 0.0) else min_s - 0.12
    x_high = max(max_s * 1.18, max_s + 0.16, 0.35)
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=f"Stage 3 • Centroid Routing ({artifact.nlist} centroids checked)",
        xaxis_title=f"{score_label} ({direction})",
        xaxis=dict(range=[x_low, x_high], gridcolor="rgba(148,163,184,0.12)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.08)"),
        height=max(300, 48 * artifact.nlist + 95),
        showlegend=False,
    )
    return fig


def _make_ivf_pca_chart(
    artifact: core.IVFIndexArtifact,
    search_result: core.IVFSearchResult,
    corpus: list[str],
    query_text: str,
) -> tuple[go.Figure, float]:
    n_samples, n_features = artifact.stored_vectors.shape
    if n_samples < 2 or n_features < 2:
        docs_2d = np.zeros((n_samples, 2), dtype=np.float32)
        centroids_2d = np.zeros((artifact.nlist, 2), dtype=np.float32)
        query_2d = np.zeros(2, dtype=np.float32)
        rx, ry = 0.0, 0.0
    else:
        pca = PCA(n_components=2, random_state=42)
        docs_2d = pca.fit_transform(artifact.stored_vectors).astype(np.float32)
        centroids_2d = pca.transform(artifact.centroids).astype(np.float32)
        query_2d = pca.transform(search_result.query_vector.reshape(1, -1))[0].astype(np.float32)
        rx = float(pca.explained_variance_ratio_[0])
        ry = float(pca.explained_variance_ratio_[1])

    probed_set = set(search_result.probed_list_ids)
    top_set = set(search_result.returned_ids)

    fig = go.Figure()

    # Rays from Query to centroids (solid glowing for probed, faint dotted for skipped)
    for cid in range(artifact.nlist):
        is_probed = cid in probed_set
        fig.add_trace(
            go.Scatter(
                x=[float(query_2d[0]), float(centroids_2d[cid, 0])],
                y=[float(query_2d[1]), float(centroids_2d[cid, 1])],
                mode="lines",
                line=dict(
                    color="rgba(52, 211, 153, 0.78)" if is_probed else "rgba(148, 163, 184, 0.22)",
                    width=2.4 if is_probed else 1.0,
                    dash="solid" if is_probed else "dot",
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Doc points grouped by assigned cluster
    for cid in range(artifact.nlist):
        members = artifact.list_members.get(cid, [])
        if not members:
            continue
        color = _cluster_color(cid)
        is_probed = cid in probed_set
        fig.add_trace(
            go.Scatter(
                x=[float(docs_2d[i, 0]) for i in members],
                y=[float(docs_2d[i, 1]) for i in members],
                mode="markers+text",
                name=f"List C{cid}{' (probed)' if is_probed else ' (skipped)'}",
                text=[f"D{i}" for i in members],
                textposition="top center",
                textfont=dict(size=10, color="#F8FAFC" if is_probed else "#94A3B8"),
                marker=dict(
                    size=[18 if i in top_set else (12 if is_probed else 9) for i in members],
                    color=color,
                    opacity=1.0 if is_probed else 0.42,
                    line=dict(
                        color=["#34D399" if i in top_set else "#0F172A" for i in members],
                        width=[3.2 if i in top_set else 1.4 for i in members],
                    ),
                ),
                hovertext=[
                    f"<b>Doc {i}</b> · List C{cid} ({'PROBED' if is_probed else 'SKIPPED'})"
                    f"{' · TOP-K' if i in top_set else ''}<br>{corpus[i]}"
                    for i in members
                ],
                hoverinfo="text",
            )
        )

    # Centroids as diamonds
    for cid in range(artifact.nlist):
        is_probed = cid in probed_set
        fig.add_trace(
            go.Scatter(
                x=[float(centroids_2d[cid, 0])],
                y=[float(centroids_2d[cid, 1])],
                mode="markers+text",
                name=f"Centroid C{cid}",
                text=[f"C{cid}"],
                textposition="bottom center",
                textfont=dict(size=11, color="#34D399" if is_probed else "#CBD5E1"),
                marker=dict(
                    size=17,
                    symbol="diamond",
                    color=_cluster_color(cid),
                    line=dict(color="#34D399" if is_probed else "#F8FAFC", width=2.4 if is_probed else 1.4),
                ),
                hovertext=[
                    f"<b>Centroid C{cid}</b> ({len(artifact.list_members[cid])} docs)<br>"
                    f"Status: {'PROBED' if is_probed else 'SKIPPED'}"
                ],
                hoverinfo="text",
                showlegend=False,
            )
        )

    # Query star
    fig.add_trace(
        go.Scatter(
            x=[float(query_2d[0])],
            y=[float(query_2d[1])],
            mode="markers+text",
            name="Query q",
            text=["Query"],
            textposition="bottom center",
            textfont=dict(size=12, color="#22D3EE"),
            marker=dict(size=21, symbol="star", color="#22D3EE", line=dict(color="#F8FAFC", width=1.6)),
            hovertext=[f"<b>Query q</b><br>{query_text}"],
            hoverinfo="text",
        )
    )

    total_var = rx + ry
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=f"2D PCA Cluster Map ({total_var*100:.1f}% variance shown)",
        xaxis=dict(title=f"PC1 ({rx*100:.1f}% var)", gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.2)"),
        yaxis=dict(title=f"PC2 ({ry*100:.1f}% var)", gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.2)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        height=450,
    )
    return fig, total_var


def _make_grouped_heatmap(
    artifact: core.IVFIndexArtifact,
    search_result: core.IVFSearchResult,
) -> tuple[go.Figure, bool]:
    # Order docs by cluster: probed clusters first, then skipped clusters
    ordered_ids: list[int] = []
    row_labels: list[str] = []
    for cid in search_result.probed_list_ids:
        for doc_id in artifact.list_members.get(cid, []):
            ordered_ids.append(doc_id)
            row_labels.append(f"C{cid} · D{doc_id} ✓")
    for cid in search_result.skipped_list_ids:
        for doc_id in artifact.list_members.get(cid, []):
            ordered_ids.append(doc_id)
            row_labels.append(f"C{cid} · D{doc_id} (skip)")

    grouped_mat = artifact.stored_vectors[ordered_ids]
    c_slice, q_slice, labels, is_subset = core.select_heatmap_dims(
        grouped_mat,
        search_result.query_vector,
        artifact.corpus_embeddings.feature_labels,
        max_dims=16,
    )
    matrix = np.vstack([c_slice, q_slice.reshape(1, -1)])
    all_rows = row_labels + ["Query q"]
    show_text = matrix.shape[1] <= 12

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=labels,
            y=all_rows,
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
        title=f"Vectors Grouped by Inverted List ({artifact.ntotal} × {artifact.dim}){subtitle}",
        xaxis=dict(title="Vector Dimension"),
        yaxis=dict(autorange="reversed"),
        height=max(320, 32 * (artifact.ntotal + 1) + 95),
    )
    return fig, is_subset


def render_ivf_lesson(
    selected_mode: str,
    selected_metric: str,
    target_dim: int | None,
    reduction_method: str,
    top_k: int,
    nlist: int,
    nprobe: int,
    show_exact_baseline: bool,
) -> None:
    """Render the full 7-part IVF Flat (IndexIVFFlat) lesson."""
    metric_meta = core.METRIC_METADATA[selected_metric]
    faiss_metric_const = (
        "faiss.METRIC_L2" if selected_metric == core.METRIC_L2 else "faiss.METRIC_INNER_PRODUCT"
    )
    quantizer_cls = "IndexFlatL2" if selected_metric == core.METRIC_L2 else "IndexFlatIP"

    # Hero Header
    st.markdown('<span class="vl-kicker">Index Lesson 02 • Clustered Approximate Search</span>', unsafe_allow_html=True)
    st.markdown('<h1 class="vl-hero-title">IVF Flat Index (IndexIVFFlat)</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="vl-hero-sub">Instead of scanning <strong>every</strong> vector like Flat, '
        'IVF groups vectors into <strong>nlist</strong> k-means clusters (<em>inverted lists</em>). '
        'When a query arrives, it checks the centroids first and scans <strong>only the closest '
        'nprobe lists</strong> — trading a bit of recall for major speedups at scale.</p>',
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # Part 1 — Curated Sample Corpus & Query
    # -----------------------------------------------------------------------
    _section_header(
        "Part 1 • Data & Query",
        "Curated Sample Corpus & Search Query",
        "Edit sentences or load the 16-sentence preset to see fuller inverted list buckets.",
    )

    q_col, info_col = st.columns([3, 1.35])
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
            height=220,
            label_visibility="collapsed",
        )

    corpus = [line.strip() for line in st.session_state.corpus_text.splitlines() if line.strip()]
    if not corpus:
        st.error("Add at least one sentence to the corpus to build the IVF index.")
        return
    if not query_text.strip():
        st.error("Enter a search query to run IVF retrieval.")
        return

    try:
        artifact = core.build_ivf_index(
            corpus,
            mode=selected_mode,
            nlist=nlist,
            target_dim=target_dim,
            reduction_method=reduction_method,
            metric=selected_metric,
        )
        search_result = core.search_ivf_index(
            artifact,
            query_text=query_text.strip(),
            top_k=top_k,
            nprobe=nprobe,
        )
    except core.ZeroVectorError as exc:
        st.error(str(exc), icon="🚫")
        return
    except RuntimeError as exc:
        st.error(str(exc), icon="⚠️")
        return

    scanned = len(search_result.probed_doc_ids)
    skipped = artifact.ntotal - scanned
    scan_pct = (scanned / artifact.ntotal) * 100.0 if artifact.ntotal else 0.0

    st.markdown(
        f'<div class="vl-kpi-grid">'
        f'<div class="vl-kpi-card"><div class="vl-kpi-label">Clusters (nlist)</div>'
        f'<div class="vl-kpi-value">{artifact.nlist}</div>'
        f'<div class="vl-kpi-foot">k-means centroids C0…C{artifact.nlist - 1}</div></div>'
        f'<div class="vl-kpi-card"><div class="vl-kpi-label">Probed Lists (nprobe)</div>'
        f'<div class="vl-kpi-value">{search_result.nprobe} / {artifact.nlist}</div>'
        f'<div class="vl-kpi-foot">Skipping {len(search_result.skipped_list_ids)} list(s)</div></div>'
        f'<div class="vl-kpi-card"><div class="vl-kpi-label">Vectors Scanned</div>'
        f'<div class="vl-kpi-value">{scanned} / {artifact.ntotal}</div>'
        f'<div class="vl-kpi-foot">{scan_pct:.0f}% scanned · {skipped} skipped</div></div>'
        f'<div class="vl-kpi-card"><div class="vl-kpi-label">Payload Memory</div>'
        f'<div class="vl-kpi-value">{artifact.total_bytes:,} B</div>'
        f'<div class="vl-kpi-foot">Centroids + vectors + IDs</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if artifact.ntotal < 16:
        st.caption(
            "Teaching note: A tiny corpus is great for inspecting every centroid and doc by hand; "
            "real production IVF trains on thousands–millions of vectors."
        )

    # -----------------------------------------------------------------------
    # Part 2 — Hero Algorithm Image
    # -----------------------------------------------------------------------
    _section_header(
        "Part 2 • Visual Overview",
        "How IVF Flat Works at a Glance",
        "End-to-end visual flow: k-means training → inverted lists → centroid probing → Top-K retrieval.",
    )
    if IVF_HERO_IMAGE_PATH.exists():
        st.markdown('<div class="vl-card" style="padding:0.75rem;">', unsafe_allow_html=True)
        st.image(
            str(IVF_HERO_IMAGE_PATH),
            caption="IVF Flat (IndexIVFFlat): Train k-means centroids → Assign docs to inverted lists → Probe only top nprobe lists → Return Top-K.",
            width="stretch",
        )
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("Hero diagram image not found at `assets/ivf_index_flow.png`.")

    # -----------------------------------------------------------------------
    # Part 3 — Flow Diagram & Precise Definitions
    # -----------------------------------------------------------------------
    _section_header(
        "Part 3 • Flow & Definitions",
        "Step-by-Step Pipeline & Exact IVF Terminology",
        "Every new concept introduced by IndexIVFFlat on top of Flat.",
    )

    st.markdown(
        f'<div class="vl-flow-grid">'
        f'<div class="vl-flow-card">'
        f'<div class="vl-flow-stage">Stage 1 • Train</div>'
        f'<div class="vl-flow-name">k-means Centroids</div>'
        f'<div class="vl-flow-body">Run k-means on training vectors to learn <b>nlist = {artifact.nlist}</b> representative centroids (<code>C0…C{artifact.nlist - 1}</code>).</div>'
        f'<div class="vl-flow-formula">index.train(vectors)</div>'
        f'</div>'
        f'<div class="vl-flow-card store">'
        f'<div class="vl-flow-stage">Stage 2 • Store</div>'
        f'<div class="vl-flow-name">Inverted Lists</div>'
        f'<div class="vl-flow-body">Assign each vector to its nearest centroid and store the raw float32 vector + int64 Doc ID inside that cluster\'s list.</div>'
        f'<div class="vl-flow-formula">list[c] = [(id, v), …]</div>'
        f'</div>'
        f'<div class="vl-flow-card query">'
        f'<div class="vl-flow-stage">Stage 3 • Probe</div>'
        f'<div class="vl-flow-name">Route via Centroids</div>'
        f'<div class="vl-flow-body">Compare query <b>q</b> against all <b>{artifact.nlist}</b> centroids and select the closest <b>nprobe = {search_result.nprobe}</b> lists to visit.</div>'
        f'<div class="vl-flow-formula">probed = top-{search_result.nprobe}(q, C)</div>'
        f'</div>'
        f'<div class="vl-flow-card retrieve">'
        f'<div class="vl-flow-stage">Stage 4 • Retrieve</div>'
        f'<div class="vl-flow-name">Scan Probed Only</div>'
        f'<div class="vl-flow-body">Score only the <b>{scanned}</b> vectors inside the probed lists (skipping <b>{skipped}</b>) and return Top-K = {search_result.top_k}.</div>'
        f'<div class="vl-flow-formula">O(nlist·D + probed·D)</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="vl-def-grid">'
        '<div class="vl-def-item"><span class="vl-def-term">nlist</span> — Number of Voronoi clusters (centroids) learned by k-means. More lists = smaller buckets, faster search if <code>nprobe</code> stays small.</div>'
        '<div class="vl-def-item"><span class="vl-def-term">nprobe</span> — Number of closest inverted lists searched per query. <code>nprobe = 1</code> is fastest; <code>nprobe = nlist</code> checks everything (100% recall).</div>'
        '<div class="vl-def-item"><span class="vl-def-term">Centroid Cⱼ</span> — The average representative vector of cluster <code>j</code>. Stored inside the coarse <b>quantizer</b> (<code>IndexFlatIP</code> or <code>IndexFlatL2</code>).</div>'
        '<div class="vl-def-item"><span class="vl-def-term">Inverted List</span> — A bucket holding the full float32 vectors + int64 IDs assigned to one centroid (hence <i>IVFFlat</i> = Inverted File + uncompressed Flat vectors).</div>'
        '<div class="vl-def-item"><span class="vl-def-term">Boundary Miss</span> — If a query sits near a cluster edge, its true nearest neighbor might live in a <i>skipped</i> neighbor list. Raising <code>nprobe</code> fixes this.</div>'
        '<div class="vl-def-item"><span class="vl-def-term">Recall@K</span> — Fraction of the exact Flat Top-K IDs that IVF successfully found inside its probed lists.</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # Part 4 — Build & Storage
    # -----------------------------------------------------------------------
    _section_header(
        "Part 4 • Build & Storage",
        "Inside the Centroids & Inverted Lists",
        f"Exact k-means centroids and list membership read directly from FAISS ({artifact.ntotal} docs across {artifact.nlist} lists).",
    )
    st.caption(artifact.corpus_embeddings.note)

    b_tab1, b_tab2, b_tab3 = st.tabs(
        ["1. Inverted Lists (Buckets)", "2. Centroid Matrix (nlist × D)", "3. Storage Breakdown"]
    )

    with b_tab1:
        st.markdown(
            "**What this tab shows:** Every inverted list bucket (`C0…C{nlist-1}`) and which exact "
            "document IDs were placed inside it after `index.train()` and `index.add()`."
        )
        list_rows = []
        for cid in range(artifact.nlist):
            members = artifact.list_members.get(cid, [])
            snippets = " | ".join(f"D{i}: {corpus[i][:28]}…" for i in members) if members else "(empty list)"
            list_rows.append(
                {
                    "List ID": f"List C{cid}",
                    "Docs Count": len(members),
                    "Member IDs": str(members),
                    "Preview Sentences": snippets,
                }
            )
        st.dataframe(pd.DataFrame(list_rows), width="stretch", hide_index=True)
        st.caption(
            f"Built & trained in {artifact.build_time_ms:.3f} ms using coarse quantizer `{quantizer_cls}`."
        )

    with b_tab2:
        st.markdown(
            "**What this tab shows:** The exact **`nlist × D` centroid vectors** learned by k-means "
            f"and stored in the coarse quantizer (all **{artifact.dim} dimensions** — scroll horizontally for large `D`)."
        )
        c_df = pd.DataFrame(
            np.round(artifact.centroids, 4),
            columns=artifact.corpus_embeddings.feature_labels,
        )
        c_df.insert(0, "Docs", [len(artifact.list_members.get(cid, [])) for cid in range(artifact.nlist)])
        c_df.insert(0, "Centroid", [f"C{cid}" for cid in range(artifact.nlist)])
        st.dataframe(c_df, width="stretch", hide_index=True)

    with b_tab3:
        st.markdown(
            "**What this tab shows:** Why `IndexIVFFlat` uses slightly *more* RAM than `Flat` — "
            "it stores the **same full float32 vectors**, plus centroids and int64 Doc IDs for the inverted lists."
        )
        mem_df = pd.DataFrame(
            [
                {"Component": "Centroids (quantizer)", "Formula": f"{artifact.nlist} × {artifact.dim} × 4 B", "Bytes": artifact.bytes_centroids},
                {"Component": "Full vectors (flat in lists)", "Formula": f"{artifact.ntotal} × {artifact.dim} × 4 B", "Bytes": artifact.bytes_vectors},
                {"Component": "Doc IDs (int64 per vector)", "Formula": f"{artifact.ntotal} × 8 B", "Bytes": artifact.bytes_ids},
                {"Component": "Total payload estimate", "Formula": "sum above (no list overhead)", "Bytes": artifact.total_bytes},
            ]
        )
        st.dataframe(mem_df, width="stretch", hide_index=True)

    # -----------------------------------------------------------------------
    # Part 5 — Query & Retrieval Walkthrough
    # -----------------------------------------------------------------------
    _section_header(
        "Part 5 • Query & Retrieval",
        "Two-Stage Search: Probe Centroids → Scan Candidates",
        f"IVF compared {artifact.nlist} centroids, probed {search_result.nprobe} list(s), and scanned {scanned} of {artifact.ntotal} vectors.",
    )

    c_col, r_col = st.columns([1.0, 1.15], gap="large")

    with c_col:
        st.markdown(f"**Stage A — All {artifact.nlist} Centroids Scored**")
        probed_set = set(search_result.probed_list_ids)
        for rank, cid in enumerate(search_result.centroid_ranked_ids, start=1):
            sc = float(search_result.centroid_scores[cid])
            is_probed = cid in probed_set
            card_cls = "vl-hit-card" if is_probed else "vl-miss-card"
            badge = (
                '<span class="vl-badge" style="background:rgba(52,211,153,0.18);color:#34D399;border:1px solid rgba(52,211,153,0.4);">PROBED</span>'
                if is_probed
                else '<span class="vl-badge" style="background:rgba(148,163,184,0.12);color:#94A3B8;border:1px solid rgba(148,163,184,0.25);">SKIPPED</span>'
            )
            sc_color = "#34D399" if is_probed else "#94A3B8"
            members = artifact.list_members.get(cid, [])
            st.markdown(
                f'<div class="{card_cls}">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                f'<div><span style="font-weight:700;color:#F8FAFC;">#{rank} · Centroid C{cid}</span> {badge}</div>'
                f'<span class="mono" style="font-weight:700;color:{sc_color};">{sc:.4f}</span>'
                f'</div>'
                f'<div style="font-size:0.8rem;color:#CBD5E1;margin-top:0.2rem;">Members: {members} ({len(members)} docs)</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    with r_col:
        st.markdown(
            f"**Stage B — Scanned Candidates Only ({scanned} docs)** "
            f"*(search {search_result.search_time_ms:.3f} ms — illustrative)*"
        )
        top_set = set(search_result.returned_ids)
        if not search_result.candidate_ranked_ids:
            st.warning("The probed list(s) are empty! Try increasing `nprobe` in the sidebar.")
        else:
            for rank, doc_id in enumerate(search_result.candidate_ranked_ids, start=1):
                sc = float(search_result.candidate_scores[doc_id])
                cid = artifact.doc_cluster_ids[doc_id]
                is_hit = doc_id in top_set
                card_cls = "vl-hit-card" if is_hit else "vl-miss-card"
                color = _cluster_color(cid)
                hit_badge = (
                    '<span class="vl-badge" style="background:rgba(52,211,153,0.18);color:#34D399;border:1px solid rgba(52,211,153,0.4);">TOP-K</span>'
                    if is_hit
                    else ""
                )
                sc_color = "#34D399" if is_hit else "#94A3B8"
                st.markdown(
                    f'<div class="{card_cls}">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.2rem;">'
                    f'<div><span style="font-weight:700;color:#F8FAFC;">#{rank} · Doc {doc_id}</span>'
                    f'<span class="vl-badge" style="background:rgba(255,255,255,0.06);color:{color};border:1px solid {color}55;margin-left:0.35rem;">List C{cid}</span>'
                    f'{hit_badge}</div>'
                    f'<span class="mono" style="font-weight:700;color:{sc_color};">{sc:.4f}</span>'
                    f'</div>'
                    f'<div style="font-size:0.84rem;color:#CBD5E1;">{corpus[doc_id]}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    if len(search_result.returned_ids) < top_k:
        st.warning(
            f"Requested Top-{top_k}, but only **{len(search_result.returned_ids)}** doc(s) existed inside "
            f"the {search_result.nprobe} probed list(s). Raise **`nprobe`** to search more clusters!",
            icon="⚠️",
        )

    # Worked Pair Calculation for either a Centroid or a Probed Doc
    with st.expander("Worked math calculation: Query vs. any Centroid or Probed Document", expanded=False):
        calc_options: list[tuple[str, int]] = [
            ("centroid", cid) for cid in search_result.centroid_ranked_ids
        ] + [("doc", doc_id) for doc_id in search_result.candidate_ranked_ids]

        chosen_kind, chosen_id = st.selectbox(
            "Inspect element-wise calculation for Query q vs:",
            options=calc_options,
            format_func=lambda item: (
                f"Centroid C{item[1]} ({metric_meta['score_label']} {search_result.centroid_scores[item[1]]:.4f})"
                if item[0] == "centroid"
                else f"Doc {item[1]} · List C{artifact.doc_cluster_ids[item[1]]} ({metric_meta['score_label']} {search_result.candidate_scores[item[1]]:.4f})"
            ),
            key="ivf_pair_select",
        )
        if chosen_kind == "centroid":
            target_vec = artifact.centroids[chosen_id]
            target_label = f"Centroid C{chosen_id}"
            target_raw_norm = float(np.linalg.norm(target_vec))
        else:
            target_vec = artifact.stored_vectors[chosen_id]
            target_label = f"Doc {chosen_id}"
            target_raw_norm = float(artifact.corpus_embeddings.norms[chosen_id])

        pair = core.compute_pair_calculation(
            query_text=query_text.strip(),
            query_vec=search_result.query_vector,
            query_raw_norm=float(search_result.query_embedding.norms[0]),
            doc_id=chosen_id,
            doc_text=target_label,
            doc_vec=target_vec,
            doc_raw_norm=target_raw_norm,
            feature_labels=artifact.corpus_embeddings.feature_labels,
            metric=selected_metric,
            max_dims_shown=12,
        )
        if selected_metric == core.METRIC_L2:
            sq = pair.squared_l2 or 0.0
            st.latex(
                rf"d(q, \text{{{target_label}}}) = \sqrt{{{sq:.4f}}} = {pair.score:.4f}"
            )
            st.dataframe(
                pd.DataFrame(
                    {
                        "Dim": pair.feature_labels,
                        "Query q[j]": np.round(pair.q_vals, 4),
                        f"{target_label}[j]": np.round(pair.d_vals, 4),
                        "Diff (q−v)": np.round(pair.diffs, 4),
                        "(q−v)²": np.round(pair.contributions, 4),
                    }
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.latex(
                rf"q \cdot \text{{{target_label}}} = \sum q_j v_j = {pair.score:.4f}"
            )
            st.dataframe(
                pd.DataFrame(
                    {
                        "Dim": pair.feature_labels,
                        "Query q[j]": np.round(pair.q_vals, 4),
                        f"{target_label}[j]": np.round(pair.d_vals, 4),
                        "Product q[j] × v[j]": np.round(pair.contributions, 4),
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    # Optional Exact Flat Baseline & Recall@K (disabled by default)
    if show_exact_baseline:
        st.markdown("#### Optional Exact Flat Baseline & Recall@K")
        flat_art = core.build_flat_index(
            corpus,
            mode=selected_mode,
            target_dim=target_dim,
            reduction_method=reduction_method,
            metric=selected_metric,
        )
        flat_res = core.search_flat_index(flat_art, query_text=query_text.strip(), top_k=top_k)
        recall = core.compute_exact_recall(search_result.returned_ids, flat_res.ranked_ids, top_k)
        exact_top = flat_res.returned_ids
        missed = [doc_id for doc_id in exact_top if doc_id not in set(search_result.returned_ids)]

        m1, m2, m3 = st.columns(3)
        m1.metric(f"Recall@{top_k}", f"{recall * 100:.0f}%")
        m2.metric("IVF Returned IDs", str(search_result.returned_ids))
        m3.metric("Exact Flat IDs", str(exact_top))
        if missed:
            missed_info = ", ".join(f"Doc {d} (in skipped List C{artifact.doc_cluster_ids[d]})" for d in missed)
            st.info(
                f"Missed exact neighbor(s): **{missed_info}**. Increase **`nprobe`** in the sidebar to recover them!",
                icon="🎯",
            )
        else:
            st.success(f"Perfect! At `nprobe = {search_result.nprobe}`, IVF matched every exact Flat Top-{top_k} result.", icon="✅")

    # -----------------------------------------------------------------------
    # Part 6 — Interactive Plotly Visualizations
    # -----------------------------------------------------------------------
    _section_header(
        "Part 6 • Interactive Visualizations",
        "Centroid Routing, Cluster Geometry & Inverted List Buckets",
        "Visualize exactly which clusters were probed and which vectors were skipped.",
    )

    v1, v2 = st.columns([1.0, 1.2], gap="large")
    with v1:
        st.plotly_chart(_make_centroid_bar_chart(artifact, search_result), width="stretch")
    with v2:
        pca_fig, _ = _make_ivf_pca_chart(artifact, search_result, corpus, query_text.strip())
        st.plotly_chart(pca_fig, width="stretch")
        st.caption(
            f"Projection note: 2D PCA is for intuition only; real k-means assignment and probing run in full **{artifact.dim}-D** space."
        )

    hm_fig, is_hm_sub = _make_grouped_heatmap(artifact, search_result)
    st.plotly_chart(hm_fig, width="stretch")
    if is_hm_sub:
        st.caption("Showing the 16 highest-variance dimensions out of 384 for readability.")

    # -----------------------------------------------------------------------
    # Part 7 — Runnable Python Code & Live Output + Takeaways
    # -----------------------------------------------------------------------
    _section_header(
        "Part 7 • Code & Live Output",
        "Build, Train & Search This Exact IVF Index in Python",
        "Copy-ready FAISS code synced to your active nlist, nprobe, embedding, and metric settings.",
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
                f"q_vec = pca.transform(model.encode([query], convert_to_numpy=True).astype('float32')).astype('float32')"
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
        "\nfaiss.normalize_L2(vectors)\nfaiss.normalize_L2(q_vec)\n"
        if artifact.uses_normalization
        else "\n# Raw (unnormalized) vectors kept for this metric\n"
    )
    post_snippet = (
        "scores = np.sqrt(np.maximum(0.0, raw_scores))  # sqrt of squared L2\n"
        if selected_metric == core.METRIC_L2
        else "scores = raw_scores\n"
    )

    python_code = (
        f"import faiss\n"
        f"import numpy as np\n\n"
        f"sentences = {corpus!r}\n"
        f"query = {query_text.strip()!r}\n\n"
        f"# 1. Embed text -> float32 ({artifact.ntotal}, {artifact.dim})\n"
        f"{embed_snippet}\n"
        f"{norm_snippet}\n"
        f"# 2. Train k-means centroids & populate inverted lists\n"
        f"quantizer = faiss.{quantizer_cls}({artifact.dim})\n"
        f"index = faiss.IndexIVFFlat(quantizer, {artifact.dim}, {artifact.nlist}, {faiss_metric_const})\n"
        f"index.cp.min_points_per_centroid = 1  # teaching corpus only\n"
        f"index.train(vectors)\n"
        f"index.add(vectors)\n\n"
        f"# 3. Probe only {search_result.nprobe} of {artifact.nlist} lists\n"
        f"index.nprobe = {search_result.nprobe}\n"
        f"raw_scores, indices = index.search(q_vec, k={search_result.top_k})\n"
        f"{post_snippet}"
        f"for rank, (doc_id, score) in enumerate(zip(indices[0], scores[0]), 1):\n"
        f"    if doc_id >= 0:\n"
        f"        print(f'#{{rank}} Doc {{doc_id}} | score={{score:.4f}} | {{sentences[doc_id]}}')"
    )

    out_lines = [
        f"ntotal={artifact.ntotal}, nlist={artifact.nlist}, nprobe={search_result.nprobe}",
        f"probed_lists={search_result.probed_list_ids} ({scanned}/{artifact.ntotal} vectors scanned)",
    ]
    for rank, (doc_id, sc) in enumerate(
        zip(search_result.returned_ids, search_result.returned_scores), start=1
    ):
        out_lines.append(f"#{rank} Doc {doc_id} | score={sc:.4f} | {corpus[doc_id]}")
    live_output = "\n".join(out_lines)

    code_col, out_col = st.columns([1.28, 1.0], gap="large")
    with code_col:
        st.markdown("**Python code (matches active controls)**")
        st.code(python_code, language="python")
    with out_col:
        st.markdown("**Live output from this exact run**")
        st.code(live_output, language="text")

    st.markdown("#### Key Takeaways & Common Gotchas")
    st.markdown(
        '<div class="vl-def-grid">'
        '<div class="vl-def-item"><span class="vl-def-term">IVF Must Be Trained</span> — Unlike Flat, you must call <code>index.train(vectors)</code> before <code>index.add()</code> so k-means can compute centroids.</div>'
        '<div class="vl-def-item"><span class="vl-def-term">nprobe Controls Speed vs Recall</span> — Raising <code>nprobe</code> scans more lists and boosts Recall@K; at <code>nprobe == nlist</code>, IVF matches Flat exactly.</div>'
        '<div class="vl-def-item"><span class="vl-def-term">Uncompressed Vectors</span> — <i>IVFFlat</i> still stores full float32 vectors inside lists (slightly more RAM than Flat because of centroids + IDs).</div>'
        '<div class="vl-def-item"><span class="vl-def-term">Empty Slots / -1 IDs</span> — If fewer than K vectors exist inside the probed lists, FAISS pads remaining results with ID <code>-1</code>.</div>'
        '</div>',
        unsafe_allow_html=True,
    )
