"""HNSW (IndexHNSWFlat) — 7-Part Interactive Lesson for VectorVision."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.decomposition import PCA
import streamlit as st

import core

HNSW_HERO_IMAGE_PATH = Path(__file__).resolve().parent.parent / "assets" / "hnsw_index_flow.png"

LAYER_PALETTE = [
    "#22D3EE",  # Layer 0
    "#A78BFA",  # Layer 1
    "#F59E0B",  # Layer 2
    "#34D399",  # Layer 3
    "#FB7185",  # Layer 4+
]

PLOTLY_BASE_LAYOUT: dict[str, Any] = {
    "paper_bgcolor": "rgba(15, 23, 42, 0.55)",
    "plot_bgcolor": "rgba(7, 11, 22, 0.65)",
    "font": {"family": "Inter, sans-serif", "color": "#E2E8F0", "size": 12},
    "margin": {"l": 44, "r": 24, "t": 46, "b": 44},
}


def _layer_color(lv: int) -> str:
    return LAYER_PALETTE[lv % len(LAYER_PALETTE)]


def _section_header(step_label: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="vl-section-header">'
        f'<div class="vl-step-pill">{step_label}</div>'
        f'<div class="vl-section-title">{title}</div>'
        f'<p class="vl-section-desc">{description}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _compute_2d_coords(
    vectors: np.ndarray,
    query_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    n_samples, n_features = vectors.shape
    if n_samples < 2 or n_features < 2:
        return (
            np.zeros((n_samples, 2), dtype=np.float32),
            np.zeros(2, dtype=np.float32),
            0.0,
        )
    pca = PCA(n_components=2, random_state=42)
    docs_2d = pca.fit_transform(vectors).astype(np.float32)
    q_2d = pca.transform(query_vec.reshape(1, -1))[0].astype(np.float32)
    var = float(np.sum(pca.explained_variance_ratio_))
    return docs_2d, q_2d, var


def _make_hnsw_3d_graph(
    artifact: core.HNSWIndexArtifact,
    search_result: core.HNSWSearchResult,
    docs_2d: np.ndarray,
    q_2d: np.ndarray,
    corpus: list[str],
) -> go.Figure:
    fig = go.Figure()
    top_set = set(search_result.returned_ids)

    # Vertical guide lines connecting the same node across consecutive layers
    vx: list[float | None] = []
    vy: list[float | None] = []
    vz: list[float | None] = []
    for node_id, max_lv in enumerate(artifact.node_levels):
        if max_lv > 0:
            x, y = float(docs_2d[node_id, 0]), float(docs_2d[node_id, 1])
            vx.extend([x, x, None])
            vy.extend([y, y, None])
            vz.extend([0.0, float(max_lv), None])
    if vx:
        fig.add_trace(
            go.Scatter3d(
                x=vx,
                y=vy,
                z=vz,
                mode="lines",
                line=dict(color="rgba(148,163,184,0.22)", width=1.4, dash="dot"),
                hoverinfo="skip",
                name="Same node across layers",
            )
        )

    # Stored intra-layer edges + nodes per layer
    for lv in range(artifact.max_level + 1):
        color = _layer_color(lv)
        edges = artifact.edges_by_layer.get(lv, [])
        ex: list[float | None] = []
        ey: list[float | None] = []
        ez: list[float | None] = []
        for a, b in edges:
            ex.extend([float(docs_2d[a, 0]), float(docs_2d[b, 0]), None])
            ey.extend([float(docs_2d[a, 1]), float(docs_2d[b, 1]), None])
            ez.extend([float(lv), float(lv), None])
        if ex:
            fig.add_trace(
                go.Scatter3d(
                    x=ex,
                    y=ey,
                    z=ez,
                    mode="lines",
                    line=dict(color=color, width=2.2 if lv > 0 else 1.2),
                    opacity=0.65 if lv > 0 else 0.35,
                    hoverinfo="skip",
                    name=f"Layer {lv} links ({len(edges)})",
                )
            )

        nodes = artifact.layer_nodes.get(lv, [])
        if nodes:
            fig.add_trace(
                go.Scatter3d(
                    x=[float(docs_2d[i, 0]) for i in nodes],
                    y=[float(docs_2d[i, 1]) for i in nodes],
                    z=[float(lv)] * len(nodes),
                    mode="markers",
                    name=f"Layer {lv} nodes ({len(nodes)})",
                    marker=dict(
                        size=[
                            11 if i == artifact.entry_point and lv == artifact.max_level
                            else (8 if (lv == 0 and i in top_set) else (6 if lv > 0 else 4.5))
                            for i in nodes
                        ],
                        color=[
                            "#F59E0B" if i == artifact.entry_point and lv == artifact.max_level
                            else ("#34D399" if (lv == 0 and i in top_set) else color)
                            for i in nodes
                        ],
                        line=dict(color="#0F172A", width=1),
                    ),
                    hovertext=[
                        f"<b>Doc {i}</b> · Layer {lv}"
                        f"{' · ENTRY POINT' if i == artifact.entry_point and lv == artifact.max_level else ''}"
                        f"{' · TOP-K' if i in top_set else ''}"
                        f"<br>Max level: {artifact.node_levels[i]}"
                        f"<br>Neighbors: {artifact.neighbors_by_layer[lv].get(i, [])}"
                        f"<br>{corpus[i][:55]}"
                        for i in nodes
                    ],
                    hoverinfo="text",
                )
            )

    # Projected query marker at top layer for visual context (not a hop path)
    fig.add_trace(
        go.Scatter3d(
            x=[float(q_2d[0])],
            y=[float(q_2d[1])],
            z=[float(artifact.max_level) + 0.35],
            mode="markers+text",
            name="Query q (projected)",
            text=["Query"],
            textfont=dict(color="#22D3EE", size=11),
            marker=dict(size=9, symbol="diamond", color="#22D3EE", line=dict(color="#F8FAFC", width=1.2)),
            hovertext=["<b>Query q</b> (projected PCA location — not a traced search hop)"],
            hoverinfo="text",
        )
    )

    fig.update_layout(
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        font=dict(family="Inter, sans-serif", color="#E2E8F0", size=11),
        title=f"3D Stored HNSW Graph (Layers 0…{artifact.max_level}, entry point = Doc {artifact.entry_point})",
        scene=dict(
            xaxis=dict(title="PC1", backgroundcolor="rgba(7,11,22,0.7)", gridcolor="rgba(148,163,184,0.18)"),
            yaxis=dict(title="PC2", backgroundcolor="rgba(7,11,22,0.7)", gridcolor="rgba(148,163,184,0.18)"),
            zaxis=dict(
                title="Layer",
                tickmode="linear",
                dtick=1,
                backgroundcolor="rgba(7,11,22,0.7)",
                gridcolor="rgba(148,163,184,0.18)",
            ),
            camera=dict(eye=dict(x=1.55, y=1.55, z=0.85)),
        ),
        margin=dict(l=0, r=0, t=46, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=-0.05, xanchor="center", x=0.5),
        height=500,
    )
    return fig


def _make_hnsw_2d_layer(
    artifact: core.HNSWIndexArtifact,
    search_result: core.HNSWSearchResult,
    docs_2d: np.ndarray,
    q_2d: np.ndarray,
    corpus: list[str],
    layer: int,
) -> go.Figure:
    fig = go.Figure()
    color = _layer_color(layer)
    edges = artifact.edges_by_layer.get(layer, [])
    nodes = artifact.layer_nodes.get(layer, [])
    top_set = set(search_result.returned_ids)

    ex: list[float | None] = []
    ey: list[float | None] = []
    for a, b in edges:
        ex.extend([float(docs_2d[a, 0]), float(docs_2d[b, 0]), None])
        ey.extend([float(docs_2d[a, 1]), float(docs_2d[b, 1]), None])
    if ex:
        fig.add_trace(
            go.Scatter(
                x=ex,
                y=ey,
                mode="lines",
                line=dict(color=f"{color}88", width=1.6),
                hoverinfo="skip",
                name=f"Stored links ({len(edges)})",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[float(docs_2d[i, 0]) for i in nodes],
            y=[float(docs_2d[i, 1]) for i in nodes],
            mode="markers+text" if len(nodes) <= 24 else "markers",
            text=[f"D{i}" for i in nodes] if len(nodes) <= 24 else None,
            textposition="top center",
            textfont=dict(size=10, color="#F8FAFC"),
            name=f"Layer {layer} nodes ({len(nodes)})",
            marker=dict(
                size=[
                    16 if i == artifact.entry_point
                    else (14 if i in top_set else 10)
                    for i in nodes
                ],
                color=[
                    "#F59E0B" if i == artifact.entry_point
                    else ("#34D399" if i in top_set else color)
                    for i in nodes
                ],
                line=dict(color="#0F172A", width=1.5),
            ),
            hovertext=[
                f"<b>Doc {i}</b> · Layer {layer}"
                f"{' · ENTRY POINT' if i == artifact.entry_point else ''}"
                f"{' · TOP-K' if i in top_set else ''}"
                f"<br>Neighbors ({len(artifact.neighbors_by_layer[layer].get(i, []))}): "
                f"{artifact.neighbors_by_layer[layer].get(i, [])}"
                f"<br>{corpus[i][:60]}"
                for i in nodes
            ],
            hoverinfo="text",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[float(q_2d[0])],
            y=[float(q_2d[1])],
            mode="markers+text",
            name="Query q",
            text=["Query"],
            textposition="bottom center",
            textfont=dict(color="#22D3EE", size=11),
            marker=dict(size=18, symbol="star", color="#22D3EE", line=dict(color="#F8FAFC", width=1.5)),
            hovertext=["<b>Query q</b> (projected PCA location)"],
            hoverinfo="text",
        )
    )

    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=f"Layer {layer} Stored Links ({len(nodes)} nodes, {len(edges)} unique edges)",
        xaxis=dict(title="PC1", gridcolor="rgba(148,163,184,0.12)"),
        yaxis=dict(title="PC2", gridcolor="rgba(148,163,184,0.12)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        height=400,
    )
    return fig


def _make_degree_chart(artifact: core.HNSWIndexArtifact) -> go.Figure:
    degrees = artifact.degrees_layer0
    ids = list(range(artifact.ntotal))
    max_cap = 2 * artifact.m
    fig = go.Figure(
        go.Bar(
            x=[f"D{i}" for i in ids],
            y=degrees,
            marker=dict(color="#22D3EE", line=dict(color="rgba(226,232,240,0.2)", width=0.8)),
            hovertemplate="Doc %{x}<br>Layer 0 neighbors: %{y}<extra></extra>",
        )
    )
    fig.add_hline(
        y=max_cap,
        line_dash="dash",
        line_color="#F59E0B",
        line_width=1.5,
        annotation_text=f"Max 2×M = {max_cap}",
        annotation_position="top right",
        annotation_font_color="#F59E0B",
    )
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=f"Layer 0 Node Degree Distribution (avg {np.mean(degrees):.1f} neighbors)",
        xaxis_title="Document Node ID",
        yaxis_title="Stored Neighbors at Layer 0",
        yaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
        height=310,
        showlegend=False,
    )
    return fig


def render_hnsw_lesson(
    selected_mode: str,
    selected_metric: str,
    target_dim: int | None,
    reduction_method: str,
    top_k: int,
    m: int,
    ef_construction: int,
    ef_search: int,
    show_exact_baseline: bool,
) -> None:
    """Render the full 7-part HNSW (IndexHNSWFlat) lesson."""
    metric_meta = core.METRIC_METADATA[selected_metric]
    faiss_metric_const = (
        "faiss.METRIC_L2" if selected_metric == core.METRIC_L2 else "faiss.METRIC_INNER_PRODUCT"
    )

    st.markdown('<span class="vl-kicker">Index Lesson 03 • Hierarchical Small-World Graph</span>', unsafe_allow_html=True)
    st.markdown('<h1 class="vl-hero-title">HNSW Index (IndexHNSWFlat)</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="vl-hero-sub">HNSW builds a <strong>multi-layer proximity graph</strong> — '
        'like an express highway on upper layers and local streets on Layer 0. '
        'Search enters at the top <strong>entry point</strong>, takes long jumps down the layers, '
        'and refines candidates using <strong>efSearch</strong> without scanning every vector.</p>',
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # Part 1 — Curated Sample Corpus & Query
    # -----------------------------------------------------------------------
    _section_header(
        "Part 1 • Data & Query",
        "Curated Sample Corpus & Search Query",
        "Use the 56-sentence preset in the sidebar to see a deeper multi-layer HNSW graph!",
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
        st.error("Add at least one sentence to the corpus to build the HNSW index.")
        return
    if not query_text.strip():
        st.error("Enter a search query to run HNSW retrieval.")
        return

    try:
        artifact = core.build_hnsw_index(
            corpus,
            mode=selected_mode,
            m=m,
            ef_construction=ef_construction,
            target_dim=target_dim,
            reduction_method=reduction_method,
            metric=selected_metric,
        )
        search_result = core.search_hnsw_index(
            artifact,
            query_text=query_text.strip(),
            top_k=top_k,
            ef_search=ef_search,
        )
    except core.ZeroVectorError as exc:
        st.error(str(exc), icon="🚫")
        return
    except RuntimeError as exc:
        st.error(str(exc), icon="⚠️")
        return

    total_edges = sum(len(v) for v in artifact.edges_by_layer.values())
    st.markdown(
        f'<div class="vl-kpi-grid">'
        f'<div class="vl-kpi-card"><div class="vl-kpi-label">Stored Nodes (N)</div>'
        f'<div class="vl-kpi-value">{artifact.ntotal}</div>'
        f'<div class="vl-kpi-foot">M = {artifact.m} · 2×M = {2 * artifact.m} at L0</div></div>'
        f'<div class="vl-kpi-card"><div class="vl-kpi-label">Graph Layers</div>'
        f'<div class="vl-kpi-value">0…{artifact.max_level}</div>'
        f'<div class="vl-kpi-foot">{artifact.max_level + 1} layer(s) total</div></div>'
        f'<div class="vl-kpi-card"><div class="vl-kpi-label">Entry Point</div>'
        f'<div class="vl-kpi-value">Doc {artifact.entry_point}</div>'
        f'<div class="vl-kpi-foot">Top layer {artifact.max_level} start node</div></div>'
        f'<div class="vl-kpi-card"><div class="vl-kpi-label">Unique Graph Edges</div>'
        f'<div class="vl-kpi-value">{total_edges}</div>'
        f'<div class="vl-kpi-foot">{artifact.total_bytes:,} B payload est.</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if artifact.max_level == 0:
        st.caption(
            "Tip: With a small corpus and `M`, FAISS often puts every node on Layer 0. "
            "Click **Load 56-sentence preset (deeper graph)** in the sidebar (or lower `M`) to see upper express layers!"
        )

    # -----------------------------------------------------------------------
    # Part 2 — Hero Algorithm Image
    # -----------------------------------------------------------------------
    _section_header(
        "Part 2 • Visual Overview",
        "How HNSW Works at a Glance",
        "Random hierarchy → sparse upper express links → dense Layer 0 → top-down greedy search.",
    )
    if HNSW_HERO_IMAGE_PATH.exists():
        st.markdown('<div class="vl-card" style="padding:0.75rem;">', unsafe_allow_html=True)
        st.image(
            str(HNSW_HERO_IMAGE_PATH),
            caption="HNSW (IndexHNSWFlat): Assign random layers → Link M neighbors per layer → Enter at top & refine with efSearch → Top-K.",
            width="stretch",
        )
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("Hero diagram image not found at `assets/hnsw_index_flow.png`.")

    # -----------------------------------------------------------------------
    # Part 3 — Flow Diagram & Precise Definitions
    # -----------------------------------------------------------------------
    _section_header(
        "Part 3 • Flow & Definitions",
        "Step-by-Step Pipeline & Exact HNSW Terminology",
        "Every key knob and structure inside FAISS IndexHNSWFlat.",
    )

    st.markdown(
        f'<div class="vl-flow-grid">'
        f'<div class="vl-flow-card">'
        f'<div class="vl-flow-stage">Stage 1 • Assign Levels</div>'
        f'<div class="vl-flow-name">Random Hierarchy</div>'
        f'<div class="vl-flow-body">Each new vector draws a random max layer with exponentially decaying probability — all live on Layer 0, very few reach Layer {artifact.max_level}.</div>'
        f'<div class="vl-flow-formula">max_level = {artifact.max_level}</div>'
        f'</div>'
        f'<div class="vl-flow-card store">'
        f'<div class="vl-flow-stage">Stage 2 • Link Layers</div>'
        f'<div class="vl-flow-name">Connect M Neighbors</div>'
        f'<div class="vl-flow-body">Insert each node and link up to <b>M = {artifact.m}</b> neighbors on upper layers (and <b>2×M = {2 * artifact.m}</b> on Layer 0) using <b>efConstruction = {artifact.ef_construction}</b>.</div>'
        f'<div class="vl-flow-formula">edges = {total_edges} unique</div>'
        f'</div>'
        f'<div class="vl-flow-card query">'
        f'<div class="vl-flow-stage">Stage 3 • Navigate</div>'
        f'<div class="vl-flow-name">Top-Down Greedy Search</div>'
        f'<div class="vl-flow-body">Start at <b>Doc {artifact.entry_point}</b> (Layer {artifact.max_level}), greedily hop closer on each upper layer, then widen exploration on Layer 0 with <b>efSearch = {search_result.ef_search}</b>.</div>'
        f'<div class="vl-flow-formula">≈ O(log N · M · D)</div>'
        f'</div>'
        f'<div class="vl-flow-card retrieve">'
        f'<div class="vl-flow-stage">Stage 4 • Retrieve</div>'
        f'<div class="vl-flow-name">Return Top-K</div>'
        f'<div class="vl-flow-body">Take the closest <b>K = {search_result.top_k}</b> candidates found on Layer 0. No training step required — vectors are added incrementally.</div>'
        f'<div class="vl-flow-formula">Top-K = {search_result.top_k} hits</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="vl-def-grid">'
        '<div class="vl-def-item"><span class="vl-def-term">M</span> — Max bidirectional links per node on upper layers. Layer 0 allows up to <code>2×M</code>. Higher <code>M</code> = better recall &amp; connectivity, more RAM.</div>'
        '<div class="vl-def-item"><span class="vl-def-term">efConstruction</span> — Beam/candidate width while <i>building</i> the graph. Higher values produce cleaner links at slower build time.</div>'
        '<div class="vl-def-item"><span class="vl-def-term">efSearch</span> — Beam/candidate width at <i>query time</i>. Higher values explore more neighbors and boost Recall@K without rebuilding.</div>'
        '<div class="vl-def-item"><span class="vl-def-term">Entry Point</span> — The single top-layer node where every query begins its descent. Here it is <code>Doc ' + str(artifact.entry_point) + '</code>.</div>'
        '<div class="vl-def-item"><span class="vl-def-term">No Training Phase</span> — Unlike IVF, HNSW does not run k-means. You can call <code>index.add()</code> immediately.</div>'
        '<div class="vl-def-item"><span class="vl-def-term">Honesty Boundary</span> — FAISS does <b>not</b> expose the query-specific visited hop path or visited count. The graphs below show <b>actual stored links</b>, not a fabricated path.</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # Part 4 — Build & Storage
    # -----------------------------------------------------------------------
    _section_header(
        "Part 4 • Build & Storage",
        "Inside the Stored Multi-Layer Graph",
        f"Real node levels, entry point, and neighbor links read directly from FAISS ({artifact.ntotal} nodes, {total_edges} unique edges).",
    )
    st.caption(artifact.corpus_embeddings.note)

    b_tab1, b_tab2, b_tab3 = st.tabs(
        ["1. Layers & Entry Point", "2. Actual Stored Neighbor Links", "3. Storage Breakdown"]
    )

    with b_tab1:
        st.markdown(
            "**What this tab shows:** Which nodes exist on each layer of the hierarchy. "
            "Every vector is always on **Layer 0**; fewer nodes get promoted to upper express layers."
        )
        layer_rows = []
        for lv in range(artifact.max_level, -1, -1):
            nodes = artifact.layer_nodes.get(lv, [])
            edges = artifact.edges_by_layer.get(lv, [])
            preview = str(nodes[:14]) + ("…" if len(nodes) > 14 else "")
            layer_rows.append(
                {
                    "Layer": f"Layer {lv}" + (" (top • entry)" if lv == artifact.max_level else (" (base)" if lv == 0 else "")),
                    "Nodes": len(nodes),
                    "Unique Edges": len(edges),
                    "Sample Node IDs": preview,
                }
            )
        st.dataframe(pd.DataFrame(layer_rows), width="stretch", hide_index=True)
        st.caption(f"Built in {artifact.build_time_ms:.3f} ms · Entry point: **`Doc {artifact.entry_point}`** at **Layer {artifact.max_level}**.")

    with b_tab2:
        st.markdown(
            "**What this tab shows:** Every node's **actual stored neighbor IDs** on your chosen layer, "
            "read directly from `index.hnsw.neighbors` and `index.hnsw.offsets`."
        )
        inspect_lv = st.selectbox(
            "Select graph layer to inspect:",
            options=list(range(artifact.max_level, -1, -1)),
            format_func=lambda lv: f"Layer {lv} ({len(artifact.layer_nodes[lv])} nodes, {len(artifact.edges_by_layer[lv])} edges)",
            key="hnsw_inspect_lv",
        )
        nbr_rows = []
        for node_id in artifact.layer_nodes[inspect_lv]:
            nbrs = artifact.neighbors_by_layer[inspect_lv].get(node_id, [])
            nbr_rows.append(
                {
                    "Node": f"Doc {node_id}" + (" ★" if node_id == artifact.entry_point and inspect_lv == artifact.max_level else ""),
                    "Degree": len(nbrs),
                    "Stored Neighbor IDs": str(nbrs),
                    "Sentence": corpus[node_id][:56] + ("…" if len(corpus[node_id]) > 56 else ""),
                }
            )
        st.dataframe(pd.DataFrame(nbr_rows), width="stretch", hide_index=True, height=300)

    with b_tab3:
        st.markdown(
            "**What this tab shows:** Payload memory estimate for `IndexHNSWFlat` — full uncompressed "
            "float32 vectors **plus** the allocated neighbor link arrays."
        )
        mem_df = pd.DataFrame(
            [
                {"Component": "Full vectors (flat)", "Formula": f"{artifact.ntotal} × {artifact.dim} × 4 B", "Bytes": artifact.bytes_vectors},
                {"Component": "Graph neighbor slots (int32)", "Formula": f"allocated slots in hnsw.neighbors × 4 B", "Bytes": artifact.bytes_graph_links},
                {"Component": "Total payload estimate", "Formula": "vectors + neighbor slots", "Bytes": artifact.total_bytes},
            ]
        )
        st.dataframe(mem_df, width="stretch", hide_index=True)

    # -----------------------------------------------------------------------
    # Part 5 — Query & Retrieval
    # -----------------------------------------------------------------------
    _section_header(
        "Part 5 • Query & Retrieval",
        "HNSW Search Results & Worked Similarity Math",
        f"Searched with efSearch = {search_result.ef_search} from entry point Doc {artifact.entry_point} (Layer {artifact.max_level}).",
    )

    st.info(
        "**Transparency note:** FAISS does not expose which exact graph hops or nodes were visited during "
        "`index.search()`. Below are the **actual returned Top-K results** — never a fabricated path.",
        icon="🔍",
    )

    res_col, math_col = st.columns([1.08, 1.0], gap="large")
    with res_col:
        st.markdown(
            f"**Returned Top-{search_result.top_k} Results** "
            f"*(search {search_result.search_time_ms:.3f} ms — illustrative)*"
        )
        for rank, (doc_id, sc) in enumerate(
            zip(search_result.returned_ids, search_result.returned_scores), start=1
        ):
            lv = artifact.node_levels[doc_id]
            color = _layer_color(lv)
            st.markdown(
                f'<div class="vl-hit-card">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.2rem;">'
                f'<div><span style="font-weight:700;color:#F8FAFC;">#{rank} · Doc {doc_id}</span>'
                f'<span class="vl-badge" style="background:rgba(255,255,255,0.06);color:{color};border:1px solid {color}55;margin-left:0.35rem;">max L{lv}</span>'
                f'<span class="vl-badge" style="background:rgba(52,211,153,0.18);color:#34D399;border:1px solid rgba(52,211,153,0.4);">TOP-K</span></div>'
                f'<span class="mono" style="font-weight:700;color:#34D399;">{sc:.4f}</span>'
                f'</div>'
                f'<div style="font-size:0.84rem;color:#CBD5E1;">{corpus[doc_id]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    with math_col:
        if search_result.returned_ids:
            pair_doc_id = st.selectbox(
                "Worked calculation for Query q vs:",
                options=search_result.returned_ids,
                format_func=lambda i: f"Doc {i} — {corpus[i][:44]}",
                key="hnsw_pair_select",
            )
            pair = core.compute_pair_calculation(
                query_text=query_text.strip(),
                query_vec=search_result.query_vector,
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
                st.latex(rf"d(q, v_{{{pair.doc_id}}}) = \sqrt{{{sq:.4f}}} = {pair.score:.4f}")
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Dim": pair.feature_labels,
                            "Query q[j]": np.round(pair.q_vals, 4),
                            f"Doc {pair.doc_id} v[j]": np.round(pair.d_vals, 4),
                            "Diff (q−v)": np.round(pair.diffs, 4),
                            "(q−v)²": np.round(pair.contributions, 4),
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.latex(rf"q \cdot v_{{{pair.doc_id}}} = \sum q_j v_j = {pair.score:.4f}")
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Dim": pair.feature_labels,
                            "Query q[j]": np.round(pair.q_vals, 4),
                            f"Doc {pair.doc_id} v[j]": np.round(pair.d_vals, 4),
                            "Product q[j] × v[j]": np.round(pair.contributions, 4),
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )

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
        m1, m2, m3 = st.columns(3)
        m1.metric(f"Recall@{top_k}", f"{recall * 100:.0f}%")
        m2.metric("HNSW Returned IDs", str(search_result.returned_ids))
        m3.metric("Exact Flat IDs", str(flat_res.returned_ids))
        if recall < 1.0:
            st.info("Try increasing **`efSearch`** (or **`M`**) in the sidebar to improve Recall@K!", icon="🎯")
        else:
            st.success(f"Matched 100% of exact Flat Top-{top_k} results at `efSearch = {search_result.ef_search}`!", icon="✅")

    # -----------------------------------------------------------------------
    # Part 6 — Interactive Plotly Visualizations
    # -----------------------------------------------------------------------
    _section_header(
        "Part 6 • Interactive Visualizations",
        "3D Multi-Layer Graph, 2D Layer Slice & Degree Distribution",
        "All edges and nodes shown below are read directly from FAISS's stored HNSW graph.",
    )

    docs_2d, q_2d, total_var = _compute_2d_coords(artifact.stored_vectors, search_result.query_vector)
    st.plotly_chart(
        _make_hnsw_3d_graph(artifact, search_result, docs_2d, q_2d, corpus),
        width="stretch",
    )
    st.caption(
        f"3D view stacks actual stored graph layers (`z = 0…{artifact.max_level}`) over 2D PCA `(x, y)` coordinates "
        f"({total_var*100:.1f}% variance). Drag to rotate, scroll to zoom!"
    )

    v1, v2 = st.columns([1.2, 1.0], gap="large")
    with v1:
        view_lv = st.selectbox(
            "2D view layer:",
            options=list(range(artifact.max_level, -1, -1)),
            format_func=lambda lv: f"Layer {lv} ({len(artifact.layer_nodes[lv])} nodes)",
            key="hnsw_2d_lv",
        )
        st.plotly_chart(
            _make_hnsw_2d_layer(artifact, search_result, docs_2d, q_2d, corpus, view_lv),
            width="stretch",
        )
    with v2:
        st.plotly_chart(_make_degree_chart(artifact), width="stretch")

    # -----------------------------------------------------------------------
    # Part 7 — Runnable Python Code & Live Output + Takeaways
    # -----------------------------------------------------------------------
    _section_header(
        "Part 7 • Code & Live Output",
        "Build & Search This Exact HNSW Index in Python",
        "Copy-ready FAISS code synced to your active M, efConstruction, efSearch, embedding, and metric settings.",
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
        f"sentences = corpus  # {artifact.ntotal} sentences\n"
        f"query = {query_text.strip()!r}\n\n"
        f"# 1. Embed text -> float32 ({artifact.ntotal}, {artifact.dim})\n"
        f"{embed_snippet}\n"
        f"{norm_snippet}\n"
        f"# 2. Build HNSW graph (no training step needed!)\n"
        f"index = faiss.IndexHNSWFlat({artifact.dim}, {artifact.m}, {faiss_metric_const})\n"
        f"index.hnsw.efConstruction = {artifact.ef_construction}\n"
        f"index.add(vectors)\n\n"
        f"# 3. Query top-down with efSearch = {search_result.ef_search}\n"
        f"index.hnsw.efSearch = {search_result.ef_search}\n"
        f"raw_scores, indices = index.search(q_vec, k={search_result.top_k})\n"
        f"{post_snippet}"
        f"for rank, (doc_id, score) in enumerate(zip(indices[0], scores[0]), 1):\n"
        f"    print(f'#{{rank}} Doc {{doc_id}} | score={{score:.4f}} | {{sentences[doc_id]}}')"
    )

    out_lines = [
        f"ntotal={artifact.ntotal}, M={artifact.m}, max_level={artifact.max_level}, entry_point={artifact.entry_point}",
        f"efConstruction={artifact.ef_construction}, efSearch={search_result.ef_search}, unique_edges={total_edges}",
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
        '<div class="vl-def-item"><span class="vl-def-term">Fast &amp; No Training</span> — HNSW scales logarithmically with <code>N</code> and needs no <code>index.train()</code> step, unlike IVF.</div>'
        '<div class="vl-def-item"><span class="vl-def-term">Higher RAM Usage</span> — Storing full vectors plus neighbor lists costs more memory than Flat or IVF (the main tradeoff for speed &amp; recall).</div>'
        '<div class="vl-def-item"><span class="vl-def-term">efSearch Is Free to Tune</span> — You can raise or lower <code>efSearch</code> at query time without rebuilding the graph; changing <code>M</code> or <code>efConstruction</code> requires rebuilding.</div>'
        '<div class="vl-def-item"><span class="vl-def-term">Small Graphs Visit Everything</span> — On a tiny corpus, HNSW may visit nearly every node; its massive speedup shines at 100K–100M+ vectors.</div>'
        '</div>',
        unsafe_allow_html=True,
    )
