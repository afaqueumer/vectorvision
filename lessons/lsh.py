"""LSH (IndexLSH) — 7-Part Interactive Lesson for VectorVision."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.decomposition import PCA
import streamlit as st

import core

LSH_HERO_IMAGE_PATH = Path(__file__).resolve().parent.parent / "assets" / "lsh_index_flow.png"

PLOTLY_BASE_LAYOUT: dict[str, Any] = {
    "paper_bgcolor": "rgba(15, 23, 42, 0.55)",
    "plot_bgcolor": "rgba(7, 11, 22, 0.65)",
    "font": {"family": "Inter, sans-serif", "color": "#E2E8F0", "size": 12},
    "margin": {"l": 48, "r": 24, "t": 46, "b": 46},
}


def _section_header(step_label: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="vl-section-header">'
        f'<div class="vl-step-pill">{step_label}</div>'
        f'<div class="vl-section-title">{title}</div>'
        f'<p class="vl-section-desc">{description}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _format_bits(bits_str: str, max_inline: int = 32) -> str:
    if len(bits_str) <= max_inline:
        # Group into nibbles (4 bits) for effortless reading
        return " ".join(bits_str[i : i + 4] for i in range(0, len(bits_str), 4))
    head = " ".join(bits_str[i : i + 4] for i in range(0, 16, 4))
    tail = bits_str[-8:]
    return f"{head} … {tail}"


def _make_hamming_bar_chart(
    corpus: list[str],
    search_result: core.LSHSearchResult,
    nbits: int,
) -> go.Figure:
    ranked = search_result.ranked_ids
    top_set = set(search_result.returned_ids)

    labels = [f"Doc {i}" for i in ranked][::-1]
    dists = [int(search_result.all_hamming_distances[i]) for i in ranked][::-1]
    colors = ["#34D399" if i in top_set else "#334155" for i in ranked][::-1]
    hovers = [
        f"<b>Doc {i}</b>{' · TOP-K' if i in top_set else ''}"
        f"<br>Hamming distance: <b>{search_result.all_hamming_distances[i]} / {nbits} bits differ</b>"
        f"<br>{corpus[i][:65]}"
        for i in ranked
    ][::-1]

    fig = go.Figure(
        go.Bar(
            x=dists,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(226,232,240,0.22)", width=1)),
            text=[f"{d} bits" for d in dists],
            textposition="outside",
            hovertext=hovers,
            hoverinfo="text",
        )
    )
    k = search_result.top_k
    if 0 < k < len(ranked):
        cutoff = int(search_result.all_hamming_distances[ranked[k - 1]])
        fig.add_vline(
            x=cutoff,
            line_dash="dash",
            line_color="#22D3EE",
            line_width=1.5,
            annotation_text=f"Top-{k} cutoff ({cutoff})",
            annotation_position="top right",
            annotation_font_color="#22D3EE",
        )
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=f"Exhaustive Hamming Distance Scan (all {len(corpus)} binary codes)",
        xaxis_title=f"Hamming Distance — bit differences out of {nbits} (lower is closer)",
        xaxis=dict(range=[0, max(nbits, max(dists) + 3)], gridcolor="rgba(148,163,184,0.12)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.08)"),
        height=max(320, 36 * len(corpus) + 95),
        showlegend=False,
    )
    return fig


def _make_binary_heatmap(
    artifact: core.LSHIndexArtifact,
    search_result: core.LSHSearchResult,
) -> tuple[go.Figure, bool]:
    max_bits_shown = 32
    is_subset = artifact.nbits > max_bits_shown
    bits_slice = artifact.binary_bits[:, :max_bits_shown]
    q_slice = search_result.query_bits[:max_bits_shown]
    col_labels = [f"b{i}" for i in range(bits_slice.shape[1])]

    matrix = np.vstack([bits_slice, q_slice.reshape(1, -1)])
    row_labels = [f"Doc {i} ({search_result.all_hamming_distances[i]} diff)" for i in range(artifact.ntotal)] + ["Query q"]

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=col_labels,
            y=row_labels,
            colorscale=[[0.0, "#0F172A"], [1.0, "#22D3EE"]],
            showscale=False,
            text=matrix if (bits_slice.shape[1] <= 24 and artifact.ntotal <= 24) else None,
            texttemplate="%{text}" if (bits_slice.shape[1] <= 24 and artifact.ntotal <= 24) else None,
            textfont={"size": 10, "color": "#0B1020"},
            xgap=1,
            ygap=1,
            hovertemplate="Row: %{y}<br>Bit: %{x}<br>Value: %{z}<extra></extra>",
        )
    )
    sub = f" (showing first {max_bits_shown} of {artifact.nbits} bits)" if is_subset else f" (all {artifact.nbits} bits)"
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=f"Stored Binary Codes Matrix{sub}",
        xaxis=dict(title="Bit Position"),
        yaxis=dict(autorange="reversed"),
        height=max(320, 28 * (artifact.ntotal + 1) + 95),
    )
    return fig, is_subset


def _make_lsh_pca_map(
    artifact: core.LSHIndexArtifact,
    search_result: core.LSHSearchResult,
    corpus: list[str],
    query_text: str,
) -> go.Figure:
    n_samples, n_features = artifact.stored_vectors.shape
    if n_samples < 2 or n_features < 2:
        docs_2d = np.zeros((n_samples, 2), dtype=np.float32)
        q_2d = np.zeros(2, dtype=np.float32)
        rx, ry = 0.0, 0.0
    else:
        pca = PCA(n_components=2, random_state=42)
        docs_2d = pca.fit_transform(artifact.stored_vectors).astype(np.float32)
        q_2d = pca.transform(search_result.query_vector.reshape(1, -1))[0].astype(np.float32)
        rx = float(pca.explained_variance_ratio_[0])
        ry = float(pca.explained_variance_ratio_[1])

    top_set = set(search_result.returned_ids)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=docs_2d[:, 0],
            y=docs_2d[:, 1],
            mode="markers+text" if artifact.ntotal <= 20 else "markers",
            text=[f"D{i}" for i in range(artifact.ntotal)] if artifact.ntotal <= 20 else None,
            textposition="top center",
            textfont=dict(size=10, color="#F8FAFC"),
            name="Corpus Docs",
            marker=dict(
                size=[17 if i in top_set else 10 for i in range(artifact.ntotal)],
                color=[int(d) for d in search_result.all_hamming_distances],
                colorscale="Tealgrn_r",
                showscale=True,
                colorbar=dict(title="Hamming<br>diff"),
                line=dict(
                    color=["#34D399" if i in top_set else "#0F172A" for i in range(artifact.ntotal)],
                    width=[3.0 if i in top_set else 1.2 for i in range(artifact.ntotal)],
                ),
            ),
            hovertext=[
                f"<b>Doc {i}</b>{' · TOP-K' if i in top_set else ''}"
                f"<br>Hamming diff: <b>{search_result.all_hamming_distances[i]} / {artifact.nbits}</b>"
                f"<br>Code: {_format_bits(artifact.code_strings[i])}"
                f"<br>{corpus[i][:55]}"
                for i in range(artifact.ntotal)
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
            marker=dict(size=20, symbol="star", color="#22D3EE", line=dict(color="#F8FAFC", width=1.6)),
            hovertext=[f"<b>Query q</b><br>Code: {_format_bits(search_result.query_code_string)}<br>{query_text}"],
            hoverinfo="text",
        )
    )
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=f"2D PCA Map Colored by Hamming Distance ({(rx+ry)*100:.1f}% var)",
        xaxis=dict(title=f"PC1 ({rx*100:.1f}% var)", gridcolor="rgba(148,163,184,0.12)"),
        yaxis=dict(title=f"PC2 ({ry*100:.1f}% var)", gridcolor="rgba(148,163,184,0.12)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        height=420,
    )
    return fig


def render_lsh_lesson(
    selected_mode: str,
    target_dim: int | None,
    reduction_method: str,
    top_k: int,
    nbits: int,
    show_exact_baseline: bool,
) -> None:
    """Render the full 7-part LSH (IndexLSH) lesson."""
    st.markdown('<span class="vl-kicker">Index Lesson 04 • Binary Codes &amp; Hamming Distance</span>', unsafe_allow_html=True)
    st.markdown('<h1 class="vl-hero-title">LSH Index (IndexLSH)</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="vl-hero-sub">Locality-Sensitive Hashing compresses each float32 vector into a tiny '
        '<strong>binary code</strong> (<code>nbits</code> of <code>0</code>s and <code>1</code>s) using random '
        'hyperplanes. When a query arrives, FAISS encodes the query to bits and ranks every stored code by '
        '<strong>Hamming distance</strong> (number of differing bits — lower is closer).</p>',
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # Part 1 — Curated Sample Corpus & Query
    # -----------------------------------------------------------------------
    _section_header(
        "Part 1 • Data & Query",
        "Curated Sample Corpus & Search Query",
        "Drag nbits in the sidebar to see how more bits improve recall while shrinking compression!",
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
            f'<span style="font-size:0.76rem; color:#F59E0B; font-weight:600;">Hamming Distance (bits)</span>'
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
        st.error("Add at least one sentence to the corpus to build the LSH index.")
        return
    if not query_text.strip():
        st.error("Enter a search query to run LSH retrieval.")
        return

    try:
        artifact = core.build_lsh_index(
            corpus,
            mode=selected_mode,
            nbits=nbits,
            target_dim=target_dim,
            reduction_method=reduction_method,
        )
        search_result = core.search_lsh_index(
            artifact,
            query_text=query_text.strip(),
            top_k=top_k,
        )
    except core.ZeroVectorError as exc:
        st.error(str(exc), icon="🚫")
        return
    except RuntimeError as exc:
        st.error(str(exc), icon="⚠️")
        return

    st.markdown(
        f'<div class="vl-kpi-grid">'
        f'<div class="vl-kpi-card"><div class="vl-kpi-label">Stored Codes (N)</div>'
        f'<div class="vl-kpi-value">{artifact.ntotal}</div>'
        f'<div class="vl-kpi-foot">All codes scanned / query</div></div>'
        f'<div class="vl-kpi-card"><div class="vl-kpi-label">Code Length (nbits)</div>'
        f'<div class="vl-kpi-value">{artifact.nbits} bits</div>'
        f'<div class="vl-kpi-foot">{artifact.code_size_bytes} bytes / vector</div></div>'
        f'<div class="vl-kpi-card"><div class="vl-kpi-label">Binary Code Memory</div>'
        f'<div class="vl-kpi-value">{artifact.bytes_codes:,} B</div>'
        f'<div class="vl-kpi-foot">vs {artifact.bytes_flat_float32:,} B float32</div></div>'
        f'<div class="vl-kpi-card"><div class="vl-kpi-label">Compression Ratio</div>'
        f'<div class="vl-kpi-value">{artifact.compression_ratio:.1f}×</div>'
        f'<div class="vl-kpi-foot">Smaller than raw Flat</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "Important: FAISS `IndexLSH` always ranks by **Hamming distance** (not cosine similarity or Euclidean L2), "
        "and it scans **all stored binary codes** rather than probing hash buckets."
    )

    # -----------------------------------------------------------------------
    # Part 2 — Hero Algorithm Image
    # -----------------------------------------------------------------------
    _section_header(
        "Part 2 • Visual Overview",
        "How LSH Works at a Glance",
        "Random hyperplanes → compact binary codes → XOR Hamming scan → smallest bit-difference Top-K.",
    )
    if LSH_HERO_IMAGE_PATH.exists():
        st.markdown('<div class="vl-card" style="padding:0.75rem;">', unsafe_allow_html=True)
        st.image(
            str(LSH_HERO_IMAGE_PATH),
            caption="LSH (IndexLSH): Project onto random hyperplanes → Encode as 0/1 binary codes → Scan all codes with Hamming distance → Top-K.",
            width="stretch",
        )
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("Hero diagram image not found at `assets/lsh_index_flow.png`.")

    # -----------------------------------------------------------------------
    # Part 3 — Flow Diagram & Precise Definitions
    # -----------------------------------------------------------------------
    _section_header(
        "Part 3 • Flow & Definitions",
        "Step-by-Step Pipeline & Exact LSH Terminology",
        "Every concept behind FAISS IndexLSH binary encoding and Hamming ranking.",
    )

    st.markdown(
        f'<div class="vl-flow-grid">'
        f'<div class="vl-flow-card">'
        f'<div class="vl-flow-stage">Stage 1 • Project</div>'
        f'<div class="vl-flow-name">Random Hyperplanes</div>'
        f'<div class="vl-flow-body">Rotate vectors and project onto <b>nbits = {artifact.nbits}</b> random planes passing through the origin. Each side gives a sign (<code>+</code> or <code>−</code>).</div>'
        f'<div class="vl-flow-formula">p = R · v</div>'
        f'</div>'
        f'<div class="vl-flow-card store">'
        f'<div class="vl-flow-stage">Stage 2 • Encode</div>'
        f'<div class="vl-flow-name">Binary Codes</div>'
        f'<div class="vl-flow-body">Save <b>1</b> if projection &ge; 0 else <b>0</b>. Packed into just <b>{artifact.code_size_bytes} bytes/vector</b> ({artifact.compression_ratio:.1f}× smaller than float32).</div>'
        f'<div class="vl-flow-formula">bⱼ = 1 if pⱼ &ge; 0 else 0</div>'
        f'</div>'
        f'<div class="vl-flow-card query">'
        f'<div class="vl-flow-stage">Stage 3 • Scan</div>'
        f'<div class="vl-flow-name">XOR + Popcount</div>'
        f'<div class="vl-flow-body">Encode query <b>q</b> into <b>{artifact.nbits}</b> bits and count differing bits against <b>every</b> stored binary code using fast CPU XOR + popcount.</div>'
        f'<div class="vl-flow-formula">d = popcount(q_b XOR v_b)</div>'
        f'</div>'
        f'<div class="vl-flow-card retrieve">'
        f'<div class="vl-flow-stage">Stage 4 • Retrieve</div>'
        f'<div class="vl-flow-name">Smallest Bit Diff</div>'
        f'<div class="vl-flow-body">Sort ascending by Hamming distance (<code>0</code> = identical code) and return the <b>K = {search_result.top_k}</b> closest documents.</div>'
        f'<div class="vl-flow-formula">argsort(+d)[:K]</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="vl-def-grid">'
        '<div class="vl-def-item"><span class="vl-def-term">nbits</span> — Number of bits per binary code (<code>ceil(nbits/8)</code> bytes). More bits preserve finer angles and raise recall, using more bytes.</div>'
        '<div class="vl-def-item"><span class="vl-def-term">Hamming Distance</span> — Number of bit positions where two binary codes differ. Range is <code>0</code> (identical) to <code>nbits</code> (completely opposite).</div>'
        '<div class="vl-def-item"><span class="vl-def-term">XOR &amp; Popcount</span> — CPUs compute <code>a XOR b</code> (1 where bits differ) and count the <code>1</code>s in a single ultra-fast instruction.</div>'
        '<div class="vl-def-item"><span class="vl-def-term">SimHash Intuition</span> — Vectors pointing in a similar direction usually fall on the <i>same side</i> of random planes, so they share most bits.</div>'
        '<div class="vl-def-item"><span class="vl-def-term">FAISS Honesty Note</span> — Unlike classic textbook hash-bucket LSH, FAISS <code>IndexLSH</code> scans <b>all stored binary codes</b> directly—no bucket probing.</div>'
        '<div class="vl-def-item"><span class="vl-def-term">Metric Difference</span> — Because LSH ranks by integer Hamming distance, ties are common at low <code>nbits</code> and ranking differs from exact cosine similarity.</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # Part 4 — Build & Storage
    # -----------------------------------------------------------------------
    _section_header(
        "Part 4 • Build & Storage",
        "Inside the Binary Codes & Bit-Flip Math",
        f"Exact packed binary codes extracted via index.sa_encode() ({artifact.ntotal} codes × {artifact.code_size_bytes} bytes = {artifact.bytes_codes:,} bytes).",
    )
    st.caption(artifact.corpus_embeddings.note)

    b_tab1, b_tab2, b_tab3 = st.tabs(
        ["1. Stored Binary Codes", "2. Bit-Flip Inspector (XOR)", "3. Compression vs. Flat"]
    )

    with b_tab1:
        st.markdown(
            "**What this tab shows:** The actual **`0`/`1` binary code** stored inside FAISS for every sentence "
            "(packed little-endian into uint8 bytes). Notice the query's binary code right below for comparison."
        )
        code_rows = []
        for i in range(artifact.ntotal):
            hex_code = " ".join(f"{int(b):02X}" for b in artifact.packed_codes[i])
            code_rows.append(
                {
                    "ID": f"Doc {i}",
                    "Hamming Diff": int(search_result.all_hamming_distances[i]),
                    f"Binary Code ({artifact.nbits} bits)": _format_bits(artifact.code_strings[i]),
                    "Hex Bytes": hex_code if artifact.code_size_bytes <= 8 else hex_code[:23] + "…",
                    "Sentence": corpus[i][:48] + ("…" if len(corpus[i]) > 48 else ""),
                }
            )
        st.dataframe(pd.DataFrame(code_rows), width="stretch", hide_index=True)
        st.caption(
            f"Query q binary code: **`{_format_bits(search_result.query_code_string)}`** · Built in {artifact.build_time_ms:.3f} ms."
        )

    with b_tab2:
        st.markdown(
            "**What this tab shows:** Compare **Query `q`'s bits** against any single document **bit by bit**. "
            "Every time `q_bit != doc_bit`, `XOR = 1` adds **`+1`** to the Hamming distance."
        )
        inspect_id = st.selectbox(
            "Compare Query q bits against:",
            options=search_result.ranked_ids,
            format_func=lambda i: f"Doc {i} (Hamming diff = {search_result.all_hamming_distances[i]} / {artifact.nbits}) — {corpus[i][:48]}",
            key="lsh_bit_doc",
        )
        doc_bits = artifact.binary_bits[inspect_id]
        q_bits = search_result.query_bits
        xor_bits = (q_bits != doc_bits).astype(np.uint8)
        total_diff = int(np.sum(xor_bits))
        st.dataframe(
            pd.DataFrame(
                {
                    "Bit": [f"b{j}" for j in range(artifact.nbits)],
                    "Query q bit": q_bits.astype(int),
                    f"Doc {inspect_id} bit": doc_bits.astype(int),
                    "XOR (diff?)": xor_bits.astype(int),
                    "Match": ["✓ same" if x == 0 else "✗ flip (+1)" for x in xor_bits],
                }
            ),
            width="stretch",
            hide_index=True,
            height=300,
        )
        st.caption(
            f"Sum of `XOR` column = **`{total_diff}`** differing bits out of `{artifact.nbits}` "
            f"({artifact.nbits - total_diff} matching bits)."
        )

    with b_tab3:
        st.markdown(
            "**What this tab shows:** Why engineers use binary quantization/LSH — dramatic memory savings "
            f"compared to storing raw float32 vectors in `Flat` (**{artifact.compression_ratio:.1f}× smaller** here)."
        )
        mem_df = pd.DataFrame(
            [
                {"Index": "Flat (float32)", "Formula": f"{artifact.ntotal} × {artifact.dim} × 4 B", "Size": f"{artifact.bytes_flat_float32:,} B"},
                {"Index": f"LSH ({artifact.nbits} bits)", "Formula": f"{artifact.ntotal} × {artifact.code_size_bytes} B", "Size": f"{artifact.bytes_codes:,} B"},
                {"Index": "Savings", "Formula": "Flat ÷ LSH", "Size": f"{artifact.compression_ratio:.1f}× smaller"},
            ]
        )
        st.dataframe(mem_df, width="stretch", hide_index=True)

    # -----------------------------------------------------------------------
    # Part 5 — Query & Retrieval
    # -----------------------------------------------------------------------
    _section_header(
        "Part 5 • Query & Retrieval",
        "Hamming Distance Ranking (Lower Is Closer)",
        f"Query encoded into {artifact.nbits} bits and compared against all {artifact.ntotal} stored codes.",
    )

    st.markdown(
        f'<div class="vl-card" style="padding:0.75rem 1rem;">'
        f'<span style="font-size:0.74rem; color:#94A3B8; font-weight:700; letter-spacing:0.06em;">QUERY BINARY CODE</span><br>'
        f'<span class="mono" style="font-size:0.95rem; color:#22D3EE; font-weight:700;">{_format_bits(search_result.query_code_string)}</span>'
        f'<span style="font-size:0.8rem; color:#94A3B8; margin-left:0.75rem;">({artifact.nbits} bits · {artifact.code_size_bytes} bytes)</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    top_set = set(search_result.returned_ids)
    st.markdown(f"**Ranked Results** *(search {search_result.search_time_ms:.3f} ms — illustrative)*")
    for rank, doc_id in enumerate(search_result.ranked_ids, start=1):
        diff = int(search_result.all_hamming_distances[doc_id])
        is_hit = doc_id in top_set
        card_cls = "vl-hit-card" if is_hit else "vl-miss-card"
        hit_badge = (
            '<span class="vl-badge" style="background:rgba(52,211,153,0.18);color:#34D399;border:1px solid rgba(52,211,153,0.4);">TOP-K</span>'
            if is_hit
            else ""
        )
        sc_color = "#34D399" if is_hit else "#94A3B8"
        st.markdown(
            f'<div class="{card_cls}">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.2rem;">'
            f'<div><span style="font-weight:700;color:#F8FAFC;">#{rank} · Doc {doc_id}</span> '
            f'{hit_badge}'
            f'<span class="mono" style="font-size:0.74rem;color:#94A3B8;margin-left:0.45rem;">{_format_bits(artifact.code_strings[doc_id], 16)}</span></div>'
            f'<span class="mono" style="font-weight:700;color:{sc_color};">{diff} / {artifact.nbits} bits diff</span>'
            f'</div>'
            f'<div style="font-size:0.84rem;color:#CBD5E1;">{corpus[doc_id]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    if show_exact_baseline:
        st.markdown("#### Optional Exact Cosine Baseline & Recall@K")
        flat_art = core.build_flat_index(
            corpus,
            mode=selected_mode,
            target_dim=target_dim,
            reduction_method=reduction_method,
            metric=core.METRIC_COSINE,
        )
        flat_res = core.search_flat_index(flat_art, query_text=query_text.strip(), top_k=top_k)
        recall = core.compute_exact_recall(search_result.returned_ids, flat_res.ranked_ids, top_k)
        m1, m2, m3 = st.columns(3)
        m1.metric(f"Recall@{top_k}", f"{recall * 100:.0f}%")
        m2.metric("LSH Returned IDs", str(search_result.returned_ids))
        m3.metric("Exact Cosine IDs", str(flat_res.returned_ids))
        st.caption(
            "Recall compares LSH's Hamming-distance Top-K against exact **Cosine** Top-K. "
            "Ties at low `nbits` can lower recall — try raising **`nbits`** to 64 or 128!"
        )

    # -----------------------------------------------------------------------
    # Part 6 — Interactive Plotly Visualizations
    # -----------------------------------------------------------------------
    _section_header(
        "Part 6 • Interactive Visualizations",
        "Hamming Distances, Binary Code Heatmap & Geometry",
        "Inspect every bit stored inside FAISS and how bit differences relate to vector position.",
    )

    v1, v2 = st.columns([1.0, 1.15], gap="large")
    with v1:
        st.plotly_chart(_make_hamming_bar_chart(corpus, search_result, artifact.nbits), width="stretch")
    with v2:
        st.plotly_chart(_make_lsh_pca_map(artifact, search_result, corpus, query_text.strip()), width="stretch")
        st.caption(
            "Projection note: 2D PCA is for intuition only. Real LSH encodes full vectors via random hyperplanes and compares binary codes."
        )

    hm_fig, _ = _make_binary_heatmap(artifact, search_result)
    st.plotly_chart(hm_fig, width="stretch")

    # -----------------------------------------------------------------------
    # Part 7 — Runnable Python Code & Live Output + Takeaways
    # -----------------------------------------------------------------------
    _section_header(
        "Part 7 • Code & Live Output",
        "Build & Search This Exact LSH Index in Python",
        "Copy-ready FAISS code synced to your active nbits, embedding mode, and query.",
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

    python_code = (
        f"import faiss\n"
        f"import numpy as np\n\n"
        f"sentences = corpus  # {artifact.ntotal} sentences\n"
        f"query = {query_text.strip()!r}\n\n"
        f"# 1. Embed & L2-normalize -> float32 ({artifact.ntotal}, {artifact.dim})\n"
        f"{embed_snippet}\n"
        f"faiss.normalize_L2(vectors)\n"
        f"faiss.normalize_L2(q_vec)\n\n"
        f"# 2. Build IndexLSH with {artifact.nbits}-bit binary codes ({artifact.code_size_bytes} bytes/vec)\n"
        f"index = faiss.IndexLSH({artifact.dim}, {artifact.nbits}, True, False)\n"
        f"index.train(vectors)\n"
        f"index.add(vectors)\n\n"
        f"# 3. Scan all binary codes by Hamming distance\n"
        f"hamming_dists, indices = index.search(q_vec, k={search_result.top_k})\n"
        f"for rank, (doc_id, dist) in enumerate(zip(indices[0], hamming_dists[0]), 1):\n"
        f"    print(f'#{{rank}} Doc {{doc_id}} | diff={{int(dist)}}/{artifact.nbits} bits | {{sentences[doc_id]}}')"
    )

    out_lines = [
        f"ntotal={artifact.ntotal}, nbits={artifact.nbits}, code_bytes={artifact.code_size_bytes} ({artifact.compression_ratio:.1f}x smaller)",
        f"query_bits={search_result.query_code_string}",
    ]
    for rank, (doc_id, dist) in enumerate(
        zip(search_result.returned_ids, search_result.returned_distances), start=1
    ):
        out_lines.append(f"#{rank} Doc {doc_id} | diff={dist}/{artifact.nbits} bits | {corpus[doc_id]}")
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
        '<div class="vl-def-item"><span class="vl-def-term">Massive Memory Savings</span> — Binary codes shrink vectors dramatically (e.g., 384-D float32 = 1536 B vs. 64-bit LSH = 8 B → <b>192× smaller</b>).</div>'
        '<div class="vl-def-item"><span class="vl-def-term">No Bucket Probing in FAISS</span> — Textbook LSH talks about hash buckets; FAISS <code>IndexLSH</code> instead scans <b>every stored binary code</b> using fast XOR + popcount.</div>'
        '<div class="vl-def-item"><span class="vl-def-term">Hamming ≠ Cosine</span> — Integer bit differences cause ties and coarse ranking at small <code>nbits</code>. Increase <code>nbits</code> (e.g., 64, 128) for better accuracy.</div>'
        '<div class="vl-def-item"><span class="vl-def-term">All 4 Lessons Complete</span> — You\'ve mastered exact scan (<b>Flat</b>), clusters (<b>IVF</b>), graphs (<b>HNSW</b>), and binary codes (<b>LSH</b>)!</div>'
        '</div>',
        unsafe_allow_html=True,
    )
