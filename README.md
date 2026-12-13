# VectorVision — Interactive Vector Index Learning App

VectorVision is a local, interactive Streamlit playground that teaches how vector indexes are **built, stored, and queried** from first principles.

## Current Milestone: Lesson 01 — Flat Index (`IndexFlatIP`)
Sets the reusable **6-part Index Lesson Standard**:
1. **Curated Sample Corpus & Editable Query**
2. **Hero Algorithm Image** (`assets/flat_index_flow.png`)
3. **Structured Flow Diagram & Precise Definitions**
4. **Build & Storage Walkthrough** (stored `(N, D)` matrix, hash slot/collision inspector, worked L2 normalization math)
5. **Query & Retrieval Walkthrough** (ranked results + interactive element-wise dot product calculation)
6. **Interactive Plotly Visualizations** (similarity score bar chart, 2D PCA semantic map with query rays, vector & query heatmap)

Upcoming lessons using the same template: **IVF (`IndexIVFFlat`)**, **HNSW (`IndexHNSWFlat`)**, and **LSH (`IndexLSH`)**.

## Quickstart (macOS / Python 3.12 + `uv`)

```bash
uv sync
uv run streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

## Embedding Modes & Dimension Slider

1. **Semantic Search — `all-MiniLM-L6-v2` (default, Hugging Face):** Encodes real 384-D sentence-level semantic vectors locally. Use the **Represented dimensions (`D`)** slider (`2` to `min(N, 384)`, default **`6`**) to compress with corpus-fitted PCA, or toggle **Use full native 384-D vectors**.
2. **Transparent Math — `HashingVectorizer` (8 or 10 dims):** Counts words/bigrams into hash slots with collision inspection (lexical matching, zero pretrained model).

## Similarity / Distance Metrics

Switch live in the sidebar to see how storage and math change:
- **Cosine Similarity** (`IndexFlatIP` on **L2-normalized** vectors; higher = closer)
- **Dot Product / Inner Product** (`IndexFlatIP` on **raw** vectors; sensitive to magnitude; higher = closer)
- **Euclidean Distance (L2)** (`IndexFlatL2` on **raw** vectors; lower = closer, with `√` taken from FAISS's squared L2 output for display)

`sentence-transformers` downloads `all-MiniLM-L6-v2` (~90 MB) into the local Hugging Face cache on first run; subsequent runs work offline.

## Run Tests

```bash
uv run python -m unittest discover -s tests -v
```
