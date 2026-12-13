# VectorVision — Interactive Vector Index Learning App

VectorVision is a local, interactive Streamlit playground that teaches how vector indexes are **built, stored, and queried** from first principles.

## All 4 Lessons Included (7-Part Standard)
1. **Flat (`IndexFlatIP` / `IndexFlatL2`)** — Exact brute-force scan in `(N, D)` matrix with Cosine, Dot Product, and Euclidean (L2) switching, side-by-side metric comparison, and scaling calculator.
2. **IVF Flat (`IndexIVFFlat`)** — K-means centroids, inverted list buckets, `nlist` / `nprobe` controls, two-stage routing & candidate scan, and optional exact Recall@K check.
3. **HNSW (`IndexHNSWFlat`)** — Multi-layer proximity graph extracted directly from FAISS (`entry_point`, levels, real stored neighbor links), interactive **3D multi-layer graph**, 2D layer slice, and degree distribution.
4. **LSH (`IndexLSH`)** — Random-hyperplane binary codes, exact `0`/`1` bit matrix & XOR bit-flip inspector, Hamming distance ranking, binary heatmap, and compression ratio vs. float32 Flat.

Every lesson follows the same **7-part learning arc**: curated corpus & query → bespoke generated hero diagram → flow & definitions → build & storage tables → query & worked math → interactive Plotly visuals → live runnable Python code & output + key takeaways.

## Quickstart (macOS / Python 3.12 + `uv`)

```bash
uv sync
uv run streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

## Embedding Modes & Dimension Slider

1. **Semantic Search — `all-MiniLM-L6-v2` (default, Hugging Face):** Real 384-D sentence-level semantic vectors cached locally. Choose **`First D dims (truncate)`** (`2..384`), **`PCA (max variance)`** (`2..min(N, 384)`), or **full native 384-D**.
2. **Transparent Math — `HashingVectorizer` (10 dims):** Counts words/bigrams into 10 hash slots with collision inspection (zero pretrained model).

## Run Tests

```bash
uv run python -m unittest discover -s tests -v
```
