"""Core embedding, FAISS Flat index, math walkthrough, and projection helpers."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
import time
from typing import Any

# Prevent macOS Apple Silicon libomp duplicate-runtime crash between faiss-cpu & torch
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import faiss
import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import HashingVectorizer

faiss.omp_set_num_threads(1)

# ---------------------------------------------------------------------------
# Constants & Curated Sample Corpus
# ---------------------------------------------------------------------------

EMBEDDING_MINILM = "Semantic Search: all-MiniLM-L6-v2 (HF)"
EMBEDDING_HASH_10 = "Transparent Math: HashingVectorizer (10 dims)"

MINILM_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

EMBEDDING_MODES = [
    EMBEDDING_MINILM,
    EMBEDDING_HASH_10,
]

REDUCTION_TRUNCATE = "First D dims (truncate)"
REDUCTION_PCA = "PCA (max variance)"
REDUCTION_METHODS = [
    REDUCTION_TRUNCATE,
    REDUCTION_PCA,
]

METRIC_COSINE = "Cosine Similarity"
METRIC_DOT = "Dot Product (Inner Product)"
METRIC_L2 = "Euclidean Distance (L2)"

METRIC_OPTIONS = [
    METRIC_COSINE,
    METRIC_DOT,
    METRIC_L2,
]

METRIC_METADATA: dict[str, dict[str, Any]] = {
    METRIC_COSINE: {
        "faiss_class": "IndexFlatIP",
        "uses_normalization": True,
        "higher_is_better": True,
        "short_label": "Cosine (IP + L2 norm)",
        "score_label": "Cosine Similarity",
        "formula": "q · vᵢ (unit vectors)",
        "description": "L2-normalizes vectors so inner product equals cosine similarity (angle only, range −1 to 1).",
    },
    METRIC_DOT: {
        "faiss_class": "IndexFlatIP",
        "uses_normalization": False,
        "higher_is_better": True,
        "short_label": "Dot Product (raw IP)",
        "score_label": "Dot Product",
        "formula": "q · vᵢ (raw vectors)",
        "description": "Raw inner product without L2 normalization: sensitive to both direction AND vector magnitude.",
    },
    METRIC_L2: {
        "faiss_class": "IndexFlatL2",
        "uses_normalization": False,
        "higher_is_better": False,
        "short_label": "Euclidean (L2²)",
        "score_label": "Euclidean Distance (L2)",
        "formula": "√Σ (qⱼ − vᵢⱼ)²",
        "description": "Straight-line distance between raw vectors. Lower distance means closer match (0 = identical).",
    },
}

DEFAULT_QUERY = "dog playing outside in the park"

DEFAULT_CORPUS_ITEMS: list[dict[str, str]] = [
    {
        "topic": "Pets",
        "text": "The playful golden puppy chased a red ball across the yard.",
    },
    {
        "topic": "Pets",
        "text": "A fluffy dog loves running in the sunny park with kids.",
    },
    {
        "topic": "Food",
        "text": "Fresh homemade pasta with basil tomato sauce tastes amazing.",
    },
    {
        "topic": "Food",
        "text": "She baked warm sourdough bread with roasted garlic olive oil.",
    },
    {
        "topic": "Space",
        "text": "Astronauts orbited the planet and repaired the space telescope.",
    },
    {
        "topic": "Space",
        "text": "New rockets launch satellites into deep orbit around Earth.",
    },
    {
        "topic": "Travel",
        "text": "We booked a scenic train journey through the snowy Alps.",
    },
    {
        "topic": "Travel",
        "text": "Summer flights to coastal islands are cheapest in May.",
    },
]

DEFAULT_CORPUS = [item["text"] for item in DEFAULT_CORPUS_ITEMS]

EXTRA_CORPUS_16_ITEMS: list[dict[str, str]] = [
    {"topic": "Pets", "text": "Our rescue cat enjoys napping near the warm living room window."},
    {"topic": "Pets", "text": "Training a young beagle puppy requires patience and tasty treats."},
    {"topic": "Food", "text": "Crispy wood-fired pizza topped with fresh mozzarella and pepperoni."},
    {"topic": "Food", "text": "Spicy vegetable curry served hot over fragrant jasmine rice."},
    {"topic": "Space", "text": "The Mars rover collects rock samples inside an ancient crater."},
    {"topic": "Space", "text": "Astronomers spotted a distant exoplanet orbiting a dim red star."},
    {"topic": "Travel", "text": "Backpacking along rugged mountain trails offers breathtaking views."},
    {"topic": "Travel", "text": "The night ferry arrives at the quiet harbor town before sunrise."},
]

PRESET_CORPUS_16_ITEMS = DEFAULT_CORPUS_ITEMS + EXTRA_CORPUS_16_ITEMS
PRESET_CORPUS_16 = [item["text"] for item in PRESET_CORPUS_16_ITEMS]

EXTRA_CORPUS_40_ITEMS: list[dict[str, str]] = [
    # Pets (+10)
    {"topic": "Pets", "text": "The curious kitten batted softly at a dangling feather toy."},
    {"topic": "Pets", "text": "Dogs need daily walks and fresh water to stay healthy."},
    {"topic": "Pets", "text": "Our parrot mimics morning alarm sounds from the kitchen."},
    {"topic": "Pets", "text": "She adopted a gentle senior hound from the animal shelter."},
    {"topic": "Pets", "text": "Hamsters love running on squeaky wheels late at night."},
    {"topic": "Pets", "text": "The border collie herded sheep cleanly across the hillside."},
    {"topic": "Pets", "text": "Goldfish swim calmly around plastic plants in the glass tank."},
    {"topic": "Pets", "text": "Regular vet checkups keep indoor cats safe and active."},
    {"topic": "Pets", "text": "A tiny dachshund barked excitedly at the mail carrier."},
    {"topic": "Pets", "text": "Brushing a fluffy rabbit helps prevent tangled winter fur."},
    # Food (+10)
    {"topic": "Food", "text": "Warm cinnamon pancakes drizzled with pure maple syrup."},
    {"topic": "Food", "text": "He simmered rich ramen broth with mushrooms and soft eggs."},
    {"topic": "Food", "text": "Grilled salmon seasoned with lemon zest and fresh dill."},
    {"topic": "Food", "text": "Crispy French fries dipped in tangy homemade garlic aioli."},
    {"topic": "Food", "text": "Fresh mango smoothie blended with yogurt and a pinch of mint."},
    {"topic": "Food", "text": "Dark chocolate brownies baked until fudgy in the center."},
    {"topic": "Food", "text": "Crunchy garden salad tossed with cucumbers and feta cheese."},
    {"topic": "Food", "text": "Steaming bowls of lentil soup tasted great on a rainy night."},
    {"topic": "Food", "text": "Avocado toast topped with chili flakes and a poached egg."},
    {"topic": "Food", "text": "Handmade dumplings steamed gently inside a bamboo basket."},
    # Space (+10)
    {"topic": "Space", "text": "The James Webb telescope captures infrared light from early galaxies."},
    {"topic": "Space", "text": "Saturn rings consist of billions of sparkling ice particles."},
    {"topic": "Space", "text": "Solar flares can disrupt radio signals and GPS navigation."},
    {"topic": "Space", "text": "Comets develop glowing tails as they approach the warm Sun."},
    {"topic": "Space", "text": "Black holes bend nearby spacetime with extreme gravity."},
    {"topic": "Space", "text": "Lunar landers test autonomous navigation near crater rims."},
    {"topic": "Space", "text": "Engineers calibrate antennas for deep space probe telemetry."},
    {"topic": "Space", "text": "Jupiter shows swirling storm bands and a giant red spot."},
    {"topic": "Space", "text": "Microgravity research aboard the station studies bone density."},
    {"topic": "Space", "text": "Reusable boosters land vertically on floating ocean barges."},
    # Travel (+10)
    {"topic": "Travel", "text": "A morning stroll through cobblestone streets revealed hidden cafes."},
    {"topic": "Travel", "text": "We rented a kayak to paddle across the calm emerald lagoon."},
    {"topic": "Travel", "text": "Direct overnight buses connect major coastal cities affordably."},
    {"topic": "Travel", "text": "Packing light carry-on luggage speeds up airport security."},
    {"topic": "Travel", "text": "Cherry blossoms framed the quiet temple garden in spring."},
    {"topic": "Travel", "text": "Guided desert safaris end with stargazing beside a campfire."},
    {"topic": "Travel", "text": "The historic cable car climbs steeply up the foggy hillside."},
    {"topic": "Travel", "text": "Travelers exchanged local currency before boarding the express train."},
    {"topic": "Travel", "text": "Autumn foliage turns the national park valley brilliant orange."},
    {"topic": "Travel", "text": "A cozy mountain cabin offered panoramic sunrise views."},
]

PRESET_CORPUS_56_ITEMS = PRESET_CORPUS_16_ITEMS + EXTRA_CORPUS_40_ITEMS
PRESET_CORPUS_56 = [item["text"] for item in PRESET_CORPUS_56_ITEMS]

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ZeroVectorError(ValueError):
    """Raised when one or more inputs produce a zero-norm vector."""

    def __init__(self, labels: list[str], message: str | None = None) -> None:
        self.labels = labels
        detail = message or (
            "Zero vector detected for: "
            + ", ".join(labels)
            + ". Add meaningful words or switch embedding mode."
        )
        super().__init__(detail)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class HashFeatureDetail:
    """Mapping of a single token or bigram into a hash slot."""

    feature: str
    slot: int
    raw_value: float


@dataclass
class HashBreakdown:
    """Transparent hashing breakdown for a single piece of text."""

    text: str
    features: list[HashFeatureDetail]
    raw_vector: np.ndarray
    norm: float
    normalized_vector: np.ndarray
    collision_slots: dict[int, list[str]]


@dataclass
class EmbeddingResult:
    """Normalized and raw vectors plus teaching metadata."""

    mode: str
    dim: int
    raw_vectors: np.ndarray  # float32 (N, D)
    norms: np.ndarray  # float32 (N,)
    vectors: np.ndarray  # float32 (N, D), L2-normalized
    feature_labels: list[str]
    hash_breakdowns: list[HashBreakdown] | None = None
    native_dim: int | None = None
    is_compressed: bool = False
    reduction_method: str | None = None
    pca_variance_retained: float | None = None
    compressor: PCA | None = None
    note: str = ""


@dataclass
class FlatIndexArtifact:
    """Built FAISS Flat index plus exact storage metadata."""

    index: faiss.Index
    metric: str
    faiss_class: str
    uses_normalization: bool
    higher_is_better: bool
    corpus_texts: list[str]
    corpus_embeddings: EmbeddingResult
    stored_vectors: np.ndarray  # float32 (N, D) exactly as stored in FAISS
    ntotal: int
    dim: int
    bytes_per_vector: int
    total_bytes: int
    build_time_ms: float


@dataclass
class PairCalculation:
    """Worked step-by-step metric calculation for one query-document pair."""

    metric: str
    query_text: str
    doc_id: int
    doc_text: str
    dim_indices: list[int]
    feature_labels: list[str]
    q_vals: np.ndarray
    d_vals: np.ndarray
    diffs: np.ndarray
    contributions: np.ndarray  # element-wise product (IP/Cosine) or squared diff (L2)
    score: float  # cosine / dot product / Euclidean L2 distance
    squared_l2: float | None
    q_norm: float
    d_norm: float
    cosine_similarity: float
    is_subset: bool


@dataclass
class FlatSearchResult:
    """Output of a FAISS Flat search with full teaching telemetry."""

    top_k: int
    returned_ids: list[int]
    returned_scores: list[float]
    all_scores: np.ndarray  # float32 (N,) recomputed q · v[i] for display
    ranked_ids: list[int]
    search_time_ms: float
    query_embedding: EmbeddingResult


@dataclass
class IVFIndexArtifact:
    """Built FAISS IndexIVFFlat plus exact centroids and inverted list membership."""

    index: faiss.IndexIVFFlat
    quantizer: faiss.Index
    metric: str
    faiss_metric_type: int
    uses_normalization: bool
    higher_is_better: bool
    nlist: int
    corpus_texts: list[str]
    corpus_embeddings: EmbeddingResult
    stored_vectors: np.ndarray  # float32 (N, D) in active search space
    centroids: np.ndarray  # float32 (nlist, D)
    doc_cluster_ids: list[int]
    list_members: dict[int, list[int]]
    ntotal: int
    dim: int
    bytes_centroids: int
    bytes_vectors: int
    bytes_ids: int
    total_bytes: int
    build_time_ms: float


@dataclass
class IVFSearchResult:
    """Output of a FAISS IndexIVFFlat search with probe & candidate telemetry."""

    top_k: int
    nprobe: int
    returned_ids: list[int]
    returned_scores: list[float]
    centroid_scores: np.ndarray  # float32 (nlist,)
    centroid_ranked_ids: list[int]
    probed_list_ids: list[int]
    skipped_list_ids: list[int]
    probed_doc_ids: list[int]
    candidate_scores: dict[int, float]
    candidate_ranked_ids: list[int]
    search_time_ms: float
    query_embedding: EmbeddingResult
    query_vector: np.ndarray  # active search space vector (normalized or raw)


@dataclass
class HNSWIndexArtifact:
    """Built FAISS IndexHNSWFlat plus exact stored graph structure."""

    index: faiss.IndexHNSWFlat
    metric: str
    uses_normalization: bool
    higher_is_better: bool
    m: int
    ef_construction: int
    corpus_texts: list[str]
    corpus_embeddings: EmbeddingResult
    stored_vectors: np.ndarray  # float32 (N, D)
    entry_point: int
    max_level: int
    node_levels: list[int]  # max layer index per node (0-based)
    layer_nodes: dict[int, list[int]]  # layer -> sorted list of doc IDs present
    edges_by_layer: dict[int, list[tuple[int, int]]]  # directed/unique undirected pairs
    neighbors_by_layer: dict[int, dict[int, list[int]]]  # layer -> node -> neighbor IDs
    degrees_layer0: list[int]
    ntotal: int
    dim: int
    bytes_vectors: int
    bytes_graph_links: int
    total_bytes: int
    build_time_ms: float


@dataclass
class HNSWSearchResult:
    """Output of a FAISS IndexHNSWFlat search (no fabricated internal hops)."""

    top_k: int
    ef_search: int
    returned_ids: list[int]
    returned_scores: list[float]
    search_time_ms: float
    query_embedding: EmbeddingResult
    query_vector: np.ndarray


@dataclass
class LSHIndexArtifact:
    """Built FAISS IndexLSH plus exact binary codes & compression stats."""

    index: faiss.IndexLSH
    nbits: int
    code_size_bytes: int
    uses_normalization: bool
    corpus_texts: list[str]
    corpus_embeddings: EmbeddingResult
    stored_vectors: np.ndarray  # float32 (N, D) used to encode binary codes
    packed_codes: np.ndarray  # uint8 (N, code_size_bytes)
    binary_bits: np.ndarray  # uint8 (N, nbits) values in {0, 1}
    code_strings: list[str]  # e.g. ["10110010", ...]
    ntotal: int
    dim: int
    bytes_codes: int
    bytes_flat_float32: int
    compression_ratio: float
    build_time_ms: float


@dataclass
class LSHSearchResult:
    """Output of a FAISS IndexLSH search with exact Hamming distance breakdown."""

    top_k: int
    returned_ids: list[int]
    returned_distances: list[int]
    query_packed_code: np.ndarray  # uint8 (code_size_bytes,)
    query_bits: np.ndarray  # uint8 (nbits,) values in {0, 1}
    query_code_string: str
    all_hamming_distances: np.ndarray  # int32 (N,)
    ranked_ids: list[int]
    search_time_ms: float
    query_embedding: EmbeddingResult
    query_vector: np.ndarray


# ---------------------------------------------------------------------------
# Embedding Helpers
# ---------------------------------------------------------------------------


_ST_CACHE: dict[str, Any] = {}


def is_sentence_transformers_available() -> bool:
    """Check whether sentence-transformers is installed locally."""
    try:
        import sentence_transformers  # noqa: F401, PLC0415

        return True
    except Exception:
        return False


def _load_minilm_model(model_name: str = MINILM_MODEL_NAME) -> Any:
    if model_name not in _ST_CACHE:
        import torch  # noqa: PLC0415
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        torch.set_num_threads(1)
        try:
            _ST_CACHE[model_name] = SentenceTransformer(
                model_name,
                local_files_only=True,
            )
        except Exception:
            _ST_CACHE[model_name] = SentenceTransformer(model_name)
    return _ST_CACHE[model_name]


def _l2_normalize(
    raw_vectors: np.ndarray,
    labels: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """L2-normalize rows of raw_vectors, raising ZeroVectorError on zero rows."""
    raw = np.asarray(raw_vectors, dtype=np.float32)
    norms = np.linalg.norm(raw, axis=1).astype(np.float32)
    zero_labels = [labels[i] for i, n in enumerate(norms) if n <= 1e-12]
    if zero_labels:
        raise ZeroVectorError(zero_labels)
    normalized = (raw / norms[:, None]).astype(np.float32)
    return norms, normalized


def _hash_dim_from_mode(mode: str) -> int:
    if mode == EMBEDDING_HASH_10:
        return 10
    raise ValueError(f"Unsupported hashing mode: {mode}")


def _make_hashing_vectorizer(n_features: int) -> HashingVectorizer:
    # alternate_sign=False keeps raw counts intuitive & non-negative for beginners
    return HashingVectorizer(
        n_features=n_features,
        ngram_range=(1, 2),
        norm=None,
        alternate_sign=False,
        lowercase=True,
    )


def embed_texts(
    texts: list[str],
    mode: str,
    labels: list[str] | None = None,
    target_dim: int | None = None,
    reduction_method: str = REDUCTION_TRUNCATE,
    compressor: PCA | None = None,
) -> EmbeddingResult:
    """Embed texts locally into L2-normalized float32 vectors."""
    if not texts:
        raise ValueError("Provide at least one text input.")
    row_labels = labels or [f"Doc {i}" for i in range(len(texts))]

    if mode == EMBEDDING_MINILM:
        if not is_sentence_transformers_available():
            raise RuntimeError(
                "Package 'sentence-transformers' is not installed. "
                "Install it with `uv add sentence-transformers` or switch embedding mode."
            )
        model = _load_minilm_model(MINILM_MODEL_NAME)
        native_matrix = np.asarray(
            model.encode(texts, normalize_embeddings=False, convert_to_numpy=True),
            dtype=np.float32,
        )
        native_dim = int(native_matrix.shape[1])

        fitted_compressor: PCA | None = compressor
        is_compressed = False
        variance_retained: float | None = None
        used_method: str | None = None

        if fitted_compressor is not None:
            raw_matrix = fitted_compressor.transform(native_matrix).astype(np.float32)
            dim = int(raw_matrix.shape[1])
            is_compressed = True
            used_method = REDUCTION_PCA
            variance_retained = float(np.sum(fitted_compressor.explained_variance_ratio_))
            feature_labels = [f"pc{i}" for i in range(dim)]
        elif target_dim is not None and int(target_dim) < native_dim:
            if reduction_method == REDUCTION_PCA:
                k = max(2, min(int(target_dim), len(texts), native_dim))
                fitted_compressor = PCA(n_components=k, random_state=42)
                raw_matrix = fitted_compressor.fit_transform(native_matrix).astype(np.float32)
                dim = k
                is_compressed = True
                used_method = REDUCTION_PCA
                variance_retained = float(np.sum(fitted_compressor.explained_variance_ratio_))
                feature_labels = [f"pc{i}" for i in range(dim)]
            else:
                k = max(2, min(int(target_dim), native_dim))
                raw_matrix = native_matrix[:, :k].astype(np.float32)
                dim = k
                is_compressed = True
                used_method = REDUCTION_TRUNCATE
                feature_labels = [f"d{i}" for i in range(dim)]
        else:
            raw_matrix = native_matrix
            dim = native_dim
            feature_labels = [f"d{i}" for i in range(dim)]

        norms, normalized = _l2_normalize(raw_matrix, row_labels)
        if is_compressed and used_method == REDUCTION_PCA and variance_retained is not None:
            note = (
                f"Real semantic embeddings from **{MINILM_MODEL_NAME}** ({native_dim}-D) "
                f"compressed via corpus-fitted **PCA** to **{dim}-D** "
                f"({variance_retained * 100:.1f}% variance retained). "
                f"Note: PCA can only extract up to `min(N, {native_dim})` components."
            )
        elif is_compressed and used_method == REDUCTION_TRUNCATE:
            note = (
                f"Real semantic embeddings from **{MINILM_MODEL_NAME}** ({native_dim}-D) "
                f"sliced to the **first {dim} dimensions** (`d0…d{dim - 1}`). "
                "Every number you inspect matches the actual search vector."
            )
        else:
            note = (
                f"Full native semantic embeddings from **{MINILM_MODEL_NAME}** "
                f"({native_dim}-D) stored directly in FAISS."
            )

        return EmbeddingResult(
            mode=mode,
            dim=dim,
            raw_vectors=raw_matrix,
            norms=norms,
            vectors=normalized,
            feature_labels=feature_labels,
            native_dim=native_dim,
            is_compressed=is_compressed,
            reduction_method=used_method,
            pca_variance_retained=variance_retained,
            compressor=fitted_compressor,
            note=note,
        )

    if mode == EMBEDDING_HASH_10:
        dim = _hash_dim_from_mode(mode)
        vec = _make_hashing_vectorizer(dim)
        analyzer = vec.build_analyzer()

        raw_matrix = vec.transform(texts).toarray().astype(np.float32)
        norms, normalized = _l2_normalize(raw_matrix, row_labels)

        breakdowns: list[HashBreakdown] = []
        for idx, text in enumerate(texts):
            features = analyzer(text)
            slot_to_features: dict[int, list[str]] = {}
            details: list[HashFeatureDetail] = []
            for feat in features:
                slot = int(vec.transform([feat]).indices[0]) if feat else 0
                slot_to_features.setdefault(slot, []).append(feat)
                details.append(HashFeatureDetail(feature=feat, slot=slot, raw_value=1.0))

            collisions = {
                slot: sorted(set(feats))
                for slot, feats in sorted(slot_to_features.items())
                if len(set(feats)) > 1
            }
            breakdowns.append(
                HashBreakdown(
                    text=text,
                    features=details,
                    raw_vector=raw_matrix[idx],
                    norm=float(norms[idx]),
                    normalized_vector=normalized[idx],
                    collision_slots=collisions,
                )
            )

        return EmbeddingResult(
            mode=mode,
            dim=dim,
            raw_vectors=raw_matrix,
            norms=norms,
            vectors=normalized,
            feature_labels=[f"d{i}" for i in range(dim)],
            hash_breakdowns=breakdowns,
            note=(
                "HashingVectorizer counts unigrams + bigrams into fixed hash slots "
                "(no pretrained model, lexical overlap only). Easy to check by hand!"
            ),
        )

    raise ValueError(f"Unknown embedding mode: {mode}")


# ---------------------------------------------------------------------------
# Flat Index (IndexFlatIP / IndexFlatL2)
# ---------------------------------------------------------------------------


def build_flat_index(
    corpus_texts: list[str],
    mode: str,
    target_dim: int | None = None,
    reduction_method: str = REDUCTION_TRUNCATE,
    metric: str = METRIC_COSINE,
) -> FlatIndexArtifact:
    """Build a FAISS Flat index using Cosine, Dot Product, or Euclidean (L2)."""
    if metric not in METRIC_METADATA:
        raise ValueError(f"Unsupported metric: {metric}")
    meta = METRIC_METADATA[metric]

    labels = [f"Doc {i}" for i in range(len(corpus_texts))]
    embeddings = embed_texts(
        corpus_texts,
        mode=mode,
        labels=labels,
        target_dim=target_dim,
        reduction_method=reduction_method,
    )

    t0 = time.perf_counter()
    dim = embeddings.dim
    uses_norm = bool(meta["uses_normalization"])
    source_vecs = embeddings.vectors if uses_norm else embeddings.raw_vectors
    vectors = np.ascontiguousarray(source_vecs, dtype=np.float32)

    if metric == METRIC_L2:
        index: faiss.Index = faiss.IndexFlatL2(dim)
    else:
        index = faiss.IndexFlatIP(dim)

    index.add(vectors)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Read back what is physically stored inside FAISS to stay faithful
    stored = index.reconstruct_n(0, index.ntotal).astype(np.float32)
    bytes_per_vec = dim * 4  # float32 = 4 bytes
    total_bytes = index.ntotal * bytes_per_vec

    return FlatIndexArtifact(
        index=index,
        metric=metric,
        faiss_class=str(meta["faiss_class"]),
        uses_normalization=uses_norm,
        higher_is_better=bool(meta["higher_is_better"]),
        corpus_texts=list(corpus_texts),
        corpus_embeddings=embeddings,
        stored_vectors=stored,
        ntotal=int(index.ntotal),
        dim=dim,
        bytes_per_vector=bytes_per_vec,
        total_bytes=total_bytes,
        build_time_ms=elapsed_ms,
    )


def search_flat_index(
    artifact: FlatIndexArtifact,
    query_text: str,
    top_k: int,
) -> FlatSearchResult:
    """Query the FAISS Flat index and compute all N exact scores for teaching."""
    mode = artifact.corpus_embeddings.mode
    query_emb = embed_texts(
        [query_text],
        mode=mode,
        labels=["Query"],
        target_dim=artifact.dim if artifact.corpus_embeddings.is_compressed else None,
        reduction_method=artifact.corpus_embeddings.reduction_method or REDUCTION_TRUNCATE,
        compressor=artifact.corpus_embeddings.compressor,
    )
    q_source = query_emb.vectors if artifact.uses_normalization else query_emb.raw_vectors
    q_vec = np.ascontiguousarray(q_source, dtype=np.float32)

    k = max(1, min(int(top_k), artifact.ntotal))
    t0 = time.perf_counter()
    distances, indices = artifact.index.search(q_vec, k)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if artifact.metric == METRIC_L2:
        # FAISS IndexFlatL2 returns squared L2 distances; take sqrt for Euclidean distance
        diff = artifact.stored_vectors - q_vec[0]
        all_scores = np.sqrt(np.sum(diff * diff, axis=1)).astype(np.float32)
        ranked_ids = [int(i) for i in np.argsort(all_scores, kind="stable")]
        returned_scores = [
            float(np.sqrt(max(0.0, float(distances[0][j]))))
            for j, i in enumerate(indices[0])
            if i >= 0
        ]
    else:
        all_scores = (artifact.stored_vectors @ q_vec[0]).astype(np.float32)
        ranked_ids = [int(i) for i in np.argsort(-all_scores, kind="stable")]
        returned_scores = [
            float(distances[0][j]) for j, i in enumerate(indices[0]) if i >= 0
        ]

    returned_ids = [int(i) for i in indices[0] if i >= 0]

    return FlatSearchResult(
        top_k=k,
        returned_ids=returned_ids,
        returned_scores=returned_scores,
        all_scores=all_scores,
        ranked_ids=ranked_ids,
        search_time_ms=elapsed_ms,
        query_embedding=query_emb,
    )


def compute_pair_calculation(
    query_text: str,
    query_vec: np.ndarray,
    query_raw_norm: float,
    doc_id: int,
    doc_text: str,
    doc_vec: np.ndarray,
    doc_raw_norm: float,
    feature_labels: list[str],
    metric: str = METRIC_COSINE,
    max_dims_shown: int = 12,
) -> PairCalculation:
    """Compute element-wise math for Cosine, Dot Product, or Euclidean (L2)."""
    q = np.asarray(query_vec, dtype=np.float32)
    d = np.asarray(doc_vec, dtype=np.float32)
    diffs = q - d

    if metric == METRIC_L2:
        all_contrib = diffs * diffs
        squared_l2: float | None = float(np.sum(all_contrib))
        score = float(np.sqrt(max(0.0, squared_l2)))
    else:
        all_contrib = q * d
        squared_l2 = None
        score = float(np.sum(all_contrib))

    dim = len(q)
    if dim <= max_dims_shown:
        shown_idx = list(range(dim))
        is_subset = False
    else:
        top_idx = np.argsort(-np.abs(all_contrib))[:max_dims_shown]
        shown_idx = sorted(int(i) for i in top_idx)
        is_subset = True

    q_norm = float(np.linalg.norm(q))
    d_norm = float(np.linalg.norm(d))
    dot_for_cos = float(np.dot(q, d))
    cosine = dot_for_cos / (q_norm * d_norm) if q_norm > 0 and d_norm > 0 else 0.0

    return PairCalculation(
        metric=metric,
        query_text=query_text,
        doc_id=doc_id,
        doc_text=doc_text,
        dim_indices=shown_idx,
        feature_labels=[feature_labels[i] for i in shown_idx],
        q_vals=q[shown_idx],
        d_vals=d[shown_idx],
        diffs=diffs[shown_idx],
        contributions=all_contrib[shown_idx],
        score=score,
        squared_l2=squared_l2,
        q_norm=query_raw_norm,
        d_norm=doc_raw_norm,
        cosine_similarity=float(cosine),
        is_subset=is_subset,
    )


# ---------------------------------------------------------------------------
# IVF Flat Index (IndexIVFFlat)
# ---------------------------------------------------------------------------


def build_ivf_index(
    corpus_texts: list[str],
    mode: str,
    nlist: int = 4,
    target_dim: int | None = None,
    reduction_method: str = REDUCTION_TRUNCATE,
    metric: str = METRIC_COSINE,
) -> IVFIndexArtifact:
    """Train and populate a FAISS IndexIVFFlat index."""
    if metric not in METRIC_METADATA:
        raise ValueError(f"Unsupported metric: {metric}")
    meta = METRIC_METADATA[metric]

    labels = [f"Doc {i}" for i in range(len(corpus_texts))]
    embeddings = embed_texts(
        corpus_texts,
        mode=mode,
        labels=labels,
        target_dim=target_dim,
        reduction_method=reduction_method,
    )

    n_total = len(corpus_texts)
    dim = embeddings.dim
    k_lists = max(1, min(int(nlist), n_total))
    uses_norm = bool(meta["uses_normalization"])
    source_vecs = embeddings.vectors if uses_norm else embeddings.raw_vectors
    vectors = np.ascontiguousarray(source_vecs, dtype=np.float32)

    t0 = time.perf_counter()
    if metric == METRIC_L2:
        quantizer: faiss.Index = faiss.IndexFlatL2(dim)
        faiss_metric = faiss.METRIC_L2
    else:
        quantizer = faiss.IndexFlatIP(dim)
        faiss_metric = faiss.METRIC_INNER_PRODUCT

    index = faiss.IndexIVFFlat(quantizer, dim, k_lists, faiss_metric)
    # Keep k-means quiet and valid for small teaching corpora
    index.cp.min_points_per_centroid = 1
    index.cp.max_points_per_centroid = 1000
    index.cp.seed = 42
    index.train(vectors)
    index.add(vectors)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Read exact centroids learned by FAISS k-means
    centroids = quantizer.reconstruct_n(0, k_lists).astype(np.float32)
    # Assign each doc ID to its nearest centroid using the exact quantizer
    _, assigned = quantizer.search(vectors, 1)
    doc_cluster_ids = [int(assigned[i][0]) for i in range(n_total)]

    list_members: dict[int, list[int]] = {cid: [] for cid in range(k_lists)}
    for doc_id, cid in enumerate(doc_cluster_ids):
        list_members.setdefault(cid, []).append(doc_id)

    bytes_centroids = k_lists * dim * 4
    bytes_vectors = n_total * dim * 4
    bytes_ids = n_total * 8  # int64 doc IDs stored in inverted lists
    total_bytes = bytes_centroids + bytes_vectors + bytes_ids

    return IVFIndexArtifact(
        index=index,
        quantizer=quantizer,
        metric=metric,
        faiss_metric_type=faiss_metric,
        uses_normalization=uses_norm,
        higher_is_better=bool(meta["higher_is_better"]),
        nlist=k_lists,
        corpus_texts=list(corpus_texts),
        corpus_embeddings=embeddings,
        stored_vectors=vectors,
        centroids=centroids,
        doc_cluster_ids=doc_cluster_ids,
        list_members=list_members,
        ntotal=n_total,
        dim=dim,
        bytes_centroids=bytes_centroids,
        bytes_vectors=bytes_vectors,
        bytes_ids=bytes_ids,
        total_bytes=total_bytes,
        build_time_ms=elapsed_ms,
    )


def search_ivf_index(
    artifact: IVFIndexArtifact,
    query_text: str,
    top_k: int,
    nprobe: int = 1,
) -> IVFSearchResult:
    """Probe top-nprobe inverted lists in FAISS IndexIVFFlat and return telemetry."""
    mode = artifact.corpus_embeddings.mode
    query_emb = embed_texts(
        [query_text],
        mode=mode,
        labels=["Query"],
        target_dim=artifact.dim if artifact.corpus_embeddings.is_compressed else None,
        reduction_method=artifact.corpus_embeddings.reduction_method or REDUCTION_TRUNCATE,
        compressor=artifact.corpus_embeddings.compressor,
    )
    q_source = query_emb.vectors if artifact.uses_normalization else query_emb.raw_vectors
    q_vec = np.ascontiguousarray(q_source, dtype=np.float32)

    actual_nprobe = max(1, min(int(nprobe), artifact.nlist))
    k = max(1, min(int(top_k), artifact.ntotal))
    artifact.index.nprobe = actual_nprobe

    t0 = time.perf_counter()
    distances, indices = artifact.index.search(q_vec, k)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Score ALL centroids explicitly for teaching transparency
    if artifact.metric == METRIC_L2:
        c_diff = artifact.centroids - q_vec[0]
        centroid_scores = np.sqrt(np.sum(c_diff * c_diff, axis=1)).astype(np.float32)
        centroid_ranked_ids = [int(i) for i in np.argsort(centroid_scores, kind="stable")]
        returned_scores = [
            float(np.sqrt(max(0.0, float(distances[0][j]))))
            for j, i in enumerate(indices[0])
            if i >= 0
        ]
    else:
        centroid_scores = (artifact.centroids @ q_vec[0]).astype(np.float32)
        centroid_ranked_ids = [int(i) for i in np.argsort(-centroid_scores, kind="stable")]
        returned_scores = [
            float(distances[0][j]) for j, i in enumerate(indices[0]) if i >= 0
        ]

    probed_list_ids = centroid_ranked_ids[:actual_nprobe]
    skipped_list_ids = centroid_ranked_ids[actual_nprobe:]

    probed_doc_ids: list[int] = []
    for cid in probed_list_ids:
        probed_doc_ids.extend(artifact.list_members.get(cid, []))

    candidate_scores: dict[int, float] = {}
    for doc_id in probed_doc_ids:
        v = artifact.stored_vectors[doc_id]
        if artifact.metric == METRIC_L2:
            d_val = float(np.sqrt(np.sum((v - q_vec[0]) ** 2)))
        else:
            d_val = float(np.dot(v, q_vec[0]))
        candidate_scores[doc_id] = d_val

    if artifact.metric == METRIC_L2:
        candidate_ranked_ids = sorted(probed_doc_ids, key=lambda i: (candidate_scores[i], i))
    else:
        candidate_ranked_ids = sorted(probed_doc_ids, key=lambda i: (-candidate_scores[i], i))

    returned_ids = [int(i) for i in indices[0] if i >= 0]

    return IVFSearchResult(
        top_k=k,
        nprobe=actual_nprobe,
        returned_ids=returned_ids,
        returned_scores=returned_scores,
        centroid_scores=centroid_scores,
        centroid_ranked_ids=centroid_ranked_ids,
        probed_list_ids=probed_list_ids,
        skipped_list_ids=skipped_list_ids,
        probed_doc_ids=probed_doc_ids,
        candidate_scores=candidate_scores,
        candidate_ranked_ids=candidate_ranked_ids,
        search_time_ms=elapsed_ms,
        query_embedding=query_emb,
        query_vector=q_vec[0],
    )


def compute_exact_recall(
    returned_ids: list[int],
    exact_ranked_ids: list[int],
    k: int,
) -> float:
    """Compute Recall@K of returned IDs against exact Flat top-K IDs."""
    k_eff = max(1, min(k, len(exact_ranked_ids)))
    exact_set = set(exact_ranked_ids[:k_eff])
    if not exact_set:
        return 0.0
    return len(set(returned_ids[:k_eff]) & exact_set) / len(exact_set)


# ---------------------------------------------------------------------------
# HNSW Index (IndexHNSWFlat)
# ---------------------------------------------------------------------------


def build_hnsw_index(
    corpus_texts: list[str],
    mode: str,
    m: int = 4,
    ef_construction: int = 16,
    target_dim: int | None = None,
    reduction_method: str = REDUCTION_TRUNCATE,
    metric: str = METRIC_COSINE,
) -> HNSWIndexArtifact:
    """Build a FAISS IndexHNSWFlat and extract real stored graph layers & links."""
    if metric not in METRIC_METADATA:
        raise ValueError(f"Unsupported metric: {metric}")
    meta = METRIC_METADATA[metric]

    labels = [f"Doc {i}" for i in range(len(corpus_texts))]
    embeddings = embed_texts(
        corpus_texts,
        mode=mode,
        labels=labels,
        target_dim=target_dim,
        reduction_method=reduction_method,
    )

    n_total = len(corpus_texts)
    dim = embeddings.dim
    m_val = max(2, int(m))
    ef_c = max(4, int(ef_construction))
    uses_norm = bool(meta["uses_normalization"])
    source_vecs = embeddings.vectors if uses_norm else embeddings.raw_vectors
    vectors = np.ascontiguousarray(source_vecs, dtype=np.float32)

    faiss_metric = faiss.METRIC_L2 if metric == METRIC_L2 else faiss.METRIC_INNER_PRODUCT

    t0 = time.perf_counter()
    index = faiss.IndexHNSWFlat(dim, m_val, faiss_metric)
    index.hnsw.efConstruction = ef_c
    index.add(vectors)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    hnsw = index.hnsw
    entry_point = int(hnsw.entry_point)
    max_level = max(0, int(hnsw.max_level))

    raw_levels = faiss.vector_to_array(hnsw.levels)
    # FAISS stores (max_layer + 1) in hnsw.levels
    node_levels = [max(0, int(raw_levels[i]) - 1) for i in range(n_total)]

    offsets = faiss.vector_to_array(hnsw.offsets)
    neighbors_arr = faiss.vector_to_array(hnsw.neighbors)

    layer_nodes: dict[int, list[int]] = {lv: [] for lv in range(max_level + 1)}
    neighbors_by_layer: dict[int, dict[int, list[int]]] = {lv: {} for lv in range(max_level + 1)}
    edges_by_layer: dict[int, list[tuple[int, int]]] = {lv: [] for lv in range(max_level + 1)}
    edge_sets: dict[int, set[tuple[int, int]]] = {lv: set() for lv in range(max_level + 1)}

    for node_id in range(n_total):
        node_max_lv = node_levels[node_id]
        for lv in range(node_max_lv + 1):
            layer_nodes[lv].append(node_id)
            begin_buf = int(hnsw.cum_nb_neighbors(lv))
            end_buf = int(hnsw.cum_nb_neighbors(lv + 1))
            base = int(offsets[node_id])
            sl = neighbors_arr[base + begin_buf : base + end_buf]
            valid_nbrs = [int(nb) for nb in sl if 0 <= int(nb) < n_total]
            neighbors_by_layer[lv][node_id] = valid_nbrs
            for nb in valid_nbrs:
                edge = (min(node_id, nb), max(node_id, nb))
                if edge not in edge_sets[lv]:
                    edge_sets[lv].add(edge)
                    edges_by_layer[lv].append(edge)

    degrees_layer0 = [len(neighbors_by_layer[0].get(i, [])) for i in range(n_total)]
    bytes_vectors = n_total * dim * 4
    bytes_graph_links = int(len(neighbors_arr)) * 4
    total_bytes = bytes_vectors + bytes_graph_links

    return HNSWIndexArtifact(
        index=index,
        metric=metric,
        uses_normalization=uses_norm,
        higher_is_better=bool(meta["higher_is_better"]),
        m=m_val,
        ef_construction=ef_c,
        corpus_texts=list(corpus_texts),
        corpus_embeddings=embeddings,
        stored_vectors=vectors,
        entry_point=entry_point,
        max_level=max_level,
        node_levels=node_levels,
        layer_nodes=layer_nodes,
        edges_by_layer=edges_by_layer,
        neighbors_by_layer=neighbors_by_layer,
        degrees_layer0=degrees_layer0,
        ntotal=n_total,
        dim=dim,
        bytes_vectors=bytes_vectors,
        bytes_graph_links=bytes_graph_links,
        total_bytes=total_bytes,
        build_time_ms=elapsed_ms,
    )


def search_hnsw_index(
    artifact: HNSWIndexArtifact,
    query_text: str,
    top_k: int,
    ef_search: int = 16,
) -> HNSWSearchResult:
    """Query the FAISS IndexHNSWFlat using efSearch (returns actual Top-K only)."""
    mode = artifact.corpus_embeddings.mode
    query_emb = embed_texts(
        [query_text],
        mode=mode,
        labels=["Query"],
        target_dim=artifact.dim if artifact.corpus_embeddings.is_compressed else None,
        reduction_method=artifact.corpus_embeddings.reduction_method or REDUCTION_TRUNCATE,
        compressor=artifact.corpus_embeddings.compressor,
    )
    q_source = query_emb.vectors if artifact.uses_normalization else query_emb.raw_vectors
    q_vec = np.ascontiguousarray(q_source, dtype=np.float32)

    ef_s = max(1, int(ef_search))
    k = max(1, min(int(top_k), artifact.ntotal))
    artifact.index.hnsw.efSearch = ef_s

    t0 = time.perf_counter()
    distances, indices = artifact.index.search(q_vec, k)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    returned_ids = [int(i) for i in indices[0] if i >= 0]
    if artifact.metric == METRIC_L2:
        returned_scores = [
            float(np.sqrt(max(0.0, float(distances[0][j]))))
            for j, i in enumerate(indices[0])
            if i >= 0
        ]
    else:
        returned_scores = [
            float(distances[0][j]) for j, i in enumerate(indices[0]) if i >= 0
        ]

    return HNSWSearchResult(
        top_k=k,
        ef_search=ef_s,
        returned_ids=returned_ids,
        returned_scores=returned_scores,
        search_time_ms=elapsed_ms,
        query_embedding=query_emb,
        query_vector=q_vec[0],
    )


# ---------------------------------------------------------------------------
# LSH Index (IndexLSH)
# ---------------------------------------------------------------------------


def _unpack_lsh_bits(packed: np.ndarray, nbits: int) -> np.ndarray:
    """Unpack FAISS packed uint8 codes into a (N, nbits) matrix of 0/1 uint8."""
    # FAISS packs bits little-endian within each byte (bit 0 is LSB of byte 0)
    unpacked = np.unpackbits(packed, axis=1, bitorder="little")
    return unpacked[:, :nbits].astype(np.uint8)


def build_lsh_index(
    corpus_texts: list[str],
    mode: str,
    nbits: int = 16,
    target_dim: int | None = None,
    reduction_method: str = REDUCTION_TRUNCATE,
) -> LSHIndexArtifact:
    """Build a FAISS IndexLSH that encodes vectors as binary codes."""
    labels = [f"Doc {i}" for i in range(len(corpus_texts))]
    embeddings = embed_texts(
        corpus_texts,
        mode=mode,
        labels=labels,
        target_dim=target_dim,
        reduction_method=reduction_method,
    )

    n_total = len(corpus_texts)
    dim = embeddings.dim
    n_bits = max(4, int(nbits))
    # L2-normalize vectors so random hyperplanes through the origin capture angle cleanly
    vectors = np.ascontiguousarray(embeddings.vectors, dtype=np.float32)

    t0 = time.perf_counter()
    index = faiss.IndexLSH(dim, n_bits, True, False)
    index.train(vectors)
    index.add(vectors)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    packed = index.sa_encode(vectors).astype(np.uint8)
    bits = _unpack_lsh_bits(packed, n_bits)
    code_strings = ["".join(str(int(b)) for b in row) for row in bits]

    code_size_bytes = int(packed.shape[1])
    bytes_codes = n_total * code_size_bytes
    bytes_flat_float32 = n_total * dim * 4
    ratio = bytes_flat_float32 / max(bytes_codes, 1)

    return LSHIndexArtifact(
        index=index,
        nbits=n_bits,
        code_size_bytes=code_size_bytes,
        uses_normalization=True,
        corpus_texts=list(corpus_texts),
        corpus_embeddings=embeddings,
        stored_vectors=vectors,
        packed_codes=packed,
        binary_bits=bits,
        code_strings=code_strings,
        ntotal=n_total,
        dim=dim,
        bytes_codes=bytes_codes,
        bytes_flat_float32=bytes_flat_float32,
        compression_ratio=float(ratio),
        build_time_ms=elapsed_ms,
    )


def search_lsh_index(
    artifact: LSHIndexArtifact,
    query_text: str,
    top_k: int,
) -> LSHSearchResult:
    """Encode the query into a binary code and scan all stored codes via Hamming distance."""
    mode = artifact.corpus_embeddings.mode
    query_emb = embed_texts(
        [query_text],
        mode=mode,
        labels=["Query"],
        target_dim=artifact.dim if artifact.corpus_embeddings.is_compressed else None,
        reduction_method=artifact.corpus_embeddings.reduction_method or REDUCTION_TRUNCATE,
        compressor=artifact.corpus_embeddings.compressor,
    )
    q_vec = np.ascontiguousarray(query_emb.vectors, dtype=np.float32)

    k = max(1, min(int(top_k), artifact.ntotal))
    t0 = time.perf_counter()
    distances, indices = artifact.index.search(q_vec, k)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    q_packed = artifact.index.sa_encode(q_vec).astype(np.uint8)
    q_bits = _unpack_lsh_bits(q_packed, artifact.nbits)[0]
    q_code_str = "".join(str(int(b)) for b in q_bits)

    all_hamming = np.sum(artifact.binary_bits != q_bits[None, :], axis=1).astype(np.int32)
    ranked_ids = [int(i) for i in np.argsort(all_hamming, kind="stable")]

    returned_ids = [int(i) for i in indices[0] if i >= 0]
    returned_distances = [int(round(float(distances[0][j]))) for j, i in enumerate(indices[0]) if i >= 0]

    return LSHSearchResult(
        top_k=k,
        returned_ids=returned_ids,
        returned_distances=returned_distances,
        query_packed_code=q_packed[0],
        query_bits=q_bits,
        query_code_string=q_code_str,
        all_hamming_distances=all_hamming,
        ranked_ids=ranked_ids,
        search_time_ms=elapsed_ms,
        query_embedding=query_emb,
        query_vector=q_vec[0],
    )


# ---------------------------------------------------------------------------
# Visualization Helpers
# ---------------------------------------------------------------------------


def compute_pca_projection(
    corpus_vectors: np.ndarray,
    query_vector: np.ndarray,
) -> dict[str, Any]:
    """Fit a 2D PCA on corpus vectors and transform the query vector for intuition."""
    n_samples, n_features = corpus_vectors.shape
    if n_samples < 2 or n_features < 2:
        zeros = np.zeros((n_samples, 2), dtype=np.float32)
        return {
            "corpus_2d": zeros,
            "query_2d": np.zeros(2, dtype=np.float32),
            "explained_ratio": (0.0, 0.0),
            "total_explained": 0.0,
        }

    pca = PCA(n_components=2, random_state=42)
    corpus_2d = pca.fit_transform(corpus_vectors).astype(np.float32)
    query_2d = pca.transform(query_vector.reshape(1, -1))[0].astype(np.float32)
    ratio = (float(pca.explained_variance_ratio_[0]), float(pca.explained_variance_ratio_[1]))
    return {
        "corpus_2d": corpus_2d,
        "query_2d": query_2d,
        "explained_ratio": ratio,
        "total_explained": ratio[0] + ratio[1],
    }


def select_heatmap_dims(
    corpus_vectors: np.ndarray,
    query_vector: np.ndarray,
    feature_labels: list[str],
    max_dims: int = 16,
) -> tuple[np.ndarray, np.ndarray, list[str], bool]:
    """Return compact slice of dimensions for readable heatmaps."""
    dim = corpus_vectors.shape[1]
    if dim <= max_dims:
        return corpus_vectors, query_vector, feature_labels, False

    stacked = np.vstack([corpus_vectors, query_vector.reshape(1, -1)])
    variances = np.var(stacked, axis=0)
    top_idx = sorted(int(i) for i in np.argsort(-variances)[:max_dims])
    return (
        corpus_vectors[:, top_idx],
        query_vector[top_idx],
        [feature_labels[i] for i in top_idx],
        True,
    )


def stable_color_hash(text: str) -> str:
    """Return a deterministic subtle tag color for a topic label."""
    palette = {
        "Pets": "#22D3EE",
        "Food": "#F59E0B",
        "Space": "#A78BFA",
        "Travel": "#34D399",
    }
    if text in palette:
        return palette[text]
    digest = int(hashlib.md5(text.encode("utf-8")).hexdigest()[:4], 16)
    fallbacks = ["#22D3EE", "#818CF8", "#34D399", "#F59E0B", "#FB7185"]
    return fallbacks[digest % len(fallbacks)]
