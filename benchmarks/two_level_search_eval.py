"""
Evaluate the LEANN paper's two search-time/storage techniques on the HNSW backend:

- Two-level search (--pq-chunks + prune_ratio): rank each hop's neighbors by PQ distance and
  recompute exact embeddings only for the top share instead of all of them.
- High-degree-preserving pruning (the "pruned" graph): rebuild the graph so only the top 2%
  of nodes by degree keep the full level-0 degree; the others insert with 6-7 neighbors.

LEANN itself is used unchanged: indexes are built with LeannBuilder's defaults. This script
adds what LEANN does not do: it writes PQ codes next to the index and loads them into the
searcher's FAISS index, and for the pruned graph replaces the .index file with one built
through the FAISS fork's IndexHNSW.prune_degree_reference. Inner product with
recomputation only, which is what the fork's two-level search supports.

The data directory is any BEIR-layout dataset embedded with a local model: BEIR FiQA (57k
passages, 648 test questions), or an RPJ-Wiki sample written by prepare_rpj_wiki.py (the
LEANN paper's datastore and NQ questions). Recall@k is measured against exact
inner-product search over the build-time embeddings, the LEANN paper's proxy for ground
truth. Corpus embedding is saved in shards as it runs, so a stopped run resumes.

--server live recomputes embeddings through LEANN's embedding server, as a normal search
does, and gives real latency. --server cached answers the same ZMQ requests from the
build-time embeddings: the C++ search path is unchanged, so recall and the number of
recomputed nodes match a live run, but each search takes milliseconds instead of seconds.

Data layout (BEIR): corpus/corpus-00000-of-00001.parquet (_id, title, text),
queries/queries-00000-of-00001.parquet (_id, text), test.tsv (query-id). For FiQA download
BeIR/fiqa and the test.tsv of BeIR/fiqa-qrels from Hugging Face.

Usage:
    uv run python benchmarks/two_level_search_eval.py --data-dir DATA --work-dir WORK
    uv run python benchmarks/two_level_search_eval.py --data-dir DATA/rpj_wiki_2M \\
        --work-dir WORK/rpj_wiki_1M --max-passages 1000000 --model facebook/contriever-msmarco
"""

import argparse
import json
import os
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import msgpack
import numpy as np
import pandas as pd
import zmq
from leann.api import LeannBuilder, LeannSearcher, compute_embeddings
from leann_backend_hnsw import faiss
from leann_backend_hnsw.convert_to_csr import convert_hnsw_graph_to_csr

GRAPHS = ["full", "pruned"]
EMBED_SHARD = 20000
GROUND_TRUTH_BATCH = 256
# HNSWBuilder's defaults, which LeannBuilder uses for the full graph
HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200
PRUNE_HUB_RATIO = 0.02
PQ_CENTROIDS = 256
PQ_TRAIN_SAMPLE = 262144
PQ_BATCH = 65536


def load_beir(data_dir: Path, num_queries: int, max_passages: Optional[int]):
    corpus = pd.read_parquet(data_dir / "corpus" / "corpus-00000-of-00001.parquet")
    texts = (corpus["title"].fillna("") + " " + corpus["text"].fillna("")).str.strip()
    corpus = corpus.assign(full_text=texts)[texts != ""]
    if max_passages:
        corpus = corpus.head(max_passages)

    queries = pd.read_parquet(data_dir / "queries" / "queries-00000-of-00001.parquet")
    test_ids = set(pd.read_csv(data_dir / "test.tsv", sep="\t", dtype=str)["query-id"])
    queries = queries[queries["_id"].isin(test_ids)].sort_values("_id", key=lambda s: s.astype(int))
    queries = queries.head(num_queries)
    return corpus["_id"].tolist(), corpus["full_text"].tolist(), queries["text"].tolist()


def embed(texts: list[str], model: str, is_build: bool) -> np.ndarray:
    return compute_embeddings(
        texts, model, mode="sentence-transformers", use_server=False, is_build=is_build
    ).astype(np.float32)


def save_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    tmp.rename(path)


def corpus_embeddings(work_dir: Path, texts: list[str], model: str) -> np.ndarray:
    """Embed in shards that are saved as they finish, then merge into one memory-mapped file."""
    cache = work_dir / "corpus_embeddings.npy"
    if not cache.exists():
        shard_dir = work_dir / "embedding_shards"
        shard_dir.mkdir(exist_ok=True)
        starts = range(0, len(texts), EMBED_SHARD)
        shards = [shard_dir / f"{s:010d}.npy" for s in starts]
        todo = [(s, p) for s, p in zip(starts, shards) if not p.exists()]
        start_time = time.time()
        for i, (s, shard) in enumerate(todo, 1):
            save_npy(shard, embed(texts[s : s + EMBED_SHARD], model, is_build=True))
            elapsed = time.time() - start_time
            print(
                f"Embedded shard {len(shards) - len(todo) + i}/{len(shards)}, "
                f"{elapsed / 3600:.2f}h elapsed, ~{elapsed / i * (len(todo) - i) / 3600:.2f}h left",
                flush=True,
            )
        dim = np.load(shards[0], mmap_mode="r").shape[1]
        tmp = cache.with_suffix(".tmp")
        merged = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=np.float32, shape=(len(texts), dim)
        )
        for s, shard in zip(starts, shards):
            merged[s : s + EMBED_SHARD] = np.load(shard)
        merged.flush()
        del merged
        tmp.rename(cache)
        shutil.rmtree(shard_dir)
    return np.load(cache, mmap_mode="r")


def query_embeddings(work_dir: Path, texts: list[str], model: str) -> np.ndarray:
    cache = work_dir / f"query_embeddings_{len(texts)}.npy"
    if not cache.exists():
        save_npy(cache, embed(texts, model, is_build=False))
    return np.load(cache)


def exact_top_k(work_dir: Path, queries: np.ndarray, corpus: np.ndarray, k: int) -> np.ndarray:
    """Exact inner-product top-k, a batch of queries at a time to bound memory."""
    cache = work_dir / f"exact_top{k}_{len(queries)}.npy"
    if not cache.exists():
        top = np.empty((len(queries), k), dtype=np.int64)
        for s in range(0, len(queries), GROUND_TRUTH_BATCH):
            scores = queries[s : s + GROUND_TRUTH_BATCH] @ corpus.T
            part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1)
            top[s : s + GROUND_TRUTH_BATCH] = np.take_along_axis(part, order, axis=1)
        save_npy(cache, top)
    return np.load(cache)


@contextmanager
def cached_distance_server(embeddings: np.ndarray, port: int):
    """Serve hnsw_embedding_server's ZMQ protocol from cached embeddings (mips metric)."""
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.bind(f"tcp://127.0.0.1:{port}")
    stop = threading.Event()

    def serve():
        while not stop.is_set():
            if not socket.poll(100):
                continue
            request = msgpack.unpackb(socket.recv())
            if len(request) == 2 and isinstance(request[1], list):  # [[ids], [query]]
                ids, query = request
                dists = -(embeddings[ids] @ np.asarray(query, dtype=np.float32))
                reply = [dists.tolist()]
            else:  # [[ids]] -> [dims, flat embeddings]
                ids = request[0] if isinstance(request[0], list) else request
                reply = [[len(ids), embeddings.shape[1]], embeddings[ids].ravel().tolist()]
            socket.send(msgpack.packb(reply, use_single_float=True))

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield port
    finally:
        stop.set()
        thread.join()
        socket.close(0)
        context.term()


@contextmanager
def live_server(searcher: LeannSearcher, port: int):
    yield searcher.backend_impl._ensure_server_running(searcher.meta_path_str, port=port)


def graph_file(index_path: Path) -> Path:
    return index_path.parent / f"{index_path.stem}.index"


def pq_files(index_path: Path, n_chunks: int) -> tuple[Path, Path]:
    prefix = index_path.parent / f"{index_path.stem}.pq{n_chunks}"
    return Path(f"{prefix}_pivots.bin"), Path(f"{prefix}_compressed.bin")


def save_bin(f, arr: np.ndarray) -> None:
    f.write(np.array(arr.shape, dtype=np.int32).tobytes())
    f.write(np.ascontiguousarray(arr).tobytes())


def augment(x: np.ndarray, norms: np.ndarray, max_norm: float) -> np.ndarray:
    extra = np.sqrt(np.maximum(0.0, 1.0 - (norms / max_norm) ** 2))
    return np.hstack([x / max_norm, extra[:, None]]).astype(np.float32)


def write_pq_files(data: np.ndarray, n_chunks: int, pivots_file: Path, codes_file: Path):
    """Train PQ codes for two-level search and save them in the layout faiss/impl/pq.cpp reads.

    search_from_candidates appends a zero to the query, normalizes it and ranks by L2, so
    the codes are trained on DiskANN's inner-product-to-L2 transform of the data:
    x -> [x / max_norm, sqrt(1 - ||x / max_norm||^2)]. Training uses a sample of at most
    PQ_TRAIN_SAMPLE vectors and encoding runs in batches, so memory stays flat in n.
    """
    n = data.shape[0]
    norms = np.concatenate(
        [np.linalg.norm(data[s : s + PQ_BATCH], axis=1) for s in range(0, n, PQ_BATCH)]
    )
    max_norm = norms.max()
    if n > PQ_TRAIN_SAMPLE:
        rows = np.sort(np.random.default_rng(1234).choice(n, PQ_TRAIN_SAMPLE, replace=False))
        train = augment(data[rows], norms[rows], max_norm)
    else:
        train = augment(data, norms, max_norm)
    centroid = train.mean(axis=0)
    train -= centroid

    dim = train.shape[1]
    n_chunks = min(n_chunks, dim)
    chunk_offsets = np.linspace(0, dim, n_chunks + 1).round().astype(np.uint32)
    pivots = np.empty((PQ_CENTROIDS, dim), dtype=np.float32)
    for c in range(n_chunks):
        sub = np.ascontiguousarray(train[:, chunk_offsets[c] : chunk_offsets[c + 1]])
        centers = np.empty((PQ_CENTROIDS, sub.shape[1]), dtype=np.float32)
        faiss.kmeans_clustering(
            sub.shape[1], len(sub), PQ_CENTROIDS, faiss.swig_ptr(sub), faiss.swig_ptr(centers)
        )
        pivots[:, chunk_offsets[c] : chunk_offsets[c + 1]] = centers
    del train

    codes = np.empty((n, n_chunks), dtype=np.uint8)
    for s in range(0, n, PQ_BATCH):
        batch = augment(data[s : s + PQ_BATCH], norms[s : s + PQ_BATCH], max_norm) - centroid
        for c in range(n_chunks):
            sub = batch[:, chunk_offsets[c] : chunk_offsets[c + 1]]
            centers = pivots[:, chunk_offsets[c] : chunk_offsets[c + 1]]
            dists = (centers**2).sum(axis=1)[None, :] - 2 * sub @ centers.T
            codes[s : s + PQ_BATCH, c] = dists.argmin(axis=1)

    # Pivots file: a 4x1 table of section offsets, then pivots, centroid, chunk offsets
    sections = [pivots, centroid[:, None], chunk_offsets[:, None]]
    metadata_size = 4096
    offsets = [metadata_size]
    for arr in sections:
        offsets.append(offsets[-1] + 8 + arr.nbytes)
    with open(pivots_file, "wb") as f:
        save_bin(f, np.array(offsets, dtype=np.uint64)[:, None])
        f.write(b"\0" * (metadata_size - f.tell()))
        for arr in sections:
            save_bin(f, arr)
    with open(codes_file, "wb") as f:
        save_bin(f, codes)


def level0_degrees(index) -> np.ndarray:
    """Level-0 out-degree of every node, counted as HNSW::save_degree_distribution does."""
    hnsw = index.hnsw
    neighbors = faiss.rev_swig_ptr(hnsw.neighbors.data(), hnsw.neighbors.size())
    offsets = faiss.rev_swig_ptr(hnsw.offsets.data(), hnsw.offsets.size())[:-1].astype(np.int64)
    slots = offsets[:, None] + np.arange(hnsw.nb_neighbors(0))
    return (neighbors[slots] >= 0).sum(axis=1).astype(np.int32)


def hnsw_graph(data: np.ndarray, degree_reference: Optional[np.ndarray] = None):
    index = faiss.IndexHNSWFlat(data.shape[1], HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    if degree_reference is not None:
        reference = index.prune_degree_reference
        reference.resize(len(degree_reference))
        faiss.memcpy(reference.data(), faiss.swig_ptr(degree_reference), degree_reference.nbytes)
        index.prune_hub_ratio = PRUNE_HUB_RATIO
    index.add(data.shape[0], faiss.swig_ptr(data))
    return index


def write_pruned_graph(data: np.ndarray, index_file: Path) -> None:
    """Degree-pruned graph in LEANN's compact format, without stored embeddings."""
    # The reference graph holds its own copy of the vectors: drop it before rebuilding
    degrees = level0_degrees(hnsw_graph(data))
    index = hnsw_graph(data, degrees)
    print(
        f"Degree pruning: mean level-0 degree {degrees.mean():.1f} -> {level0_degrees(index).mean():.1f}"
    )
    full_file = index_file.with_suffix(".with_vectors")
    faiss.write_index(index, str(full_file))
    del index
    if not convert_hnsw_graph_to_csr(str(full_file), str(index_file), prune_embeddings=True):
        raise RuntimeError(f"CSR conversion of {full_file} failed")
    full_file.unlink()


def build_graph(
    work_dir: Path, name: str, graph: str, ids: list[str], texts: list[str], data, args
) -> Path:
    """LEANN index for a graph, plus PQ files for two-level search next to it."""
    index_path = work_dir / graph / f"{name}.leann"
    if not Path(f"{index_path}.meta.json").exists():
        start = time.time()
        if graph == "full":
            builder = LeannBuilder(
                backend_name="hnsw",
                embedding_model=args.model,
                embedding_mode="sentence-transformers",
                is_recompute=True,
                is_compact=True,
            )
            for pid, text in zip(ids, texts):
                builder.add_text(text, metadata={"id": pid})
            builder.build_index_from_arrays(str(index_path), ids, data)
        else:
            # Same passages, ids and metadata as the full graph; only the graph file differs.
            # The meta file marks a finished index, so it is linked last.
            full_path = build_graph(work_dir, name, "full", ids, texts, data, args)
            index_path.parent.mkdir(parents=True, exist_ok=True)
            write_pruned_graph(data, graph_file(index_path))
            full_meta = Path(f"{full_path}.meta.json")
            shared = [
                f
                for f in full_path.parent.iterdir()
                if f.suffix != ".bin" and f not in (graph_file(full_path), full_meta)
            ]
            for f in [*shared, full_meta]:
                os.link(f, index_path.parent / f.name)
        print(f"Built {graph} graph in {time.time() - start:.0f}s")

    pivots, codes = pq_files(index_path, args.pq_chunks)
    if not codes.exists():
        write_pq_files(data, args.pq_chunks, pivots, codes)
    return index_path


def search_sweep(
    index_path: Path, queries: np.ndarray, exact: np.ndarray, corpus: np.ndarray, ids, args
):
    truth = [{ids[j] for j in row} for row in exact]
    truth3 = [{ids[j] for j in row[:3]} for row in exact]

    # Warmup starts the live embedding server, which would take the cached server's port
    live = args.server == "live"
    searcher = LeannSearcher(str(index_path), enable_warmup=live, use_daemon=False)
    backend = searcher.backend_impl
    # LEANN never loads PQ codes; give them to the searcher's FAISS index directly
    if not backend._index.hnsw.load_pq_pruning_data(
        *map(str, pq_files(index_path, args.pq_chunks))
    ):
        raise RuntimeError(f"Failed to load PQ files for {index_path}")
    server = live_server(searcher, args.port) if live else cached_distance_server(corpus, args.port)
    try:
        with server as port:

            def search(q, complexity, strategy, ratio):
                return backend.search(
                    q[None, :],
                    args.top_k,
                    complexity=complexity,
                    prune_ratio=ratio,
                    pruning_strategy=strategy,
                    recompute_embeddings=True,
                    zmq_port=port,
                )["labels"][0]

            search(queries[0], 32, "global", 0.0)  # warm the model and the server's batch path
            for strategy, ratio in args.settings:
                for complexity in args.complexities:
                    rows = []
                    for q, t, t3 in zip(queries, truth, truth3):
                        faiss.cvar.hnsw_stats.reset()
                        start = time.perf_counter()
                        labels = search(q, complexity, strategy, ratio)
                        elapsed = time.perf_counter() - start
                        stats = faiss.cvar.hnsw_stats
                        rows.append(
                            (
                                len(t & set(labels)) / len(t),
                                len(t3 & set(labels[:3])) / 3,
                                stats.ndis,
                                stats.n_pq_calcs,
                                elapsed,
                            )
                        )
                    r10, r3, ndis, npq, secs = np.array(rows).T
                    yield {
                        "server": args.server,
                        "strategy": strategy,
                        "prune_ratio": ratio,
                        "complexity": complexity,
                        "recall@3": r3.mean(),
                        f"recall@{args.top_k}": r10.mean(),
                        "recomputed": ndis.mean(),
                        "pq_distances": npq.mean(),
                        "latency_ms": secs.mean() * 1000,
                        "latency_p95_ms": np.percentile(secs, 95) * 1000,
                    }
    finally:
        searcher.cleanup()


def parse_setting(value: str) -> tuple[str, float]:
    strategy, ratio = value.split(":")
    return strategy, float(ratio)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--model", default="facebook/contriever")
    parser.add_argument("--num-queries", type=int, default=100)
    parser.add_argument("--max-passages", type=int, help="use the first N passages only")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--pq-chunks", type=int, default=32)
    parser.add_argument("--graphs", nargs="+", default=GRAPHS, choices=GRAPHS)
    parser.add_argument("--complexities", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument(
        "--settings",
        type=parse_setting,
        nargs="+",
        default=[("global", 0.0), ("global", 0.5), ("global", 0.75), ("global", 0.9)],
        help="strategy:prune_ratio pairs; global:0 is LEANN's default search",
    )
    parser.add_argument("--server", choices=["cached", "live"], default="cached")
    parser.add_argument("--port", type=int, default=5557)
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    ids, texts, query_texts = load_beir(args.data_dir, args.num_queries, args.max_passages)
    print(f"{len(ids)} passages, {len(query_texts)} queries")
    embeddings = corpus_embeddings(args.work_dir, texts, args.model)
    queries = query_embeddings(args.work_dir, query_texts, args.model)
    exact = exact_top_k(args.work_dir, queries, embeddings, args.top_k)

    results_file = args.work_dir / "results.jsonl"
    for graph in args.graphs:
        index_path = build_graph(
            args.work_dir, args.data_dir.name, graph, ids, texts, embeddings, args
        )
        sizes = {
            "graph_mb": graph_file(index_path).stat().st_size / 2**20,
            "pq_mb": sum(p.stat().st_size for p in pq_files(index_path, args.pq_chunks)) / 2**20,
        }
        print(f"[{graph}] graph {sizes['graph_mb']:.1f} MB, PQ {sizes['pq_mb']:.1f} MB")
        for row in search_sweep(index_path, queries, exact, embeddings, ids, args):
            row = {"graph": graph, "pq_chunks": args.pq_chunks, **sizes, **row}
            print(
                json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
            )
            with open(results_file, "a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
