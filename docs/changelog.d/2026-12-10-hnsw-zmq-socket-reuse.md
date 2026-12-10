## 2026-12-10: Reuse ZMQ connections in HNSW recompute search; benchmark two-level search and degree pruning

- HNSW searches with recompute (the default) opened a new TCP connection to the embedding
  server for every distance and embedding request, and each closed connection waits about
  30 s in `TIME_WAIT`. At high request rates this used up every local ephemeral port
  (16,384 on macOS), so unrelated programs on the machine could no longer open connections.
  The FAISS fork now keeps one connection per thread and reconnects only after a failed
  request or a port change. Results are unchanged; cached-distance searches on BEIR FiQA
  (57,600 passages, efSearch 64) went from 133 ms to 38 ms per query.
- The FAISS fork's search statistics (`faiss.cvar.hnsw_stats`) were never updated, because
  the search combined a local copy with itself. They now count exact distances (recomputed
  embeddings) and PQ distances per search.
- The fork's high-degree-preserving pruning was switched off by hardcoded flags and read
  node degrees from a fixed path on a research server. It is now driven by
  `IndexHNSW.prune_degree_reference` and `prune_hub_ratio`; it stays off unless set.
- New `benchmarks/two_level_search_eval.py` and `benchmarks/prepare_rpj_wiki.py` measure
  the paper's two-level search (PQ-guided recomputation) and degree pruning against
  LEANN's default HNSW search, on BEIR FiQA or a sample of the paper's RPJ-Wiki datastore.
  LEANN's own build and search code is unchanged.
