"""
Sample an RPJ-Wiki subset of the LEANN paper's datastore for two_level_search_eval.py.

The datastore (Hugging Face dataset LEANN-RAG/leann-rag-evaluation-data) holds 60M
256-token Wikipedia passages in 8 JSONL shards (78 GiB). They are stored by language, so a
prefix would be a single language. This script instead reads random 256 KiB blocks across
all shards with HTTP range requests: the sample keeps the datastore's language mix and
only ~1.2 KB per sampled passage is downloaded. Blocks are taken in a seeded random order,
so the first N passages of a sample are themselves a random sample (two_level_search_eval.py
--max-passages runs on such a prefix).

Queries are the 3,610 NQ-open questions the paper evaluates with, kept in the prompt
template benchmarks/run_evaluation.py embeds them in. The output uses the BEIR layout that
two_level_search_eval.py reads. The datastore was embedded with facebook/contriever-msmarco.

Usage:
    uv run python benchmarks/prepare_rpj_wiki.py --out-dir DATA/rpj_wiki_2M --num-passages 2000000
"""

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfFileSystem

REPO = "datasets/LEANN-RAG/leann-rag-evaluation-data"
SHARDS = [f"indices/rpj_wiki/rpj_wiki.passages.{i}.jsonl" for i in range(8)]
QUERIES = "queries/nq_open.jsonl"
BLOCK = 1 << 18

_local = threading.local()


def filesystem() -> HfFileSystem:
    # One client per thread; the dataset is public, so send no token
    if not hasattr(_local, "fs"):
        _local.fs = HfFileSystem(token=False, skip_instance_cache=True)
    return _local.fs


def read_block(shard: str, start: int) -> list[dict]:
    """Passages whose line lies entirely inside [start, start + BLOCK)."""
    for attempt in range(5):
        try:
            raw = filesystem().cat_file(f"{REPO}/{shard}", start=start, end=start + BLOCK)
            break
        except OSError:  # requests and Hub HTTP errors derive from OSError
            if attempt == 4:
                raise
            time.sleep(2**attempt)
    lines = raw.split(b"\n")
    # The first line may begin before the block and the last may run past it
    complete = lines[:-1] if start == 0 else lines[1:-1]
    return [json.loads(line) for line in complete if line]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--num-passages", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    fs = filesystem()
    sizes = [fs.info(f"{REPO}/{shard}")["size"] for shard in SHARDS]
    blocks = [
        (shard, b * BLOCK) for shard, size in zip(SHARDS, sizes) for b in range(size // BLOCK)
    ]
    order = np.random.default_rng(args.seed).permutation(len(blocks))

    passages: list[dict] = []
    blocks_read = 0
    start_time = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        while len(passages) < args.num_passages:
            wave = [blocks[i] for i in order[blocks_read : blocks_read + args.workers * 4]]
            blocks_read += len(wave)
            # map keeps wave order, so the sample depends only on the seed
            for records in pool.map(lambda block: read_block(*block), wave):
                passages.extend(records)
            print(
                f"{min(len(passages), args.num_passages)}/{args.num_passages} passages "
                f"from {blocks_read} blocks, {time.time() - start_time:.0f}s",
                flush=True,
            )
    passages = passages[: args.num_passages]
    ids = [p["id"] for p in passages]
    if len(set(ids)) != len(ids):
        raise RuntimeError("Sampled passages have duplicate ids")

    (args.out_dir / "corpus").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "queries").mkdir(exist_ok=True)
    pd.DataFrame({"_id": ids, "title": "", "text": [p["text"] for p in passages]}).to_parquet(
        args.out_dir / "corpus" / "corpus-00000-of-00001.parquet"
    )
    queries = [json.loads(line)["query"] for line in fs.cat_file(f"{REPO}/{QUERIES}").splitlines()]
    query_ids = [str(i) for i in range(len(queries))]
    pd.DataFrame({"_id": query_ids, "text": queries}).to_parquet(
        args.out_dir / "queries" / "queries-00000-of-00001.parquet"
    )
    (args.out_dir / "test.tsv").write_text("query-id\n" + "\n".join(query_ids) + "\n")
    manifest = {
        "source": f"{REPO} rpj_wiki passages (60M), random {BLOCK // 1024} KiB blocks",
        "seed": args.seed,
        "num_passages": len(passages),
        "blocks_read": blocks_read,
        "num_queries": len(queries),
        "embedding_model": "facebook/contriever-msmarco",
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(passages)} passages and {len(queries)} queries to {args.out_dir}")


if __name__ == "__main__":
    main()
