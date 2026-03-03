#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""

Usage examples:
  python build_retriever_cache.py \
    --graph_json_path /path/to/graph.json \
    --graph_name goodreads \
    --embed_cache_dir /path/to/cache_dir \
    --embedding_model text-embedding-v4 \
    --api_key_env DASHSCOPE_API_KEY \
    --base_url https://dashscope.aliyuncs.com/compatible-mode/v1 \
    --request_batch_size 10 \
    --concurrency 8

  # quick retrieval test
  python build_retriever_cache.py ... \
    --queries "harry potter" "tolkien" --topk 5
"""

import os
import json
import pickle
import argparse
import hashlib
import asyncio
import random
from typing import Any, Dict, List, Tuple, Optional

import faiss
import numpy as np
from tqdm import tqdm
from openai import OpenAI, AsyncOpenAI


NODE_TEXT_KEYS = {
    "biology": {"paper": ["title"], "author": ["name"], "venue": ["name"]},
    "chemistry": {"paper": ["title"], "author": ["name"], "venue": ["name"]},
    "materials_science": {"paper": ["title"], "author": ["name"], "venue": ["name"]},
    "medicine": {"paper": ["title"], "author": ["name"], "venue": ["name"]},
    "physics": {"paper": ["title"], "author": ["name"], "venue": ["name"]},
    "amazon": {"item": ["title"], "brand": ["name"]},
    "biomedical": {
        "Anatomy": ["name"],
        "Biological_Process": ["name"],
        "Cellular_Component": ["name"],
        "Compound": ["name"],
        "Disease": ["name"],
        "Gene": ["name"],
        "Molecular_Function": ["name"],
        "Pathway": ["name"],
        "Pharmacologic_Class": ["name"],
        "Side_Effect": ["name"],
        "Symptom": ["name"],
    },
    "legal": {
        "opinion": ["plain_text"],
        "opinion_cluster": ["syllabus"],
        "docket": ["pacer_case_id", "case_name"],
        "court": ["full_name"],
    },
    "goodreads": {"book": ["title"], "author": ["name"], "publisher": ["name"], "series": ["title"]},
    "dblp": {"paper": ["title"], "author": ["name", "organization"], "venue": ["name"]},
}


# -----------------------------
# Cache helpers
# -----------------------------
def _stable_sig(obj: Any) -> str:
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]


def compute_cache_path(
    embed_cache_dir: str, embedding_model: str, graph_name: str, dimensions: int
) -> str:
    safe_model = embedding_model.replace("/", "_")
    keys_obj = NODE_TEXT_KEYS.get(graph_name, {})
    keys_sig = _stable_sig(keys_obj)
    fname = f"cache-{safe_model}.pkl"
    return os.path.join(embed_cache_dir, fname)

def load_cache(cache_path: str) -> Tuple[np.ndarray, List[Any], List[str]]:
    with open(cache_path, "rb") as f:
        obj = pickle.load(f)

    # Newer/other format: dict
    if isinstance(obj, dict):
        if not all(k in obj for k in ("embeds", "ids", "meta_type")):
            raise ValueError(f"Cache dict missing keys. Got keys={list(obj.keys())}")
        embeds, ids, meta_type = obj["embeds"], obj["ids"], obj["meta_type"]

    # Desired format: [embeds, ids, meta_type]
    elif isinstance(obj, (list, tuple)):
        if len(obj) != 3:
            raise ValueError(f"Cache list/tuple must have len=3, got len={len(obj)}")
        embeds, ids, meta_type = obj

    else:
        raise TypeError(f"Unsupported cache format type: {type(obj)}")

    return np.asarray(embeds, dtype=np.float32), list(ids), list(meta_type)



def save_cache(cache_path: str, embeds: np.ndarray, ids: List[Any], meta_type: List[str]) -> None:
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    payload = [
        np.asarray(embeds, dtype=np.float32),
        list(ids),
        list(meta_type),
    ]
    with open(cache_path, "wb") as f:
        pickle.dump(payload, f)


# -----------------------------
# FAISS
# -----------------------------
def build_faiss_ip_index(embeds: np.ndarray) -> faiss.Index:
    embeds = np.asarray(embeds, dtype=np.float32)
    faiss.normalize_L2(embeds)  # cosine via IP
    dim = embeds.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeds)
    return index


# -----------------------------
# OpenAI client helpers
# -----------------------------
def get_openai_client(api_key: Optional[str], api_key_env: str, base_url: str) -> OpenAI:
    if not api_key:
        api_key = os.getenv(api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key. Provide --api_key or set env {api_key_env}.")
    return OpenAI(api_key=api_key, base_url=base_url)


def get_async_openai_client(api_key: Optional[str], api_key_env: str, base_url: str) -> AsyncOpenAI:
    if not api_key:
        api_key = os.getenv(api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key. Provide --api_key or set env {api_key_env}.")
    return AsyncOpenAI(api_key=api_key, base_url=base_url)


# -----------------------------
# Embedding (sync) - fallback
# -----------------------------
def embed_texts_via_api_sync(
    client: OpenAI,
    texts: List[str],
    embedding_model: str,
    request_batch_size: int = 10,
    timeout_s: float = 60.0,
    max_retries: int = 3,
    dimensions: int = 256,
) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    all_vecs: List[List[float]] = []
    bs = max(1, int(request_batch_size))

    for start in tqdm(range(0, len(texts), bs), desc="Embedding(sync)"):
        batch = texts[start : start + bs]
        last_err: Optional[Exception] = None

        for attempt in range(max_retries):
            try:
                resp = client.embeddings.create(
                    model=embedding_model,
                    input=batch,
                    timeout=timeout_s,
                    dimensions=dimensions,
                )
                vecs = [item.embedding for item in resp.data]
                all_vecs.extend(vecs)
                last_err = None
                break
            except Exception as e:
                last_err = e
                sleep_s = min(8.0, (2**attempt) * 0.5) + random.random() * 0.2
                print(
                    f"[warn] embedding failed batch {start}-{start+len(batch)} "
                    f"attempt {attempt+1}/{max_retries}: {type(e).__name__}: {e} "
                    f"(sleep {sleep_s:.2f}s)"
                )
                import time

                time.sleep(sleep_s)

        if last_err is not None:
            raise last_err

    embeds = np.asarray(all_vecs, dtype=np.float32)
    if embeds.shape[0] != len(texts):
        raise RuntimeError(f"Embedding count mismatch: got {embeds.shape[0]}, expected {len(texts)}")

    faiss.normalize_L2(embeds)
    return embeds


# -----------------------------
# Embedding (async + concurrency)
# -----------------------------
async def _embed_one_batch_async(
    client: AsyncOpenAI,
    embedding_model: str,
    batch: List[str],
    timeout_s: float,
    dimensions: int,
    max_retries: int,
) -> List[List[float]]:
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = await client.embeddings.create(
                model=embedding_model,
                input=batch,
                timeout=timeout_s,
                dimensions=dimensions,
            )
            return [item.embedding for item in resp.data]
        except Exception as e:
            last_err = e
            sleep_s = min(8.0, (2**attempt) * 0.5) + random.random() * 0.2
            print(
                f"[warn] embedding failed batch(size={len(batch)}) attempt {attempt+1}/{max_retries}: "
                f"{type(e).__name__}: {e} (sleep {sleep_s:.2f}s)"
            )
            await asyncio.sleep(sleep_s)
    raise last_err  # type: ignore[misc]


async def embed_texts_via_api_async(
    client: AsyncOpenAI,
    texts: List[str],
    embedding_model: str,
    request_batch_size: int = 10,
    timeout_s: float = 60.0,
    max_retries: int = 3,
    dimensions: int = 256,
    concurrency: int = 8,
) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    bs = max(1, int(request_batch_size))
    batches = [texts[i : i + bs] for i in range(0, len(texts), bs)]

    sem = asyncio.Semaphore(max(1, int(concurrency)))
    results: List[Optional[List[List[float]]]] = [None] * len(batches)

    async def worker(i: int, batch: List[str]):
        async with sem:
            vecs = await _embed_one_batch_async(
                client=client,
                embedding_model=embedding_model,
                batch=batch,
                timeout_s=timeout_s,
                dimensions=dimensions,
                max_retries=max_retries,
            )
            results[i] = vecs

    tasks = [asyncio.create_task(worker(i, b)) for i, b in enumerate(batches)]

    for fut in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Embedding(async)"):
        await fut

    all_vecs: List[List[float]] = []
    for r in results:
        if r is None:
            raise RuntimeError("Internal error: missing async embedding batch result.")
        all_vecs.extend(r)

    embeds = np.asarray(all_vecs, dtype=np.float32)
    if embeds.shape[0] != len(texts):
        raise RuntimeError(f"Embedding count mismatch: got {embeds.shape[0]}, expected {len(texts)}")

    faiss.normalize_L2(embeds)
    return embeds


# -----------------------------
# Graph processing
# -----------------------------
def process_graph(graph: Dict[str, Any], graph_name: str) -> Tuple[List[str], List[Any], List[str]]:
    """
    Returns per-node docs (may contain duplicates).
    Skips empty docs.
    """
    if graph_name not in NODE_TEXT_KEYS:
        raise KeyError(f"Unknown graph_name={graph_name}. Available: {list(NODE_TEXT_KEYS.keys())}")

    node_text_keys = NODE_TEXT_KEYS[graph_name]
    docs: List[str] = []
    ids: List[Any] = []
    meta_type: List[str] = []

    for node_type_key in graph.keys():
        # e.g., "author_nodes" -> "author"
        node_type = node_type_key.split("_nodes")[0]
        if node_type not in node_text_keys:
            continue

        text_fields = node_text_keys[node_type]
        node_dict = graph[node_type_key]  # nid -> node_obj

        for nid, node_obj in node_dict.items():
            feats = (node_obj.get("features", {}) or {}) if isinstance(node_obj, dict) else {}
            parts: List[str] = []
            for f in text_fields:
                v = feats.get(f)
                if v is None:
                    continue
                s = str(v).strip()
                if s:
                    parts.append(s)

            text = " | ".join(parts).strip()
            if not text:
                continue  # skip empty

            docs.append(text)
            ids.append(nid)
            meta_type.append(node_type)

    return docs, ids, meta_type


def dedup_texts(docs: List[str]) -> Tuple[List[str], List[int]]:
    """
    docs -> unique_texts + mapping idx_in_docs -> idx_in_unique_texts
    """
    unique_texts: List[str] = []
    index_map: Dict[str, int] = {}
    rev: List[int] = []

    for t in docs:
        j = index_map.get(t)
        if j is None:
            j = len(unique_texts)
            index_map[t] = j
            unique_texts.append(t)
        rev.append(j)

    return unique_texts, rev


def expand_unique_embeds_to_docs(unique_embeds: np.ndarray, rev: List[int]) -> np.ndarray:
    """
    unique_embeds: [U, D]
    rev: length N, each in [0, U)
    -> embeds: [N, D]
    """
    if len(rev) == 0:
        return np.zeros((0, unique_embeds.shape[1]), dtype=np.float32)
    return unique_embeds[np.asarray(rev, dtype=np.int64)]


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--graph_json_path",
        default="processed_data/legal/graph.json",
    )
    ap.add_argument("--graph_name", default="legal")
    ap.add_argument(
        "--embed_cache_dir",
        default="retriever_cache/legal",
    )
    ap.add_argument("--embedding_model", default="text-embedding-v4")

    # API (IMPORTANT: do NOT hardcode api keys)
    ap.add_argument("--api_key", default="sk-", help="(recommended: leave empty and use env)")
    ap.add_argument("--api_key_env", default="DASHSCOPE_API_KEY", help="Env var name for API key")
    ap.add_argument("--base_url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--request_batch_size", type=int, default=6)
    ap.add_argument("--timeout_s", type=float, default=60.0)
    ap.add_argument("--max_retries", type=int, default=5)
    ap.add_argument("--dimensions", type=int, default=256)

    # performance
    ap.add_argument("--async_embed", action="store_true", help="Use async concurrent embedding requests.")
    ap.add_argument("--concurrency", type=int, default=5, help="Max concurrent requests when --async_embed enabled.")

    # behavior
    ap.add_argument("--rebuild", action="store_true", help="Force rebuild cache even if exists.")
    ap.add_argument("--queries", nargs="*", default=None, help="Optional: queries for a quick retrieval test.")
    ap.add_argument("--topk", type=int, default=1)

    args = ap.parse_args()

    cache_path = compute_cache_path(args.embed_cache_dir, args.embedding_model, args.graph_name, args.dimensions)
    print(f"[cache_path] {cache_path}")

    # load graph
    with open(args.graph_json_path, "r", encoding="utf-8") as f:
        graph = json.load(f)

    # load or build cache
    if (not args.rebuild) and os.path.isfile(cache_path):
        embeds, ids, meta_type = load_cache(cache_path)
        print("[cache_loaded]")
    else:
        print("[cache_build] building embeddings and writing cache...")

        docs, ids, meta_type = process_graph(graph, args.graph_name)
        print(f"[graph] docs(nonempty)={len(docs)} ids={len(ids)} meta_type={len(meta_type)}")

        unique_texts, rev = dedup_texts(docs)
        print(f"[dedup] unique_texts={len(unique_texts)} (dedup_ratio={len(unique_texts)/max(1,len(docs)):.4f})")

        if args.async_embed:
            client = get_async_openai_client(args.api_key, args.api_key_env, args.base_url)
            unique_embeds = asyncio.run(
                embed_texts_via_api_async(
                    client=client,
                    texts=unique_texts,
                    embedding_model=args.embedding_model,
                    request_batch_size=args.request_batch_size,
                    timeout_s=args.timeout_s,
                    max_retries=args.max_retries,
                    dimensions=args.dimensions,
                    concurrency=args.concurrency,
                )
            )
        else:
            client = get_openai_client(args.api_key, args.api_key_env, args.base_url)
            unique_embeds = embed_texts_via_api_sync(
                client=client,
                texts=unique_texts,
                embedding_model=args.embedding_model,
                request_batch_size=args.request_batch_size,
                timeout_s=args.timeout_s,
                max_retries=args.max_retries,
                dimensions=args.dimensions,
            )

        embeds = expand_unique_embeds_to_docs(unique_embeds, rev)
        save_cache(cache_path, embeds, ids, meta_type)
        print("[cache_saved]")

    embeds = np.asarray(embeds, dtype=np.float32)
    print(f"  embeds shape: {embeds.shape}, dtype={embeds.dtype}")
    print(f"  ids: {len(ids)}")
    print(f"  meta_type: {len(meta_type)} (unique={len(set(meta_type))})")

    # build index
    index = build_faiss_ip_index(embeds)
    print(f"[faiss] ntotal={index.ntotal}")

    # retrieval test
    if not args.queries:
        print("[done] (no queries provided)")
        return

    # embed queries
    if args.async_embed:
        client_q = get_async_openai_client(args.api_key, args.api_key_env, args.base_url)
        Q = asyncio.run(
            embed_texts_via_api_async(
                client=client_q,
                texts=args.queries,
                embedding_model=args.embedding_model,
                request_batch_size=args.request_batch_size,
                timeout_s=args.timeout_s,
                max_retries=args.max_retries,
                dimensions=args.dimensions,
                concurrency=min(args.concurrency, 4),  # queries usually small; avoid overkill
            )
        )
    else:
        client_q = get_openai_client(args.api_key, args.api_key_env, args.base_url)
        Q = embed_texts_via_api_sync(
            client=client_q,
            texts=args.queries,
            embedding_model=args.embedding_model,
            request_batch_size=args.request_batch_size,
            timeout_s=args.timeout_s,
            max_retries=args.max_retries,
            dimensions=args.dimensions,
        )

    D, I = index.search(Q, args.topk)

    print("\n[retrieval_test]")
    for qi, q in enumerate(args.queries):
        print(f"\nquery[{qi}]: {q}")
        for rank in range(args.topk):
            li = int(I[qi, rank])
            sc = float(D[qi, rank])
            nid = ids[li]
            ntype = meta_type[li]
            node_key = f"{ntype}_nodes"

            # show the "first" configured text field as a label (same as your original)
            feats_name = NODE_TEXT_KEYS[args.graph_name][ntype][0]
            node = graph.get(node_key, {}).get(nid, None)
            name = None
            if isinstance(node, dict):
                feats = node.get("features", {}) or {}
                name = feats.get(feats_name)

            print(f"  rank={rank+1} score={sc:.4f} node_id={nid} node_type={ntype} name={name}")


if __name__ == "__main__":
    main()
