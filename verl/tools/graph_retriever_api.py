import os
import json
import pickle
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import faiss
from tqdm import tqdm
from uuid import uuid4
from verl.utils.rollout_trace import rollout_trace_op
import numpy as np
from openai import OpenAI

from verl.tools.base_tool import OpenAIFunctionToolSchema, ToolResponse, BaseTool

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class RetrieverConfig:
    api_key: str = "skxxx"
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1" 
    embedding_model: str = "text-embedding-v4"
    request_batch_size: int = 10     
    request_timeout_s: float = 60.0
    max_retries: int = 3
    type: str = "naive"
    faiss_gpu: bool = False

    embed_cache: bool = True
    embed_cache_dir: str = "./retriever_cache"
    graph_name: str = "biomedical"

    graph_json_path: Optional[str] = None

NODE_TEXT_KEYS = {    "biology": {"paper": ["title","abstract","label","year"], "author": ["name"], "venue": ["name"]},
    "chemistry": {"paper": ["title","abstract","label","year"], "author": ["name"], "venue": ["name"]},
    "materials_science": {"paper": ["title","abstract","label","year"], "author": ["name"], "venue": ["name"]},
    "medicine": {"paper": ["title","abstract","label","year"], "author": ["name"], "venue": ["name"]},
    "physics": {"paper": ["title","abstract","label","year"], "author": ["name"], "venue": ["name"]},
    'amazon': {'item': ['title'], 'brand': ['name']},
    'biomedical': {'Anatomy': ['name'], 'Biological_Process':['name'], 'Cellular_Component':['name'], 'Compound':['name'], 'Disease':['name'], 'Gene':['name'], 'Molecular_Function':['name'], 'Pathway':['name'], 'Pharmacologic_Class':['name'], 'Side_Effect':['name'], 'Symptom':['name']},
    'legal': {'opinion': ['plain_text'], 'opinion_cluster': ['syllabus'], 'docket': ['pacer_case_id','case_name'], 'court': ['full_name']},
    'goodreads': {'book': ['title'], 'author': ['name'], 'publisher': ['name'], 'series': ['title']},
    'dblp': {'paper': ['title'], 'author': ['name', 'organization'], 'venue': ['name']}
    }


class FaissRetrieverTool(BaseTool):
    name = "graph_node_retriever"
    description = (
        "Retrieve the most relevant node(s) from a heterogeneous graph by semantic similarity. "
    )

    def __init__(self, config: dict, tool_schema: "OpenAIFunctionToolSchema"):
        super().__init__(config, tool_schema)

        cfg = RetrieverConfig(**config) if isinstance(config, dict) else config
        self.cfg = cfg

        os.makedirs(self.cfg.embed_cache_dir, exist_ok=True)


        if self.cfg.graph_json_path is not None:
            with open(self.cfg.graph_json_path, "r", encoding="utf-8") as f:
                self.graph = json.load(f)
        else:
            self.graph = config.get("graph")
            if self.graph is None:
                raise ValueError("Either graph_json_path or graph must be provided in config.")


        api_key = self.cfg.api_key

        if not api_key:
            raise ValueError(
                f"Missing API key: env var {self.cfg.api_key} is not set."
            )

        self.client = OpenAI(
            api_key=api_key,
            base_url=self.cfg.base_url,
        )

        # ---- init index ----
        self.index = None
        self.doc_lookup: List[Any] = []
        self.doc_type: List[str] = []

        self.reset()


    def reset(self):
        docs, ids, meta_type = self.process_graph()
        embeds, ids_cache, meta_type_cache = self._load_or_build_embeddings(docs, ids, meta_type)
        if ids_cache!= None and meta_type_cache!= None:
            self.doc_lookup = ids_cache
            self.doc_type = meta_type_cache
        self.init_index_and_add(embeds)

    def process_graph(self) -> Tuple[List[str], List[Any], List[str]]:
        docs: List[str] = []
        ids: List[Any] = []
        meta_type: List[str] = []
        node_text_keys = NODE_TEXT_KEYS[self.cfg.graph_name]
        for node_type_key in self.graph.keys():
            # e.g. "paper_nodes" -> "paper"
            node_type = node_type_key.split("_nodes")[0]

            text_fields = node_text_keys[node_type]
            logger.info(f"Loading text for node_type={node_type}, fields={text_fields}")
            print(f"Loading text for node_type={node_type}, fields={text_fields}")
            for nid, node_obj in self.graph[node_type_key].items():
                feats = node_obj.get("features", {}) or {}
                parts: List[str] = []
                for f in text_fields:
                    val = feats.get(f)
                    if val is not None:
                        parts.append(str(val))
                text = " | ".join(parts) if parts else ""
                docs.append(text)
                ids.append(nid)
                meta_type.append(node_type)

        self.doc_lookup = ids
        self.doc_type = meta_type
        return docs, ids, meta_type

    def _cache_path(self) -> str:
        safe_model = self.cfg.embedding_model.replace("/", "_")
        keys_sig = str(sorted((k, tuple(v)) for k, v in (NODE_TEXT_KEYS[self.cfg.graph_name] or {}).items()))
        return os.path.join(self.cfg.embed_cache_dir, f"cache-{safe_model}.pkl")

    def _load_or_build_embeddings(
        self, docs: List[str], ids: List[Any], meta_type: List[str]
    ) -> np.ndarray:
        cache_path = self._cache_path()
        print(f'cache path:{cache_path}')
        if self.cfg.embed_cache and os.path.isfile(cache_path):
            embeds, cached_ids, cached_types = pickle.load(open(cache_path, "rb"))
            return embeds, cached_ids, cached_types

        logger.info("Building embeddings via Qwen embedding API...")
        embeds = self._embed_texts_api(docs)

        embeds = embeds.astype(np.float32, copy=False)
        faiss.normalize_L2(embeds)

        if self.cfg.embed_cache:
            pickle.dump([embeds, ids, meta_type], open(cache_path, "wb"))
            logger.info(f"Saved embeddings cache to {cache_path}")

        return embeds, None, None


    def _embed_texts_api(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        all_vecs: List[List[float]] = []
        bs = max(1, int(self.cfg.request_batch_size))

        for start in range(0, len(texts), bs):
            batch = texts[start : start + bs]

            last_err: Optional[Exception] = None
            for attempt in range(self.cfg.max_retries):
                try:
                    resp = self.client.embeddings.create(
                        model=self.cfg.embedding_model,
                        input=batch,
                        timeout=self.cfg.request_timeout_s,
                        dimensions=256,
                    )

                    vecs = [item.embedding for item in resp.data]
                    all_vecs.extend(vecs)
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    logger.warning(
                        f"Embedding request failed (batch {start}-{start+len(batch)}), "
                        f"attempt {attempt+1}/{self.cfg.max_retries}: {type(e).__name__}: {e}"
                    )
            if last_err is not None:
                raise last_err

        embeds = np.asarray(all_vecs, dtype=np.float32)
        if embeds.shape[0] != len(texts):
            raise RuntimeError(
                f"Embedding count mismatch: got {embeds.shape[0]}, expected {len(texts)}"
            )
        return embeds

    def _initialize_faiss_index(self, dim: int):
        self.index = faiss.IndexFlatIP(dim)


    def init_index_and_add(self, embeds: np.ndarray):
        logger.info("Initializing FAISS index...")
        dim = int(embeds.shape[1])
        self._initialize_faiss_index(dim)
        self.index.add(embeds)


    async def create(self, instance_id: Optional[str] = None,  **kwargs) -> tuple[str, ToolResponse]:
        if instance_id is None:
            instance_id = str(uuid4())
        
        return instance_id, ToolResponse()
    
    @rollout_trace_op
    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        **kwargs,
    ) -> tuple[str, float, dict]:
        if self.index is None:
            raise ValueError("Index is not initialized")

        queries: List[str] = parameters["queries"]
        topk = int(parameters.get("topk", 3))
        return_node_payload = bool(parameters.get("return_node_payload", True))

        if not queries:
            return {"topk": topk, "results": [], "node_ids": [], "mapping": {}}

        Q = self._embed_texts_api(queries)
        faiss.normalize_L2(Q)

        D, I = self.index.search(Q, topk)

        results: List[Dict[str, Any]] = []
        node_ids: List[Any] = []
        mapping: Dict[str, Any] = {}

        for qi, query in enumerate(queries):
            local_idx0 = int(I[qi, 0])
            score0 = float(D[qi, 0])
            nid0 = self.doc_lookup[local_idx0]
            ntype0 = self.doc_type[local_idx0]

            feat0 = NODE_TEXT_KEYS[self.cfg.graph_name][ntype0][0]
            node_key0 = f"{ntype0}_nodes"
            if self.graph[node_key0][nid0]['features'][feat0] is None and len(NODE_TEXT_KEYS[self.cfg.graph_name][ntype0] > 1):
                feat0 = NODE_TEXT_KEYS[self.cfg.graph_name][ntype0][1]

            node_payload0 = None
            if return_node_payload:
                node_key0 = f"{ntype0}_nodes"
                node_payload0 = self.graph[node_key0][nid0]['features'][feat0]

            rec = {
                "query": query,
                "node_id": nid0,
                "node_type": ntype0,
                feat0: node_payload0[:512],
            }

            if topk > 1:
                top_list = []
                for rank in range(topk):
                    li = int(I[qi, rank])
                    sc = float(D[qi, rank])
                    nid_k = self.doc_lookup[li]
                    ntype_k = self.doc_type[li]
                    node_key_k = f"{ntype_k}_nodes"
                    feat_k = NODE_TEXT_KEYS[self.cfg.graph_name][ntype_k][0]
                    if self.graph[node_key_k][nid_k]['features'][feat_k] is None and len(NODE_TEXT_KEYS[self.cfg.graph_name][ntype_k] > 1):
                        feat_k = NODE_TEXT_KEYS[self.cfg.graph_name][ntype_k][1]
                    node_fea = self.graph[node_key_k][nid_k]['features'][feat_k]
                    top_list.append({
                        "node_id": nid_k,
                        "node_type": ntype_k,
                        "score": round(sc, 2),
                        feat_k: node_fea[:512],
                    })
                rec = top_list

            results.append(rec)
            node_ids.append(nid0)
            mapping[query] = nid0 
        
        results_dict = {
            "topk": topk,
            "results": results,
        }
        out_text = str(results_dict)

        return ToolResponse(text=out_text), None, None
