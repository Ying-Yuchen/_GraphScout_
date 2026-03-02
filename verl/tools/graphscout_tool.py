
import asyncio
import logging
import io
import json
import contextlib
import re
from typing import Any, Optional
import os
import signal
import threading

import multiprocessing as mp
import io, contextlib, traceback


import datasets
import networkx as nx

from verl.tools.base_tool import OpenAIFunctionToolSchema, ToolResponse, BaseTool
from verl.utils.dataset import RLHFDataset
from verl.utils.rollout_trace import rollout_trace_op
from uuid import uuid4

from verl.tools.utils.graphscout_utils import extract_answer_from_solution, judge_graph_answer_binary, compute_avg_f1





logger = logging.getLogger(__name__)


class _ExecTimeout(Exception):
    pass



import sys, time, io, contextlib
from dataclasses import dataclass
from typing import Any, Dict, Optional, List
from neo4j import AsyncGraphDatabase, AsyncDriver

def _blocked_open(*args, **kwargs):
    raise PermissionError("File I/O is disabled in this sandbox (open is blocked).")

_ALLOWED_IMPORTS = {
    "math", "statistics", "random", "itertools", "functools",
    "collections", "re", "json",
}

_BLOCKED_IMPORT_PREFIXES = (
    "os", "sys", "subprocess", "pathlib", "shutil", "socket",
    "http", "urllib", "requests", "pickle", "importlib", "builtins",
)

def _safe_import(name: str, globals=None, locals=None, fromlist=(), level=0):
    top = name.split(".", 1)[0]
    if top in _BLOCKED_IMPORT_PREFIXES:
        raise ImportError(f"Import blocked: {top}")
    if top not in _ALLOWED_IMPORTS:
        raise ImportError(f"Import not allowed: {top}")
    return __import__(name, globals, locals, fromlist, level)

def _safe_builtins() -> Dict[str, Any]:
    return {
        "print": print,
        "open": _blocked_open,

        "int": int, "float": float, "str": str, "bool": bool,
        "list": list, "dict": dict, "set": set, "tuple": tuple,

        "len": len, "range": range, "enumerate": enumerate, "zip": zip,
        "sorted": sorted, "min": min, "max": max, "sum": sum, "abs": abs,
        "any": any, "all": all, "isinstance": isinstance,
        "reversed": reversed, "slice": slice,
        "globals": globals, "locals": locals,

        "Exception": Exception, "ValueError": ValueError, "KeyError": KeyError, "TypeError": TypeError,

        "__import__": _safe_import,
    }


_WRITE_PAT = re.compile(
    r"\b("
    r"CREATE|MERGE|DELETE|SET|REMOVE|DROP|"
    r"LOAD\s+CSV|"
    r"CALL|"
    r"APOC"
    r")\b",
    re.IGNORECASE,
)

def _strip_comments(q: str) -> str:
    q = re.sub(r"//.*?$", "", q, flags=re.MULTILINE)
    q = re.sub(r"/\*.*?\*/", "", q, flags=re.DOTALL)
    return q

def _readonly_check(query: str) -> Optional[str]:
    q = _strip_comments(query).strip()
    if _WRITE_PAT.search(q):
        return "Write operations are blocked (read-only Cypher mode)."
    return None


@dataclass
class ExecResult:
    output: str
    error: Optional[str] = None


class CustomGraphTool(BaseTool):

    def __init__(self, config: dict, tool_schema):
        super().__init__(config, tool_schema)

        self.code_pattern = re.compile(r"```python(.*?)```", re.DOTALL)
        self.neo4j_url: str = config.get("neo4j_url")
        self.neo4j_user: str = config.get("neo4j_user")
        self.neo4j_password: str = config.get("neo4j_password")
        self.database: str = config.get("neo4j_database", "neo4j")

        if not (self.neo4j_url and self.neo4j_user and self.neo4j_password):
            raise ValueError("Neo4j config missing: neo4j_url/neo4j_user/neo4j_password must be provided")

        self.timeout_sec: int = int(config.get("timeout_sec", 30))          
        self.cypher_timeout_sec: int = int(config.get("cypher_timeout_sec", 20))
        self.max_records: int = int(config.get("max_records", 200))

        self.driver: AsyncDriver = AsyncGraphDatabase.driver(
            self.neo4j_url,
            auth=(self.neo4j_user, self.neo4j_password),
        )

        self._sessions: Dict[str, Dict[str, Any]] = {}

        logger.info("[CustomGraphTool/Neo4j] connected: %s (db=%s)", self.neo4j_url, self.database)

    async def aclose(self):
        await self.driver.close()

    def _make_session_locals(self) -> Dict[str, Any]:
        return {
            "__builtins__": _safe_builtins(),
            "STATE": {"anchors": {}, "sets": {}, "paths": {}, "notes": {}},
        }

    def _strip_code_fence(self, code: str) -> str:
        if not isinstance(code, str):
            code = str(code)

        s = code.strip()
        if "```" not in s:
            return s

        start = s.find("```")
        if start == -1:
            return s
        end = s.find("```", start + 3)
        if end == -1:
            return s

        block = s[start + 3 : end].lstrip()
        lines = block.splitlines()
        if lines and lines[0].strip().lower() in ("python", "py"):
            block = "\n".join(lines[1:])
        return block.strip()

    def _ensure_last_line_print(self, code: str) -> str:
        lines = code.split("\n")
        for i, line in reversed(list(enumerate(lines))):
            if line.strip() == "":
                continue
            if not lines[i].lstrip().startswith("print"):
                lines[i] = f"print({line})"
            break
        return "\n".join(lines)

    async def exec_query(
        self,
        query: str,
        params: Optional[Dict[str, Any]] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        reason = _readonly_check(query)
        if reason is not None:
            return [{"__error__": reason, "__query__": query}]

        params = params or {}
        lim = self.max_records if limit is None else int(limit)

        async with self.driver.session(database=self.database) as session:
            async def _work(tx):
                result = await tx.run(query, **params)
                rows: List[Dict[str, Any]] = []
                i = 0
                async for record in result:
                    rows.append(record.data())
                    i += 1
                    if i >= lim:
                        break
                return rows

            try:
                return await asyncio.wait_for(
                    session.execute_read(_work),
                    timeout=self.cypher_timeout_sec,
                )
            except Exception as e:
                return [{"__error__": f"{type(e).__name__}: {e}", "__query__": query}]

    async def create(self, instance_id: Optional[str] = None, **kwargs) -> tuple[str, ToolResponse]:
        if instance_id is None:
            instance_id = str(uuid4())

        if instance_id not in self._sessions:
            self._sessions[instance_id] = self._make_session_locals()

        return instance_id, ToolResponse()
    
    async def release(self, instance_id: str, **kwargs) -> None:
        try:
            self._sessions.pop(instance_id, None)
        except Exception as e:
            logger.warning("[CustomGraphTool] release failed for %s: %s", instance_id, e)

    @rollout_trace_op
    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        **kwargs,
    ) -> tuple[ToolResponse, float, dict]:
        code = parameters["code"]
        code = self._strip_code_fence(code)
        code = self._ensure_last_line_print(code)

        env = self._sessions.get(instance_id)
        if env is None:
            env = self._make_session_locals()
            self._sessions[instance_id] = env

        loop = asyncio.get_running_loop()

        def cypher(query: str, params: Optional[Dict[str, Any]] = None, limit: Optional[int] = None):
            fut = asyncio.run_coroutine_threadsafe(
                self.exec_query(query, params=params, limit=limit),
                loop,
            )
            return fut.result(timeout=self.cypher_timeout_sec + 5)

        base = env

        exec_env = {
            "__builtins__": base["__builtins__"],
            "STATE": base["STATE"],
            "cypher": cypher,
        }

        def _run_sync() -> ExecResult:
            stdout = io.StringIO()

            def _captured_print(*args, **kwargs):
                sep = kwargs.get("sep", " ")
                end = kwargs.get("end", "\n")
                file = kwargs.get("file", None)

                text = sep.join(str(a) for a in args) + end
                if file is None:
                    stdout.write(text)
                else:
                    try:
                        file.write(text)
                    except Exception:
                        stdout.write(text)

            run_builtins = dict(exec_env["__builtins__"])
            run_builtins["print"] = _captured_print

            run_env = dict(exec_env)
            run_env["__builtins__"] = run_builtins

            try:
                exec(code, run_env)
            except Exception as e:
                out = stdout.getvalue().strip() or "[NO OUTPUT]"
                return ExecResult(output=out, error=f"{type(e).__name__}: {e}")

            out = stdout.getvalue().strip()
            return ExecResult(output=out if out else "[NO OUTPUT]")


        try:
            res: ExecResult = await asyncio.wait_for(
                asyncio.to_thread(_run_sync),
                timeout=self.timeout_sec,
            )
            if res.error:
                return ToolResponse(text=f"[ERROR] {res.error}\n" + (res.output or "")), None, None
            return ToolResponse(text=res.output), None, None
        except asyncio.TimeoutError:
            return ToolResponse(text="[ERROR] Timeout: Code execution timed out"), None, None
        



from transformers import PreTrainedTokenizer, ProcessorMixin
from omegaconf import DictConfig, ListConfig
import copy
from verl.tools.utils.graphscout_prompt import summarize_graph_for_prompt


class GraphRLHFDataset(RLHFDataset):

    def __init__(
        self,
        data_files: str | list[str],
        tokenizer: PreTrainedTokenizer,
        config: DictConfig,
        processor: Optional[ProcessorMixin] = None,
        max_samples: int = -1,
    ):
        if not isinstance(data_files, list | ListConfig):
            data_files = [data_files]

        self.data_files = copy.deepcopy(data_files)
        self.original_data_files = copy.deepcopy(data_files) 
        self.tokenizer = tokenizer
        self.processor = processor
        self.max_samples = max_samples
        self.config = config

        self.cache_dir = os.path.expanduser(config.get("cache_dir", "~/.cache/verl/rlhf"))
        self.prompt_key = config.get("prompt_key", "prompt")
        self.image_key = config.get("image_key", "images")
        self.video_key = config.get("video_key", "videos")
        self.image_patch_size = config.get("image_patch_size", 14)
        self.max_prompt_length = config.get("max_prompt_length", 1024)
        self.return_raw_chat = config.get("return_raw_chat", False)
        self.return_full_prompt = config.get("return_full_prompt", False)
        self.truncation = config.get("truncation", "error")
        self.filter_overlong_prompts = config.get("filter_overlong_prompts", True)
        self.apply_chat_template_kwargs = config.get("apply_chat_template_kwargs", {})

        self.tool_config_path = config.get("tool_config_path", None)
        self.tool_schemas = None
        if self.tool_config_path:
            try:
                from verl.tools.utils.tool_registry import initialize_tools_from_config

                tool_list = initialize_tools_from_config(self.tool_config_path)
                self.tool_schemas = [
                    tool.tool_schema.model_dump(exclude_unset=True, exclude_none=True) for tool in tool_list
                ]
            except Exception as e:
                logger.warning("Failed to initialize tools from %s: %s", self.tool_config_path, e)
                self.tool_schemas = None

        self.num_workers = config.get("filter_overlong_prompts_workers", max(1, os.cpu_count() // 4))
        self.num_workers = min(self.num_workers, os.cpu_count()) if self.num_workers is not None else None
        self.use_shm = config.get("use_shm", False)
        self.chat_template_func = config.get("chat_template_func", None)
        self.need_tools_kwargs = config.get("need_tools_kwargs", False)
        self.filter_prompts = config.get("filter_prompts", True)
        self.serialize_dataset = False
        self.return_multi_modal_inputs = config.get("return_multi_modal_inputs", True)
        self.shuffle = config.get("shuffle", False)
        self.seed = config.get("seed")
        
        neo4j_auth = (config.get("neo4j_user", "neo4j"), config.get("neo4j_password", None))
        driver: AsyncDriver = AsyncGraphDatabase.driver(config.get("neo4j_url", "bolt://localhost:7687"), auth=neo4j_auth)

        self.system_prompt = summarize_graph_for_prompt(
                driver=driver,
                database=config.get("neo4j_database", "neo4j"),
                label=config.get("neo4j_label", "biomedical"),
            )
        
        try:
            asyncio.run(driver.close())
        except RuntimeError as e:
            logger.warning("Neo4j AsyncDriver close() failed (ignored): %s", e)
        except Exception as e:
            logger.warning("Neo4j AsyncDriver close() unexpected error (ignored): %s", e)

        self._download()
        self._read_files_and_tokenize()
        

    def _read_files_and_tokenize(self):
        dataframes = []
        for file in self.data_files:
            if file.endswith(".parquet"):
                df = datasets.load_dataset("parquet", data_files=file)["train"]
            else:
                df = datasets.load_dataset("json", data_files=file)["train"]

            df = df.map(self.map_fn, remove_columns=df.column_names)
            dataframes.append(df)

        self.dataframe: datasets.Dataset = datasets.concatenate_datasets(dataframes)
        print(f"[GraphRLHFDataset] dataset len: {len(self.dataframe)}")

    def map_fn(self, row: dict):
        question = (row.get("question") or "").strip()
        answer = str(row.get("answer") or "").strip()
        difficulty = (row.get("difficulty") or "unknown").lower()

        difficulty_tag = ""
        if difficulty != "unknown":
            difficulty_tag = f"[DIFFICULTY: {difficulty.upper()}]\n"

        prompt_text = question

        clue_node_ids = row.get("clue_node_ids") or []
        if isinstance(clue_node_ids, str):
            clue_node_ids = [x.strip() for x in clue_node_ids.split(",") if x.strip()]
        elif isinstance(clue_node_ids, list):
            clue_node_ids = [str(x).strip() for x in clue_node_ids if str(x).strip()]
        else:
            clue_node_ids = []


        data = {
            "data_source": "graph_biomed",
            "prompt": [{"role":"system", "content": self.system_prompt},{"role": "user", "content": prompt_text}],
            "ability": "GRAPH",
            "reward_model": {"ground_truth": answer},
            "agent_name": "tool_agent",
            "extra_info": {"raw_question": question, "clue_node_ids": clue_node_ids},
        }
        return data


def hit_list(solution_str: str, needles: List[str]) -> List[str]:
    return [s for s in needles if s in solution_str]


def compute_graph_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict,
    **kwargs,
) -> dict:

    pred_answer = extract_answer_from_solution(solution_str, cmd="answer")
    if pred_answer == "":
        print(f'predict without answer format, ground_truth:{ground_truth}, content: 0')
        return {"score": float(0), "base_score": float(0), "clue_bonus": 0.0}
    
    raw_question = extra_info.get('raw_question', '')
    
    base_score, content = compute_avg_f1(pred_answer, ground_truth)
    score = base_score
    clue_node_ids = extra_info.get("clue_node_ids") or []
    
    clue_bonus = 0.0
    if len(clue_node_ids) > 0:
        hit_clues = hit_list(solution_str, clue_node_ids)
        clue_bonus = float(len(hit_clues)) / len(clue_node_ids) * 0.4
        clue_bonus = min(clue_bonus, 0.4)
    
    if len(clue_node_ids) > 0 and base_score < 0.4:
        score = min(base_score + clue_bonus,0.4)


    print(f'predict:{pred_answer}, ground_truth:{ground_truth}, content:{content}, base_score:{base_score:.3f}, clue_bonus:{clue_bonus:.3f}, final_score:{score:.3f}')

    return {
        "score": float(score),
        "base_score": float(base_score),
        "clue_bonus": float(clue_bonus)
    }


