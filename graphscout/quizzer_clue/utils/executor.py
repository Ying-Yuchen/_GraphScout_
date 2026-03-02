# graph_retool/generator/exploration/executor.py
from __future__ import annotations

import asyncio
import contextlib
import io
import re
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
        # I/O
        "print": print,
        "open": _blocked_open,

        # types / casts
        "int": int, "float": float, "str": str, "bool": bool,

        # containers
        "list": list, "dict": dict, "set": set, "tuple": tuple,

        # basics
        "len": len, "range": range, "enumerate": enumerate, "zip": zip,
        "sorted": sorted, "min": min, "max": max, "sum": sum, "abs": abs,
        "any": any, "all": all, "isinstance": isinstance,
        "reversed": reversed, "slice": slice,
        "globals": globals, "locals": locals,

        # exceptions
        "Exception": Exception, "ValueError": ValueError, "KeyError": KeyError, "TypeError": TypeError,

        # controlled import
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

class StatefulNeo4jExecutor:
    def __init__(
        self,
        *,
        neo4j_url: str,
        neo4j_auth: tuple[str, str],
        database: str = "neo4j",
        timeout_sec: int = 10,
        cypher_timeout_sec: int = 30,
        max_records: int = 200,
    ):
        self.driver: AsyncDriver = AsyncGraphDatabase.driver(neo4j_url, auth=neo4j_auth)
        self.database = database
        self.timeout_sec = timeout_sec
        self.cypher_timeout_sec = cypher_timeout_sec
        self.max_records = max_records

        self.locals: Dict[str, Any] = self._make_session_locals()

    async def aclose(self):
        await self.driver.close()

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
                    rows.append(record.data())  # record -> dict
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

    def _make_session_locals(self) -> Dict[str, Any]:
        env: Dict[str, Any] = {
            "__builtins__": _safe_builtins(),
            "STATE": {"anchors": {}, "sets": {}, "paths": {}, "notes": {}, "clue_node_ids": [],},
        }
        return env

    async def run(self, code: str) -> ExecResult:
        loop = asyncio.get_running_loop()

        def cypher(query: str, params: Optional[Dict[str, Any]] = None, limit: Optional[int] = None):
            fut = asyncio.run_coroutine_threadsafe(
                self.exec_query(query, params=params, limit=limit),
                loop,
            )
            return fut.result(timeout=self.cypher_timeout_sec + 5)

        self.locals["cypher"] = cypher

        def _run_sync() -> ExecResult:
            stdout = io.StringIO()
            try:
                with contextlib.redirect_stdout(stdout):
                    exec(code, self.locals)  # stateful locals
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
                return ExecResult(output=f"[ERROR] {res.error}\n" + (res.output or ""), error=res.error)
            return res
        except asyncio.TimeoutError:
            return ExecResult(output="[ERROR] Timeout: Code execution timed out", error="Timeout")
