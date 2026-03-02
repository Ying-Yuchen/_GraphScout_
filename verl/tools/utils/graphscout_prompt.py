import os
import re
import io
import json
import argparse
import contextlib
from typing import List, Dict, Any
import random
from tqdm import tqdm
import networkx as nx
import json
import random
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Tuple
from verl.tools.utils.prompts.prompt_example import BIO_PROMPT, SYSTEM_PROMPT_MULTI_TURN_CODE, CODE_PROMPT
from verl.tools.utils.prompts.types import NODE_TEXT_KEYS, EDGE_TEXT_KEYS


# ---------- 1. Neo4j graph summary for prompt ----------
from neo4j import AsyncGraphDatabase, AsyncDriver
from typing import Any, Optional

def summarize_graph_for_prompt(
    driver: AsyncDriver,
    *,
    database: str,
    label: str = "biomedical",
) -> str:
    lines: List[str] = []
    lines.append(f"You are given a {label} heterogeneous knowledge graph stored in Neo4j.")
    lines.append("")
    lines.append("## Graph object")
    lines.append(f"- Backend: Neo4j (Cypher)")
    lines.append(f"- Label scope: :{label}")
    lines.append("")
    lines.append("## Node properties (assumed commonly available)")
    lines.append("- All nodes share common properties, such as id and node_type.")
    lines.append(f"- The dataset has these node_types: {str(list(NODE_TEXT_KEYS[label].keys()))}.")
    lines.append(f"- Additionally, each node_type has its own set of type-specific properties: {str(NODE_TEXT_KEYS[label])}.")
    lines.append("## Relationship TYPE convention")
    lines.append(f"- There are several types of edges (relationship TYPE) in this graph: {str(list(EDGE_TEXT_KEYS[label].keys()))}.")
    lines.append("")
    lines.append("## How to query in code")
    lines.append("- Use `cypher(query, params=None, limit=None)` which returns `List[Dict]` rows.")
    lines.append(CODE_PROMPT.replace("__NODE_LABEL__", label).replace("__NODE_PROPERTIES__", str(NODE_TEXT_KEYS[label])).replace("__REL_TYPES__", str(list(EDGE_TEXT_KEYS[label].keys()))))
    lines.append(SYSTEM_PROMPT_MULTI_TURN_CODE.replace("__NODE_LABEL__", label))
    lines.append(
    r"Output rule: The very last line of your response must be exactly in the form \answer{FINAL_ANSWER}. Do not include any extra text on that last line. "
    "IMPORTANT: The `answer` field must contain ONLY the final answer itself (no explanation, no prefixes, no extra text), to ensure correct F1 evaluation."
    "Do not use node IDs (e.g., DB0718 or DOID:6366) as the final answer. Always output the real entity names or features instead. When answering **boolean-type questions**, please use True or False instead of Yes or No. Think first before every tool call. If possible, break the task into multiple steps: after each tool call, print the relevant intermediate variables/results, then use those results to decide your next reasoning step and what to execute next."
    )
    return "\n".join(lines)
