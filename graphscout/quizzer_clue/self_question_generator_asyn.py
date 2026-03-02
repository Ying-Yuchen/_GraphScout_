# graph_retool/generator/self_question_generator.py

from __future__ import annotations

import os
import re
import json
import argparse
import random
import asyncio
from typing import Any, Dict, List, Tuple, Optional
import logging

from tqdm import tqdm
from openai import AsyncOpenAI
from neo4j import AsyncGraphDatabase, AsyncDriver

# --- exploration modules (Neo4j version) ---
from .utils.executor import StatefulNeo4jExecutor
from .utils.runner import multi_turn_exploration
from .utils.prompts import EXAMPLE_PROMPT
from .utils.types import NODE_TEXT_KEYS

logger = logging.getLogger(__name__)


# ---------- 0. Qwen client wrapper ----------

def make_llm_client(api_base: str | None = None) -> AsyncOpenAI:
    api_key = os.getenv("GENERATE_API_KEY")
    if not api_key:
        raise RuntimeError("Please set environment variable GENERATE_API_KEY first.")
    return AsyncOpenAI(
        api_key=api_key,
        base_url=api_base,
    )


async def call_qwen_chat(
    client: AsyncOpenAI,
    messages: List[Dict[str, Any]],
    model: str,
    temperature: float = 0.7,
) -> str:
    resp = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    return resp.choices[0].message.content



async def sample_anchor_node_with_neighbor(
    driver: AsyncDriver,
    *,
    database: str,
    label: str = "biomedical",
) -> Optional[Dict[str, Any]]:
    """
    Randomly sample a node that has at least one neighbor within the same label scope.
    Returns dict with id/name/node_type and degree (within :label).
    """
    async with driver.session(database=database) as session:
        async def _work(tx):
            all_types = list(NODE_TEXT_KEYS[label].keys())
            type_clause = random.choice(all_types) if all_types else ""
            print(f"label: {label}, type_clause: {type_clause}")
            q = f"""
            MATCH (n:{label})
            WHERE n.node_type = $node_type
            WITH n
            ORDER BY rand()
            LIMIT 1
            MATCH (n)-[]->(m:{label})
            RETURN
            n.id AS id,
            n.node_type AS node_type,
            properties(n) AS n_props,
            count(DISTINCT m) AS degree
            """
            res = await tx.run(q, node_type=type_clause)
            rec = await res.single()
            return rec.data() if rec else None
        
        return await session.execute_read(_work)

async def get_anchor_edge_types(
    driver: AsyncDriver,
    *,
    database: str,
    anchor_id: str,
    label: str = "biomedical",
    topk: int = 30,
) -> List[Dict[str, Any]]:
    """
    Return list of {rel_type, cnt} for 1-hop edges around anchor (within :label scope).
    """
    async with driver.session(database=database) as session:
        async def _work(tx):
            q = f"""
            MATCH (n:{label} {{id: $anchor_id}})-[r]->(:{label})
            RETURN type(r) AS rel_type, count(*) AS cnt
            ORDER BY cnt DESC, rel_type ASC
            LIMIT $topk
            """
            res = await tx.run(q, anchor_id=anchor_id, topk=int(topk))
            rows = []
            async for rec in res:
                rows.append(rec.data())
            return rows

        return await session.execute_read(_work)




# ---------- 3. Parse <TASKS> output ----------

def parse_task_text(task_text: str, exp_log: str | None = None) -> Dict[str, str] | None:
    m = re.search(r"<TASKS>(.*?)</TASKS>", task_text, flags=re.DOTALL | re.IGNORECASE)
    if not m:
        return None
    body = m.group(1)

    q_match = re.search(r"question:\s*(.*)", body)
    r_match = re.search(r"reasoning_sketch:\s*(.*)", body)
    a_match = re.search(r"answer:\s*(.*)", body)

    if not q_match or not r_match or not a_match:
        return None

    out = {
        "question": q_match.group(1).strip(),
        "reasoning_sketch": r_match.group(1).strip(),
        "answer": a_match.group(1).strip(),
    }
    if exp_log is not None:
        out["exp_log"] = exp_log
    return out


# ---------- 4. Single sample generation ----------

async def generate_single_task(
    task_id: int,
    client: AsyncOpenAI,
    driver: AsyncDriver,
    graph_summary: str,
    base_difficulty: str,
    base_question_pattern: str,
    base_answer_pattern: str,
    model: str,
    max_rounds: int,
    timeout_sec: int,
    *,
    database: str,
    neo4j_url: str,
    neo4j_auth: tuple[str, str],
    neo4j_label: str,
) -> Tuple[Dict[str, str] | None, Dict[str, str] | None]:
    """
    Generate ONE QA sample:
    - create per-task executor (per-task STATE)
    - exploration -> task generation
    """

    if base_difficulty == "random":
        difficulty = random.choice(["simple", "medium", "hard"])
    else:
        difficulty = base_difficulty
    if base_answer_pattern == "random":
        answer_pattern = random.choice(["entity", "number", "set"])
    else:
        answer_pattern = base_answer_pattern
    if base_question_pattern == "random":
        question_pattern = random.choice([ "<s,,>", "<s,p,*>", "<s,*,o>", "<s,p,o>", "Hybrid"])
    else:
        question_pattern = base_question_pattern

    if question_pattern == "<s,p,o>":
        answer_pattern = "bool"
    round_choice = max_rounds


    executor = StatefulNeo4jExecutor(
        neo4j_url=neo4j_url,
        neo4j_auth=neo4j_auth,
        database=database,
        timeout_sec=timeout_sec,
        cypher_timeout_sec=30,
        max_records=200,
    )
    print(task_id)

    # 获取anchor节点
    anchor = await sample_anchor_node_with_neighbor(
        driver,
        database=database,
        label=neo4j_label,  # 或 args.neo4j_label 传进来
    )

    if anchor:
        edge_types = await get_anchor_edge_types( 
            driver,
            database=database,
            label=neo4j_label,         # 或 args.neo4j_label
            anchor_id=anchor["id"],
            topk=10,
        )

        edge_type_str = ", ".join([f"{x['rel_type']}({x['cnt']})" for x in edge_types]) if edge_types else "(none)"

        props = dict(anchor["n_props"])
        props.pop("id", None)
        props.pop("node_type", None)
        anchor_props_str = "\n".join([f"  - {k}: {v[:512]}" for k, v in props.items()])

        anchor_text = (
            f"- node_type: {anchor.get('node_type')}\n"
            f"- id: {anchor.get('id')}\n"
            f"- degree: {anchor.get('degree')}\n"
            f"- 1-hop edge types around anchor: {edge_type_str}\n"
            f"- anchor properties:\n{anchor_props_str}\n"
            "Start exploration from this node: first inspect neighbors grouped by rel_type, then expand 1-2 hops."
        )
        print(anchor_text)
    else:
        anchor_text = ""    

    try:
        parsed_question, parsed_log = await multi_turn_exploration(
            client=client,
            executor=executor,
            graph_summary=graph_summary,
            max_rounds=round_choice,
            difficulty=difficulty,
            question_pattern=question_pattern,
            answer_pattern=answer_pattern,
            anchor_text=anchor_text,
            model=model,
            node_label=neo4j_label,
            code_example=EXAMPLE_PROMPT.replace("__NODE_LABEL__", neo4j_label),
        )
        if not parsed_question:
            return None, None

        parsed_question["difficulty"] = difficulty
        parsed_question["question_pattern"] = question_pattern
        parsed_question["answer_pattern"] = answer_pattern
        parsed_log["difficulty"] = difficulty
        parsed_log["question_pattern"] = question_pattern
        parsed_log["answer_pattern"] = answer_pattern
        return parsed_question, parsed_log
    finally:
        await executor.aclose()


# ---------- 5. Main async loop ----------

async def async_main(args: argparse.Namespace) -> None:
    client = make_llm_client(api_base=args.api_base)

    neo4j_auth = (args.neo4j_user, args.neo4j_password)
    driver: AsyncDriver = AsyncGraphDatabase.driver(args.neo4j_url, auth=neo4j_auth)

    try:
        graph_summary = ""
        out_path = args.output_jsonl
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        out_path_log = "exp_logs" + args.output_jsonl
        os.makedirs(os.path.dirname(out_path_log), exist_ok=True)

        sem = asyncio.Semaphore(args.max_concurrent)

        async def _wrapped_task(task_id: int):
            async with sem:
                try:
                    return await generate_single_task(
                        task_id=task_id,
                        client=client,
                        driver=driver,
                        graph_summary=graph_summary,
                        base_difficulty=args.difficulty,
                        base_question_pattern=args.question_pattern,
                        base_answer_pattern=args.answer_pattern,
                        model=args.model,
                        max_rounds=args.max_rounds,
                        timeout_sec=args.timeout_sec,
                        database=args.neo4j_database,
                        neo4j_url=args.neo4j_url,
                        neo4j_auth=neo4j_auth,
                        neo4j_label=args.neo4j_label,
                    )
                except Exception:
                    return None, None

        tasks = [asyncio.create_task(_wrapped_task(i)) for i in range(args.num_tasks)]

        with open(out_path, "a", encoding="utf-8") as f_out, open(out_path_log, "a", encoding="utf-8") as f_log_out:
            pbar = tqdm(total=len(tasks), desc="Generating tasks", unit="task")
            ok_cnt = 0
            fail_cnt = 0

            for fut in asyncio.as_completed(tasks):
                sample, sample_log = await fut

                if not sample or not sample_log:
                    fail_cnt += 1
                else:
                    f_out.write(json.dumps(sample, ensure_ascii=False) + "\n")
                    f_out.flush()

                    f_log_out.write(json.dumps(sample_log, ensure_ascii=False) + "\n")
                    f_log_out.flush()

                    ok_cnt += 1

                pbar.update(1)
                pbar.set_postfix(ok=ok_cnt, fail=fail_cnt)

            pbar.close()
    finally:
        await driver.close()


# ---------- 6. CLI ----------

def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--output-jsonl", type=str, required=True, help="Where to append generated tasks in JSONL.")
    parser.add_argument("--num-tasks", type=int, default=10)
    parser.add_argument("--difficulty", type=str, default="random",
                        choices=["simple", "medium", "hard", "random"])
    parser.add_argument("--question-pattern", type=str, default="random",
                        choices=["<s,,>", "<s,p,*>", "<s,*,o>", "<s,p,o>", "Hybrid", "random"])
    parser.add_argument("--answer-pattern", type=str, default="random",
                        choices=["entity", "bool", "number", "set", "random"])
    parser.add_argument("--model", type=str, default="qwen-plus")
    parser.add_argument("--api-base", type=str, default=None)

    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--max-concurrent", type=int, default=4)
    parser.add_argument("--timeout-sec", type=int, default=6)

    # --- Neo4j config ---
    parser.add_argument("--neo4j-url", type=str, required=True, help="e.g. bolt://localhost:7687")
    parser.add_argument("--neo4j-user", type=str, required=True)
    parser.add_argument("--neo4j-password", type=str, required=True)
    parser.add_argument("--neo4j-database", type=str, default="neo4j")
    parser.add_argument("--neo4j-label", type=str, default="biomedical", help="Common label for all nodes, e.g. biomedical")

    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
