# graph_retool/generator/exploration/runner.py
from __future__ import annotations

from typing import Any, Dict, List
import json
from openai import AsyncOpenAI
import re
import random
from .codeblock import extract_first_code_block
from .executor import StatefulNeo4jExecutor
from .prompts import (
    SYSTEM_PROMPT_MULTI_TURN_CODE,
    DIFFICULTY_TO_EXPLORATION_GUIDANCE,
    PATTERN_TO_EXPLORATION_GUIDANCE,
    ANSWER_TYPE_GUIDANCE,
    PATTERN_SUMMERY_PROMPT,
    EXPLORATION_GUIDANCE_SIMPLE,
    KGQA_ORIENTATION_PROMPT,
    ENTITY_ANSWER_PROMPT,
    BOOLEAN_ANSWER_PROMPT
)
from .types import NODE_TEXT_KEYS, EDGE_TEXT_KEYS



# ---------- Parse <TASKS> output ----------

def parse_task_text(task_text: str, exp_log: str | None = None) -> Dict[str, str] | None:
    m = re.search(r"<TASKS>(.*?)</TASKS>", task_text, flags=re.DOTALL | re.IGNORECASE)
    if not m:
        return None
    body = m.group(1)

    q_match = re.search(r"question:\s*(.*)", body)
    r_match = re.search(r"reasoning_sketch:\s*(.*)", body)
    a_match = re.search(r"answer:\s*(.*)", body)

    c_match = re.search(
        r"clue_node_ids:\s*(\[[^\]]*\])",
        body,
        flags=re.MULTILINE
    )

    clue_node_ids = []
    if c_match:
        try:
            clue_node_ids = json.loads(c_match.group(1))
        except Exception:
            clue_node_ids = []

    if not q_match or not r_match or not a_match:
        return None

    out = {
        "question": q_match.group(1).strip(),
        "reasoning_sketch": r_match.group(1).strip(),
        "answer": a_match.group(1).strip(),
        "clue_node_ids": clue_node_ids,
    }
    if exp_log is not None:
        out["exp_log"] = exp_log
    return out

def get_exploration_logs(history:List[Dict[str, str]]):
    exploration_log_parts: List[str] = []
    for h in history:
        rid = h["round"]
        exploration_log_parts.append(f"### Round {rid} - assistant thoughts and code\n")
        exploration_log_parts.append(h["assistant_content"])
        exploration_log_parts.append(f"\n### Round {rid} - code execution output\n")
        exploration_log_parts.append(h.get("interpreter_output", ""))
        exploration_log_parts.append("\n\n")

    exploration_log = "\n".join(exploration_log_parts)
    return exploration_log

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

async def multi_turn_exploration(
    client: AsyncOpenAI,
    executor: StatefulNeo4jExecutor,
    graph_summary: str,
    *,
    max_rounds: int,
    difficulty: str,
    question_pattern: str,
    answer_pattern: str,
    anchor_text: str,
    model: str,
    node_label: str,
    code_example: str,
) :
    
    difficulty_normalized = difficulty.lower().strip()
    difficulty_exploration_guidance = DIFFICULTY_TO_EXPLORATION_GUIDANCE.get(
        difficulty_normalized, EXPLORATION_GUIDANCE_SIMPLE
    )
    pattern_exploration_guidance = PATTERN_TO_EXPLORATION_GUIDANCE.get(
        question_pattern, KGQA_ORIENTATION_PROMPT
    )
    pattern_exploration_guidance = PATTERN_SUMMERY_PROMPT + pattern_exploration_guidance
    if question_pattern == "Hybrid":
        pattern_1 = random.choice([ "<s,,>", "<s,p,*>", "<s,*,o>", "<s,p,o>"])
        pattern_2 = random.choice([ "<s,,>", "<s,p,*>", "<s,*,o>", "<s,p,o>"])
        pattern_1_guidance = PATTERN_TO_EXPLORATION_GUIDANCE.get(pattern_1)
        pattern_2_guidance = PATTERN_TO_EXPLORATION_GUIDANCE.get(pattern_2)
        pattern_exploration_guidance = pattern_exploration_guidance + "\n" + pattern_1_guidance + "\n" + pattern_2_guidance
    answer_pattern_guidance = ANSWER_TYPE_GUIDANCE.get(
        answer_pattern, ENTITY_ANSWER_PROMPT
       )
    if question_pattern == "<s,p,o>":
        answer_pattern_guidance = BOOLEAN_ANSWER_PROMPT
    
    messages: List[Dict[str, Any]] = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT_MULTI_TURN_CODE.replace("__NODE_LABEL__", node_label).replace("__NODE_PROPERTIES__", str(NODE_TEXT_KEYS[node_label])).replace("__REL_TYPES__", str(list(EDGE_TEXT_KEYS[node_label].keys()))) + "\n\n" + code_example + "\n\n" + difficulty_exploration_guidance + "\n\n" + pattern_exploration_guidance + "\n\n" + answer_pattern_guidance,
        },
        {
            "role": "user",
            "content": (
                f"Each node type has its own set of type-specific properties: {str(NODE_TEXT_KEYS[node_label])}."
                f"The types of edges (relationship TYPE) in this graph: {str(list(EDGE_TEXT_KEYS[node_label].keys()))}."
                f"you are allowed explore no more than {max_rounds-1} rounds and then generate question."
                f"Please start Round 1 of exploration.\n {anchor_text} \n"
                "First, in English, briefly explain your plan for this round.\n"
                "Then provide exactly ONE <code>...</code> block containing Python code.\n"
            ),
        },
    ]

    history: List[Dict[str, str]] = []
    for round_id in range(1, max_rounds + 1):
        assistant_content = await call_qwen_chat(client, messages, model=model, temperature=1.0)
        messages.append({"role": "assistant", "content": assistant_content})
        parsed_question = parse_task_text(assistant_content)
        if parsed_question != None:
            exploration_logs = get_exploration_logs(history=history)
            parsed_log = parse_task_text(assistant_content, exp_log=exploration_logs)
            return parsed_question, parsed_log


        code = extract_first_code_block(assistant_content)

        if code:
            res = await executor.run(code)
            interpreter_output = res.output
        else:
            interpreter_output = ''

        if len(interpreter_output) > 1500:
            interpreter_output = interpreter_output[:1500]
            interpreter_output = interpreter_output + "\n\n......[truncated](too long to display, cant display all information you need)"

        history.append(
            {
                "round": str(round_id),
                "assistant_content": assistant_content,
                "code": code,
                "interpreter_output": interpreter_output,
            }
        )

        if round_id < max_rounds:
            user_msg = (
                f"Here is the execution result of your code in Round {round_id}:\n"
                "<interpreter>\n"
                f"{interpreter_output}\n"
                "</interpreter>\n\n"
                "Please continue exploring based on ALL information so far.\n"
                "Remember: variables persist; you can reuse STATE to get what you stored.\n"
                "If you still need more information, provide another <code> block.\n"
                "If you already have enough information, you should early stop exploration and write the question using the correct format.\n"
                "IMPORTANT: The `answer` field must contain ONLY the final answer itself (no explanation, no prefixes, no extra text), to ensure correct F1 evaluation."
                "The format is:"
                """
                  <TASKS>
                    [TASK]
                    question: ...
                    reasoning_sketch: ...
                    answer: ...
                    clue_node_ids: ["NODE_ID_1", "NODE_ID_2", "..."]
                    </TASKS>
                """
            )
        else:
            user_msg = (
                f"Here is the execution result of your code in Round {round_id}:\n"
                "<interpreter>\n"
                f"{interpreter_output}\n"
                "</interpreter>\n\n"
                "The multi-round exploration phase ends here. Do NOT output any new <code> blocks. You should stop exploration and write the question using the correct format.\n"
                "IMPORTANT: The `answer` field must contain ONLY the final answer itself (no explanation, no prefixes, no extra text), to ensure correct F1 evaluation."
                "The format is:"
                """
                  <TASKS>
                    [TASK]
                    question: ...
                    reasoning_sketch: ...
                    answer: ...
                    clue_node_ids: ["NODE_ID_1", "NODE_ID_2", "..."]
                    </TASKS>
                """
            )

        messages.append({"role": "user", "content": user_msg})

    return None, None
