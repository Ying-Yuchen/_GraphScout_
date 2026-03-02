import re
from typing import Optional
import os

from openai import OpenAI
import collections
import string

def _last_braced_command(string: str, cmd: str) -> Optional[str]:
    target = "\\" + cmd + "{"
    idx = string.rfind(target)
    if idx < 0:
        return None

    i = idx
    num_left_braces_open = 0
    right_brace_idx = None

    while i < len(string):
        ch = string[i]
        if ch == "{":
            num_left_braces_open += 1
        elif ch == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    return string[idx : right_brace_idx + 1] if right_brace_idx is not None else None


def _remove_braced_command(s: str, cmd: str) -> str:
    prefix = "\\" + cmd + "{"
    assert s.startswith(prefix), f"{cmd} block format error: {s}"
    assert s.endswith("}"), f"{cmd} block format error: {s}"
    return s[len(prefix) : -1]


def extract_answer_from_solution(solution_str: str, cmd: str = "answer") -> str:
    if not solution_str:
        return ""

    block = _last_braced_command(solution_str, cmd)
    if block is not None:
        try:
            answer = _remove_braced_command(block, cmd)
            return answer.strip()
        except AssertionError:
            pass
    m = re.findall(r"(?i)answer\s*[:：]\s*(.+)", solution_str)
    if m:
        return m[-1].strip()

    return ""


def make_judge_client(api_base: Optional[str] = None) -> OpenAI:
    api_key = os.getenv("JUDGE_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Please set JUDGE_API_KEY or OPENAI_API_KEY for LLM judge.")

    client = OpenAI(
        api_key=api_key,
        base_url=api_base or os.getenv("JUDGE_API_BASE", None),
    )
    return client

def judge_graph_answer_binary(
    raw_question: str,
    pred_answer: str,
    ground_truth: str,
    full_solution: str = "",
    model: Optional[str] = None,
    api_base: Optional[str] = None,
) -> int:
    client = make_judge_client(api_base=api_base)
    model_name = model

    system_prompt = (
        "You are a evaluator for biomedical graph reasoning answers.\n"
        "You will be given a ground-truth answer and a model's predicted answer.\n"
        "If the predicted answer is semantically matches "
        "the ground truth, output exactly the word 'True'.\n"
        "If it is not correct, output exactly the  word 'False'.\n"
        "Do not output anything else. No explanation, no spaces, no JSON.\n"
    )

    user_prompt = (
        "The question:\n"
        f"{raw_question}\n\n"
        "Ground truth answer:\n"
        f"{ground_truth}\n\n"
        "Model predicted answer:\n"
        f"{pred_answer}\n\n"
    )
    if full_solution:
        user_prompt += (
            "Optional: here is the model's full solution / reasoning for context:\n"
            f"{full_solution}\n\n"
        )

    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
        content = resp.choices[0].message.content.strip()

        c = content.strip().lower()
        if c == "true" or (ground_truth.strip().lower() == pred_answer.strip().lower()):
            return 1, 'true'
        elif c == "false" :
            return -1, content
        return -1, content
    except Exception:
        pass
    return (1, "none") if pred_answer.strip() == ground_truth.strip() else (-1, "none")


# --- F1 Score Calculation (SQuAD style) ---
def normalize_answer(s):
    def remove_articles(text):
        regex = re.compile(r'\b(a|an|the)\b', re.UNICODE)
        return re.sub(regex, ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def calculate_f1_token(prediction, ground_truth):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = collections.Counter(prediction_tokens) & collections.Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def compute_avg_f1(prediction, reference):
    f1_score = calculate_f1_token(prediction, reference)

    return (f1_score, f1_score) if f1_score else (0,0)
