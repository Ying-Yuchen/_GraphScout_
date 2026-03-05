#!/bin/bash
set -x


export GENERATE_API_KEY="sk-loveandpeace" #deepseek

GRAPH_JSON="datasets/biomedical/graph.json"

TASKS_PER_ITER=2500
# Difficulty used for this run (you can also mix per iteration)
DIFFICULTY="random"
QUESTION_PATTERN="random"
ANSWER_PATTERN="random"
MAX_CONCURRENT=15
TIMEOUT_SEC=20
MAX_ROUND=10

API_MODEL="deepseek-chat"
API_BASE="https://api.deepseek.com" #deepseek

CURRENT_MODEL="$BASE_MODEL"

mkdir -p data/biomedical

OUT_JSONL="data/biomedical/train_neo4j_clue.jsonl"

python3 -m graphscout.quizzer_clue.self_question_generator_asyn \
    --neo4j-url bolt://localhost:7687  \
    --neo4j-user neo4j \
    --neo4j-password 'loveandpeace' \
    --neo4j-label biomedical \
      --output-jsonl "$OUT_JSONL" \
      --num-tasks $TASKS_PER_ITER \
      --difficulty "$DIFFICULTY" \
      --question-pattern "$QUESTION_PATTERN" \
      --answer-pattern "$ANSWER_PATTERN" \
      --model "$API_MODEL" \
      --api-base "$API_BASE" \
      --max-concurrent "$MAX_CONCURRENT" \
      --timeout-sec "$TIMEOUT_SEC" \
      --max-rounds $MAX_ROUND
