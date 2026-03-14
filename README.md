# GraphScout:  Empowering Large Language Models with Intrinsic Exploration Ability for Agentic Graph Reasoning

## Overview

GraphScout is a comprehensive framework for graph-based agent systems, combining advanced graph reasoning capabilities with reinforcement learning techniques. This repository contains two main components:

1. **GraphScout Core** (`graphscout/`) - The core graph reasoning and question generation system
2. **VERL Integration** (`verl/`) - Integration with the VERL framework
3. **Data Processing** (`dataprocess/`) - Data processing and Neo4j graph database setup
4. **Datasets** (`datasets/`) - Biomedical and other domain-specific datasets

This repository contains the core code implementation of GraphScout. The complete version will be released on GitHub after organization.


## Project Structure

```
_GraphScout_/
├── dataprocess/               # Data processing pipeline (NEW)
│   ├── build_retriever_cache.py
│   ├── create_neo4j_indexes.py
│   ├── import_data.sh
│   ├── json_to_csv.py
│   └── neo4j_start.sh
├── datasets/                   # Domain-specific datasets
│   └── biomedical/
├── graphscout/                 # Core graph reasoning system
│   ├── quizzer_clue/          # Enhanced question generation
│   │   ├── utils/             # Utility modules
│   │   └── self_question_generator_asyn.py
│   └── solver_tools/          # Advanced solver toolkit
│       ├── graph_retriever_api.py
│       ├── graphscout_tool.py
│       └── utils/              
├── verl/                      # VERL framework
├── requirements_sglang.txt
└── .gitignore
```

## Key Components

### GraphScout Core (`graphscout/`)
- **Question Generation**: Automated generation of graph-based questions
- **Clue Analysis**: Intelligent clue extraction for graph reasoning
- **Solver Tools**: Toolkit for graph solving and retrieval operations



## Dependencies

Key dependencies include:
- **PyTorch**: Deep learning framework
- **Ray**: Distributed computing framework
- **Transformers**: Hugging Face transformer models
- **SGLang**: Structured generation language
- **Neo4j**: Graph database
- **FAISS**: Similarity search


# 🚀 Getting Started

This section guides you through setting up Neo4j, preparing the dataset, and building the graph database for GraphScout.

---

## 1️⃣ Setup Neo4j

GraphScout relies on a Neo4j graph database backend.

### Step 1: Pull the Neo4j Docker Image

```bash
docker pull neo4j:2025.11.2
```

### Step 2: Start the Neo4j Container

```bash
bash dataprocess/neo4j_start.sh
```

This script initializes and launches the Neo4j service with the required configuration.

After startup, you can access the Neo4j Browser at:

```
http://localhost:7474
```

Default credentials (if unchanged in the script):

* **Username**: `neo4j`
* **Password**: `peaceandlove`

---

## 2️⃣ Data Preparation and Graph Construction

Follow the steps below to construct the graph database from GRBench.

---

### Step 2.1 Download Dataset

Download `graph.json` from the GRBench repository:

🔗 [https://huggingface.co/datasets/PeterJinGo/GRBench](https://huggingface.co/datasets/PeterJinGo/GRBench)

Place the file in your target dataset directory, e.g.:

```
datasets/biomedical/graph.json
```

---

### Step 2.2 Convert JSON to CSV

Transform the raw graph data into Neo4j-compatible CSV format:

```bash
python dataprocess/json_to_csv.py --path datasets/biomedical
```

This step generates node and edge CSV files required for bulk import.

---

### Step 2.3 Import Data into Neo4j

Run the import script:

```bash
bash dataprocess/import_data.sh
```

This performs a bulk import into the Neo4j database.

---

### Step 2.4 Create Indexes (Recommended)

To accelerate graph queries, create database indexes:

```bash
python dataprocess/create_neo4j_indexes.py \
  --uri bolt://localhost:7687 \
  --user neo4j \
  --password peaceandlove \
  --db neo4j
```

---

### Step 2.5 Build Retriever Cache

To enable semantic graph retrieval, precompute embeddings:

```bash
python dataprocess/build_retriever_cache.py \
  --graph_json_path datasets/biomedical/graph.json \
  --graph_name biomedical \
  --embed_cache_dir embed_cache/biomedical \
  --embedding_model text-embedding-v4 \
  --api_key YOUR_API_KEY \
  --base_url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --request_batch_size 10 \
  --concurrency 5 \
  --async_embed
```

#### Key Parameters:

* `--embedding_model`: Embedding model used for node representations
* `--embed_cache_dir`: Directory to store embedding cache
* `--async_embed`: Enables asynchronous embedding generation
* `--concurrency`: Number of parallel embedding requests

> ⚠️ Replace `YOUR_API_KEY` with your valid API key.

---

## ✅ Setup Complete

Once all steps are completed:

* Neo4j is running
* The graph is imported
* Indexes are created
* Retriever cache is built

---

# 🔧 VERL Installation (Docker SGLang Version)

This project uses the [VERL](https://github.com/volcengine/verl) framework for distributed RL training. We recommend using the official Docker image with SGLang backend for optimal performance.

## Prerequisites

- **Docker** with NVIDIA Container Toolkit (`nvidia-docker2`)
- **NVIDIA GPU** with CUDA >= 12.8
- **Python** >= 3.10

## Step 1: Pull the Official SGLang Docker Image

```bash
# Pull the official verl SGLang image
# Check https://hub.docker.com/r/verlai/verl/tags for latest tags
docker pull verlai/verl:sgl055.latest

# Or pull the base SGLang image and build manually
docker pull lmsysorg/sglang:latest
```

Available pre-built images:
- `verlai/verl:sgl055.latest` - SGLang 0.5.5 based image
- `verlai/verl:vllm011.latest` - vLLM based image (alternative)

## Step 2: Create and Start the Container

```bash
# Create container with GPU support
docker create --runtime=nvidia --gpus all \
  --net=host \
  --shm-size="64g" \
  --cap-add=SYS_ADMIN \
  -v /mnt/nfs/kevin:/mnt/nfs/kevin\
  --name graphscout-verl \
  verlai/verl:sgl055.latest \
  sleep infinity

# Start the container
docker start graphscout-verl

# Enter the container
docker exec -it graphscout-verl bash
```

## Step 3: Install VERL (Inside Container)

If using the pre-built image, only verl itself needs to be installed:

```bash
cd /workspace/verl

# Install verl without dependencies (dependencies already in image)
pip3 install --no-deps -e .

# Or install with specific backends
pip3 install -e .[sglang]
```

## Step 4: Install GraphScout Dependencies (Inside Container)

```bash
# Install additional dependencies for GraphScout
pip install neo4j-python-driver py2neo faiss-cpu tqdm pandas \
    omegaconf hydra-core ray[default] transformers datasets \
    accelerate peft wandb tensorboard swanlab
```

---

# 🎬 Scripts Usage Guide

The `scripts/` directory contains utility scripts for data generation and training.

## Available Scripts

| Script | Purpose | Description |
|--------|---------|-------------|
| `generate_biomedical_clue.sh` | Data Generation | Generate biomedical domain Q&A pairs with clue analysis |
| `run_grpo_biomedical.sh` | Training | Run GRPO training on biomedical dataset |

---

## 1. Generate Biomedical Clue Data (`generate_biomedical_clue.sh`)

This script generates training data by exploring the Neo4j graph and creating question-answer pairs with clue analysis.

### Prerequisites

- Neo4j database is running and populated with biomedical data
- API key for LLM provider (DeepSeek, OpenAI, etc.)

### Configuration

Edit the script to configure the following variables:

```bash
# API Configuration
export GENERATE_API_KEY="sk-your-api-key"      # Your LLM API key
API_MODEL="deepseek-chat"                       # Model name
API_BASE="https://api.deepseek.com"            # API base URL

# Graph Configuration
GRAPH_JSON="datasets/biomedical/graph.json"    # Path to graph data

# Generation Parameters
TASKS_PER_ITER=2500                             # Number of questions to generate
DIFFICULTY="random"                             # Difficulty: simple/medium/hard/random
QUESTION_PATTERN="random"                       # Question pattern
ANSWER_PATTERN="random"                         # Answer pattern
MAX_CONCURRENT=15                               # Concurrent API requests
TIMEOUT_SEC=20                                  # Timeout per request
MAX_ROUND=10                                    # Max exploration rounds

# Neo4j Connection
NEO4J_URL="bolt://localhost:7687"
NEO4J_USER="neo4j"
NEO4J_PASSWORD="loveandpeace"
NEO4J_LABEL="biomedical"
```

### Usage

```bash
# Run the script
bash scripts/generate_biomedical_clue.sh
```

### Output

Generated data will be saved to:
- `data/biomedical/train_neo4j_clue.jsonl` - Training data with clues

---

## 2. Run GRPO Training (`run_grpo_biomedical.sh`)

This script launches GRPO (Group Relative Policy Optimization) training using the VERL framework with SGLang backend.

### Prerequisites

- VERL installed (see [VERL Installation](#-verl-installation-docker-sglang-version))
- Training data generated (see script 1)
- Base model downloaded (e.g., Qwen2.5-4B-Instruct)
- Neo4j database running
- At least 4 GPUs(> 40G) recommended

### Configuration

Edit the script to configure:

```bash
# Data Paths
TRAIN_FILE=data/biomedical/train_neo4j_clue.jsonl    # Training data
VAL_FILE=datasets/biomedical/data.json               # Validation data
MODEL_PATH=path/to/your/model                        # Base model path

# Tool Configuration
tool_config_path=configs/graph_tool_config_biomedical.yaml
tool_class_path=graphscout/solver_tools/graphscout_tool.py
graph_json_path=datasets/biomedical/graph.json

# Algorithm Settings (GRPO)
adv_estimator=grpo
use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=True
kl_loss_coef=0.0001

# Training Hyperparameters
max_prompt_length=4096
max_response_length=8192
actor_lr=1e-6
train_batch_size=16
ppo_mini_batch_size=8
n_resp_per_prompt=8          # Number of responses per prompt (G in GRPO)

# Distributed Training
n_gpus_per_node=4
nnodes=1
infer_tp=1                   # Tensor parallelism for inference
train_sp=1                   # Sequence parallelism for training

# Neo4j Configuration
neo4j_user=neo4j
neo4j_password=loveandpeace
neo4j_url=bolt://localhost:7687
neo4j_database=neo4j
neo4j_label=biomedical
```

### Usage

```bash
# Run training
bash scripts/run_grpo_biomedical.sh
```

### Key Parameters Explained

| Parameter | Description | Default |
|-----------|-------------|---------|
| `adv_estimator` | Advantage estimator algorithm (`grpo`, `gae`, `reinforce_plus_plus`) | `grpo` |
| `n_resp_per_prompt` | Number of responses sampled per prompt (G in GRPO) | `8` |
| `clip_ratio_low/high` | PPO clipping range | `0.2/0.28` |
| `kl_loss_coef` | KL divergence penalty coefficient | `0.0001` |
| `max_user_turns` | Maximum tool interaction turns | `20` |
| `rollout.name` | Rollout backend (`sglang`, `vllm`, `hf`) | `sglang` |
| `rollout.mode` | Rollout mode (`async`, `sync`) | `async` |

### Tool Configuration

The tools available to the agent are configured in `configs/graph_tool_config_biomedical.yaml`:

```yaml
tools:
  - class_name: "verl.tools.graphevolver_tool.CustomGraphTool"
    # Neo4j graph query tool
  - class_name: "verl.tools.graph_retriever_api.FaissRetrieverTool"
    # Semantic node retrieval tool
```

### Monitoring Training

Training logs and checkpoints are saved to:
- Checkpoints: `checkpoints/4b_biomedical/`
- Logs: `train_logs/4b_biomedical/`
- Validation outputs: `train_logs/4b_biomedical/validation/`

Supported loggers (configured via `trainer.logger`):
- `wandb` - Weights & Biases
- `swanlab` - SwanLab (default in script)
- `tensorboard` - TensorBoard


---

## Acknowledgements

Special thanks to the [VERL framework](https://github.com/verl-project/verl) for their open-source contributions. The powerful infrastructure and toolchain provided by VERL greatly simplified our development work, making the implementation of the GraphScout project more efficient and reliable.


---

*Note: This is the core code portion of the GraphScout project. The complete version includes more features and optimizations and will be open-sourced after subsequent organization.*
