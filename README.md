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
│       └── utils/              # MCP clients, prompts, utilities
├── verl/                      # VERL framework
├── requirements_sglang.txt
└── .gitignore
```

## Key Components

### GraphScout Core (`graphscout/`)
- **Question Generation**: Automated generation of graph-based questions
- **Clue Analysis**: Intelligent clue extraction for graph reasoning
- **Solver Tools**: Toolkit for graph solving and retrieval operations
- **MCP Integration**: Multi-Client Protocol for external tools

### VERL Integration (`verl/`)
- **Reinforcement Learning**: PPO training, reward modeling, policy optimization
- **Distributed Computing**: Ray-based distributed training
- **Model Management**: Checkpoint handling and model loading
- **Tool Integration**: Extensible tool system for AI agents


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

The core codebase for the Quizzer and Solver modules is fully included in this repository. We are currently refining and organizing the accompanying training and execution scripts, which will be released in the coming days. The documentation will be updated accordingly.


## Acknowledgements

Special thanks to the [VERL framework](https://github.com/verl-project/verl) for their open-source contributions. The powerful infrastructure and toolchain provided by VERL greatly simplified our development work, making the implementation of the GraphScout project more efficient and reliable.


---

*Note: This is the core code portion of the GraphScout project. The complete version includes more features and optimizations and will be open-sourced after subsequent organization.*
