# GraphScout: Graph-Based Intelligent Question Answering System Core Components

## Introduction

Knowledge graphs provide structured and reliable information for many real-world applications, motivating increasing interest in combining large language models (LLMs) with graph-based retrieval to improve factual grounding. Recent Graph-based Retrieval Augmented Generation (GraphRAG) methods therefore introduce iterative interaction between LLMs and knowledge graphs to enhance reasoning capability. However, existing approaches typically depend on manually designed guidance and interact with knowledge graphs through a limited set of predefined tools, which substantially constrains graph exploration. To address these limitations, we propose GraphScout, a training-centric agentic graph reasoning framework equipped with more flexible graph exploration tools. GraphScout enables models to autonomously interact with knowledge graphs to synthesize structured training data which are then used to post-train LLMs, thereby internalizing agentic graph reasoning ability without laborious manual annotation or task curation. Extensive experiments across five knowledge-graph domains show that a small LLM (e.g., Qwen3-4B) augmented with GraphScout outperforms baseline methods built on leading LLMs (e.g., Qwen-Max) by an average of 16.7% while requiring significantly fewer inference tokens. Moreover, GraphScout exhibits robust cross-domain transfer performance. This repository contains the core code implementation of GraphScout. The complete version will be released on GitHub after organization.

This repository contains the core code implementation of GraphScout. The complete version will be released on GitHub after organization.

## Core Features

### 1. Intelligent Question Generator (`quizzer_clue`)
- **Automatic QA Pair Generation**: Supports multiple difficulty levels (simple, medium, hard) and question patterns
- **Multi-Round Exploration Mechanism**: Graph exploration through code execution environment, simulating human thinking process
- **Anchor Node Sampling**: Intelligent selection of starting nodes for graph traversal

### 2. Graph Solving Tools (`solver_tools`)
- **Custom Graph Database Tools**: Support for Neo4j graph database operations
- **Semantic Retriever**: FAISS-based node similarity retrieval
- **Code Execution Environment**: Secure Python code execution environment
- **Scoring System**: Multi-dimensional evaluation based on F1 score and clue hit rate

## Technical Architecture

### Main Components

```
graphscout/
├── quizzer_clue/           # Question generation module
│   ├── self_question_generator_asyn.py  # Asynchronous question generator
│   └── utils/              # Utility functions
│       ├── codeblock.py    # Code block parsing
│       ├── executor.py     # Neo4j executor
│       ├── runner.py       # Multi-round exploration executor
│       └── types.py        # Type definitions
└── solver_tools/           # Solving tools module
    ├── graph_retriever_api.py  # Graph retrieval API
    ├── graphscout_tool.py    # Graph evolution tool
    └── utils/                  # Utility functions
```

### Key Technical Features

- **Asynchronous Processing**: High-concurrency processing capability based on asyncio
- **Secure Sandbox**: Restricted code execution environment to prevent malicious operations
- **Multi-Graph Support**: Support for knowledge graphs in multiple domains including biomedicine, legal, and e-commerce
- **Flexible Configuration**: Configurable difficulty, patterns, and scoring strategies



## Acknowledgements

Special thanks to the [VERL framework](https://github.com/verl-project/verl) for their open-source contributions. The powerful infrastructure and toolchain provided by VERL greatly simplified our development work, making the implementation of the GraphScout project more efficient and reliable.


---
*Note: This is the core code portion of the GraphScout project. The complete version includes more features and optimizations and will be open-sourced after subsequent organization.*