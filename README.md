# GraphScout:  Empowering Large Language Models with Intrinsic Exploration Ability for Agentic Graph Reasoning

## Overview

GraphScout is a comprehensive framework for graph-based agent systems, combining advanced graph reasoning capabilities with reinforcement learning techniques. This repository contains two main components:

1. **GraphScout Core** (`graphscout/`) - The core graph reasoning and question generation system
2. **VERL Integration** (`verl/`) - Integration with the VERL (Versatile Reinforcement Learning) framework

This repository contains the core code implementation of GraphScout. The complete version will be released on GitHub after organization.

## Project Structure

```
graphscout_submit/
├── graphscout/                 # Core graph reasoning system
│   ├── quizzer_clue/          # Question generation and clue analysis
│   │   ├── utils/             # Utility functions for question generation
│   │   └── self_question_generator_asyn.py  # Main question generator
│   └── solver_tools/          # Graph solving tools and utilities
│       ├── graph_retriever_api.py  # Graph retrieval
│       ├── graphscout_tool.py    # Graph evolution tool
│       └── utils/                  # Utility functions
├── verl/                      # VERL framework integration
├── requirements_sglang.txt    # Project dependencies
└── .gitignore                # Git ignore configuration
```

## Key Components

### GraphScout Core (`graphscout/`)
- **Question Generation**: Automated generation of graph-based questions with varying difficulty levels
- **Clue Analysis**: Intelligent clue extraction and analysis for graph reasoning
- **Solver Tools**: Comprehensive toolkit for graph solving and retrieval operations

### VERL Integration (`verl/`)
Built upon the VERL framework, providing:
- **Reinforcement Learning Infrastructure**: PPO training, reward modeling, and policy optimization
- **Distributed Computing**: Ray-based distributed training and inference
- **Model Management**: Checkpoint handling, model loading, and weight conversion
- **Tool Integration**: Extensible tool system for various AI agents


## Dependencies

Key dependencies include:
- **PyTorch**: Deep learning framework
- **Ray**: Distributed computing framework
- **Transformers**: Hugging Face transformer models
- **SGLang**: Structured generation language framework
- **Neo4j**: Graph database (for graph operations)
- **FAISS**: Similarity search and clustering


## Acknowledgements

Special thanks to the [VERL framework](https://github.com/verl-project/verl) for their open-source contributions. The powerful infrastructure and toolchain provided by VERL greatly simplified our development work, making the implementation of the GraphScout project more efficient and reliable.


---

*Note: This is the core code portion of the GraphScout project. The complete version includes more features and optimizations and will be open-sourced after subsequent organization.*