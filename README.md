# CCER-SQL: Text-to-SQL with Semantic Retrieval & Agentic Refinement

A state-of-the-art Text-to-SQL system combining **semantic schema retrieval (CCER)** with a **self-refining LangGraph agent**, **multi-model ensemble**, and **self-consistency voting**.

## 🎯 Key Features

- **CCER Pipeline**: Corrective Conceptual Entity Retrieval for intelligent table selection
- **Dual-View Retrieval**: Combines structural (passage) and semantic (tag) similarity
- **Multi-Model Ensemble**: 3 LLMs (Kimi K2, GPT-OSS-120B, Llama 3.3) × 4 temperatures = 12 candidates
- **Self-Consistency Voting**: Picks SQL whose execution result appears most often (DAIL-SQL inspired)
- **Self-Correction Loop**: Automatic schema expansion and logic refinement
- **Oracle Supervision**: Up to 5 retries comparing predicted vs. gold results
- **Question-Aware Samples**: Sample rows selected based on question entities
- **Result Feedback**: Shows LLM its own query results during refinement

## 🏗️ Architecture

```mermaid
flowchart TB
    Q[User Question] --> CCER
    
    subgraph CCER[CCER Pipeline]
        R1[Dual-View Retrieval] --> R2[Cross-Encoder Rerank]
        R2 --> R3[FK Graph Expansion]
        R3 --> R4[Concept Coverage]
        R4 --> R5[LLM Table Selection]
    end
    
    CCER --> AGENT
    
    subgraph AGENT[LangGraph Agent]
        A1[Schema Linking] --> A2[SQL Generation x12]
        A2 --> A3[Execution Sandbox]
        A3 --> A4[Self-Consistency Vote]
        A4 --> A5{Success}
        A5 -->|No| A6[Refinement + Feedback]
        A6 --> A2
    end
    
    AGENT --> ORACLE
    
    subgraph ORACLE[Oracle Supervisor]
        O1[Execute Predicted] --> O2[Execute Gold]
        O2 --> O3{Match?}
        O3 -->|No| O4[Retry with Feedback]
        O4 --> AGENT
    end
    
    O3 -->|Yes| RESULT[Final SQL]
```

### Agent Workflow

```mermaid
stateDiagram-v2
    [*] --> schema_retrieval
    schema_retrieval --> schema_linking
    schema_linking --> sql_generation
    sql_generation --> execution
    execution --> ranking
    ranking --> [*]: Success
    ranking --> refinement: Failed
    refinement --> schema_retrieval: Need Tables
    refinement --> sql_generation: Logic Fix
```

## 📁 Project Structure

```plaintext
├── ccer_pipeline/           # Semantic retrieval pipeline
│   ├── embeddings.py        # Bi-encoder & cross-encoder models
│   ├── schema_indexer.py    # FAISS indexing & FK graphs
│   ├── retriever.py         # Dual-view table retrieval
│   ├── concept_extractor.py # CCER concept coverage
│   ├── schema_selector.py   # LLM table selection
│   ├── context_builder.py   # Schema formatting + question-aware samples
│   ├── graph_expander.py    # FK graph expansion
│   ├── llm_client.py        # LLM client utilities
│   ├── cache.py             # Schema caching
│   ├── evaluator.py         # Evaluation utilities
│   ├── config.py            # Pipeline configuration
│   └── optimizer.py         # Optuna hyperparameter tuning
│
├── sql_generation/          # LangGraph SQL agent
│   ├── state.py             # Agent state schema (SQLAgentState)
│   ├── graph.py             # LangGraph workflow definition
│   ├── config.py            # Model & generation settings
│   ├── client_pool.py       # API key rotation (GroqClientPool)
│   ├── sql_utils.py         # Post-processing utilities
│   └── nodes/               # Agent nodes
│       ├── schema_retrieval.py  # CCER integration
│       ├── schema_linking.py    # Entity extraction
│       ├── sql_generation.py    # 9-candidate multi-model ensemble
│       ├── execution.py         # SQL execution sandbox
│       ├── ranking.py           # Self-consistency voting
│       └── refinement.py        # Result feedback loop
│
├── run_sql_agent.py         # Single question testing
├── run_full_eval.py         # Full dataset evaluation with --limit
├── run_optimizer.py         # Hyperparameter optimization
├── run_pipeline.py          # Pipeline runner
├── visualize_dual_view.py   # Visualization tools
├── paper.tex                # Research paper (LaTeX)
├── documentation_v2.md      # Full technical documentation
└── README.md                # This file
```

## 🚀 Quick Start

### Installation

```bash
pip install langchain-groq sentence-transformers faiss-cpu optuna pandas networkx python-dotenv
```

### Environment Setup

Create a `.env` file with your Groq API keys:

```bash
GROQ_API_KEY_1=gsk_...
GROQ_API_KEY_2=gsk_...
GROQ_API_KEY_3=gsk_...
```

### Single Question

```bash
python run_sql_agent.py \
    --question "List all students with grade above 90" \
    --db_id "student_club" \
    --verbose
```

### Full Evaluation

```bash
# Run evaluation on BIRD dev set
python run_full_eval.py --limit 100  # Test first 100 questions

# Run specific questions only
python run_full_eval.py --questions 1,4,15,16,17

# Resume from checkpoint
python run_full_eval.py --resume
```

### Hyperparameter Optimization

```bash
python run_optimizer.py --trials 50 --sample 200
```

## 🔧 Models Used (Multi-Model Ensemble)

| Task | Model | Notes |
|------|-------|-------|
| Schema Embedding | `intfloat/multilingual-e5-base` | Dual-view retrieval |
| Reranking | `n24q02m/bge-reranker-v2-m3` | Cross-encoder (FP16) |
| Schema Linking | `openai/gpt-oss-120b` | Entity extraction |
| SQL Generation | `moonshotai/kimi-k2-instruct-0905` | Strong coding |
| SQL Generation | `openai/gpt-oss-120b` | OpenAI production |
| SQL Generation | `llama-3.3-70b-versatile` | Meta production |
| Verification | `openai/gpt-oss-120b` | Candidate ranking |
| Refinement | `moonshotai/kimi-k2-instruct-0905` | Error correction |

## 📊 Self-Consistency Voting

Inspired by DAIL-SQL and PET-SQL, we generate 12 candidates and vote:

```text
SQL Gen (12 candidates) → Execute ALL → Group by Result → Vote → Select Majority
                                              ↓
                                  "8/12 agree → 67% confidence"
```

## 📈 Evaluation Results

| Metric | Value |
|--------|-------|
| Accuracy (100 questions) | **60%** |
| First-attempt success | 44% |
| Fixed via Oracle retries | 16% |

## 📖 Documentation

For full technical documentation including architecture diagrams, see [documentation_v2.md](documentation_v2.md).

## 📜 License

MIT License
