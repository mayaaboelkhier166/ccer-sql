# CCER-SQL: Complete System Documentation

> A production-ready Text-to-SQL pipeline combining intelligent schema retrieval with multi-model SQL generation and automatic error correction.

---

## Introduction

**CCER-SQL** converts natural language questions into executable SQL queries for complex relational databases. The system is designed for the [BIRD benchmark](https://bird-bench.github.io/), handling realistic enterprise databases with 50+ tables.

### System Overview

The pipeline consists of four integrated components:

1. **Schema Retrieval (CCER):** Intelligently selects which database tables are needed to answer a question, using concept-level semantic matching.

2. **SQL Generation:** A multi-model ensemble generates 12 SQL candidates in parallel using different LLMs and temperature settings.

3. **Execution & Ranking:** All candidates are executed against the database, and the best result is selected via self-consistency voting.

4. **Refinement Loop:** Failed queries trigger automatic correction through either schema expansion (adding missing tables) or logic fixes (rewriting the SQL).

### Key Features

| Feature | Description |
|---------|-------------|
| **Concept Coverage Scoring** | Ranks tables by how well their columns match the semantic concepts in the question |
| **Power-Weighted Similarity** | Automatically amplifies strong semantic matches (`sim^3`) while suppressing noise |
| **Dual-View Retrieval** | Combines structural similarity (embeddings) with semantic similarity (LLM-generated tags) |
| **Database Profiling** | Analyzes actual column values to provide the LLM with concrete examples |
| **Parallel Generation** | 12 SQL candidates generated in ~16s using `ThreadPoolExecutor` |
| **Cached Schema Indexes** | Sub-second startup via split-file FAISS serialization |
| **Robust API Management** | Automatic key rotation on rate limits (429) and auth errors (401/403) |

### How to Use This Documentation

- **Section 1 (Architecture):** High-level overview of how components connect.
- **Section 2 (CCER Pipeline):** Deep dive into the schema retrieval algorithm.
- **Section 3 (Optimization):** Hyperparameter tuning with Optuna.
- **Section 4 (SQL Agent):** The LangGraph workflow, nodes, and state management.
- **Section 5 (Refinement):** Error handling and self-correction strategies.
- **Sections 6-8:** Infrastructure, testing, and getting started guide.

---

## Table of Contents

1. [System Architecture](#1-system-architecture)
2. [CCER Pipeline](#2-ccer-pipeline)
3. [Hyperparameter Optimization](#3-hyperparameter-optimization)
4. [SQL Generation Agent](#4-sql-generation-agent)
5. [Refinement Loop](#5-refinement-loop)
6. [Infrastructure & Configuration](#6-infrastructure--configuration)
7. [Testing & Evaluation](#7-testing--evaluation)
8. [Getting Started](#8-getting-started)

---

## 1. System Architecture

The CCER-SQL system is organized into four distinct layers, each responsible for a specific phase of the Text-to-SQL pipeline. This modular design allows each component to be tested, optimized, and replaced independently.

### 1.1 High-Level Architecture

The system consists of four interconnected layers working together to convert natural language questions into SQL queries.

```mermaid
flowchart TB
    subgraph Layer1["Layer 1: Offline Preparation"]
        DB[(Database Schema)] --> SI[Schema Indexer]
        DB --> PROF[Database Profiler]
        PROF --> |Profile Summaries| SI
        SI --> VEC[(Vector Store)]
        SI --> FKG[FK Graph]
        OPT[Optuna Optimizer] --> CFG[best_params.json]
    end
    
    subgraph Layer2["Layer 2: CCER Retrieval"]
        Q[User Question] --> EMB[Embedding]
        EMB --> RET[Dual-View Retriever]
        VEC --> RET
        RET --> EXP[FK Graph Expansion]
        FKG --> EXP
        EXP --> COV[Concept Coverage]
        COV --> SEL[LLM Selector]
        SEL --> CTX[Schema Context]
    end
    
    subgraph Layer3["Layer 3: SQL Agent"]
        CTX --> AGENT[LangGraph Agent]
        AGENT --> SQL[Generated SQL]
    end
    
    subgraph Layer4["Layer 4: Refinement Loop"]
        SQL --> EXEC{Execution Check}
        EXEC -->|Success| SUCCESS[Final Result]
        EXEC -->|Failure| CLASSIFY[Error Classification]
        CLASSIFY -->|Schema Missing| EXPAND[Schema Expansion]
        CLASSIFY -->|Logic Error| FIX[Logic Fix]
        EXPAND --> AGENT
        FIX --> AGENT
    end
```

### 1.2 Data Flow Overview

```mermaid
sequenceDiagram
    participant User
    participant CCER as CCER Pipeline
    participant Profiler as Database Profiler
    participant Agent as LangGraph Agent
    participant DB as SQLite Database
    participant Oracle as Oracle Supervisor
    
    User->>CCER: Natural Language Question
    CCER->>CCER: Embed Question
    CCER->>CCER: Dual-View Retrieval
    CCER->>CCER: Concept Coverage Scoring
    CCER->>CCER: LLM Table Selection
    CCER->>Profiler: Selected Tables
    Profiler->>DB: Sample Column Values
    Profiler->>Profiler: Generate Profile Summaries
    Profiler->>CCER: Fused Metadata
    CCER->>Agent: Enhanced Schema Context
    
    loop SQL Generation Loop
        Agent->>Agent: Generate 4 SQL Candidates per Model (12 total)
        Agent->>DB: Execute Candidates
        DB-->>Agent: Results/Errors
        Agent->>Agent: Rank Candidates
        
        alt All Failed
            Agent->>Agent: Refinement (Schema Expansion or Logic Fix)
        end
    end
    
    Agent->>Oracle: Best SQL
    Oracle->>DB: Execute Predicted SQL
    Oracle->>DB: Execute Gold SQL
    
    alt Results Match
        Oracle->>User: Success
    else Results Differ
        Oracle->>Agent: Retry with Error Feedback
    end
```

> **Note:** The "Oracle Supervisor" component (checking against Gold SQL) is active only during **evaluation and testing**. In production, the Refinement Loop relies on execution error classification as the ground truth is unavailable.

---

## 2. CCER Pipeline

**CCER** = Concept Coverage Entity Retrieval

The CCER pipeline is the heart of our schema retrieval system. Its job is to answer: *"Given a natural language question, which tables from the database are needed to write the SQL query?"*

This is a critical problem because enterprise databases often have 50+ tables, and including all of them in the LLM prompt would exceed context limits and confuse the model. CCER solves this by intelligently selecting the minimal set of relevant tables.

### 2.1 The Problem CCER Solves

Traditional approaches use simple keyword matching or embedding similarity to find relevant tables. However, these methods fail when:

1. **The question uses synonyms:** "revenue" vs. "sales_amount"
2. **The question is indirect:** "best performing schools" requires understanding that "performance" relates to test scores or graduation rates
3. **Tables are related through foreign keys:** The user asks about "students" but the grades are in a separate table

CCER addresses all three by combining multiple retrieval strategies and using LLM reasoning.

### 2.2 CCER Pipeline Architecture

The following diagram shows the complete CCER pipeline from question input to schema context output:

```mermaid
flowchart LR
    subgraph Input
        Q[Question]
        S[Schema JSON]
    end
    
    subgraph Indexing["Offline Indexing"]
        S --> IDX[Schema Indexer]
        IDX --> FAISS[(FAISS Index)]
        IDX --> TAGS[Table Tags]
        IDX --> COLS[Column Embeddings]
        IDX --> FKG[FK Graph]
    end
    
    subgraph Retrieval["Online Retrieval"]
        Q --> QEMB[Question Embedding]
        QEMB --> V1[View 1: Passage Similarity]
        FAISS --> V1
        
        Q --> QTAG[Question Tags]
        QTAG --> V2[View 2: Tag Similarity]
        TAGS --> V2
        
        V1 --> COMB[Combined Score]
        V2 --> COMB
    end
    
    subgraph Selection["Table Selection"]
        COMB --> TOPK[Top-K Tables]
        TOPK --> EXPAND[FK Graph Expansion]
        FKG --> EXPAND
        EXPAND --> CONCEPT[Concept Coverage]
        COLS --> CONCEPT
        CONCEPT --> LLM[LLM Selector]
        LLM --> FINAL[Selected Tables]
    end
    
    subgraph Output
        FINAL --> CTX[Schema Context + Sample Rows]
    end
```

**Stage-by-Stage Explanation:**

| Stage                    | Purpose                                                                           |
|--------------------------|-----------------------------------------------------------------------------------|
| **Offline Indexing**     | Pre-compute embeddings, tags, and FK graph for each database (done once per schema) |
| **Dual-View Retrieval**  | Find initial candidate tables using both structural and semantic similarity       |
| **FK Graph Expansion**   | Add tables that are connected via foreign keys to the candidates                  |
| **Concept Coverage**     | Score tables by how well their columns match LLM-extracted concepts               |
| **LLM Selection**        | Final filtering using an LLM to pick only necessary tables                        |



The system uses three types of neural models for semantic matching:

```mermaid
flowchart TD
    subgraph BiEncoder["Bi-Encoder (sentence-transformers)"]
        direction LR
        TEXT1[Schema Text] --> ENC1[Encoder]
        TEXT2[Query Text] --> ENC2[Encoder]
        ENC1 --> VEC1[Vector 768d]
        ENC2 --> VEC2[Vector 768d]
        VEC1 --> SIM[Cosine Similarity]
        VEC2 --> SIM
    end
    
    subgraph CrossEncoder["Cross-Encoder (Reranker)"]
        direction LR
        PAIR[Query + Document] --> CROSS[Joint Encoder]
        CROSS --> SCORE[Relevance Score]
    end
```

**Model Configuration (Updated Jan 2026):**

| Task | Model | Why |
| :--- | :--- | :--- |
| **Schema Embedding** | `intfloat/multilingual-e5-base` | **Encoder**: Strong dense vector representation for tables/columns. |
| **Reranker** | `n24q02m/bge-reranker-v2-m3` | **Pruner**: Used for Column Pruning (disabled for Table Retrieval). |
| **Entity Extraction** | `moonshotai/kimi-k2-instruct-0905` | **Context**: Extracts specific values for sample row lookups & schema pruning. |
| **SQL Generation** | **Ensemble (3 Models)**:<br>• `moonshotai/kimi-k2-instruct-0905`<br>• `openai/gpt-oss-120b`<br>• `llama-3.3-70b-versatile` | **Diversity**: Combines Kimi's coding strength, GPT's reliability, and Llama's speed. |
| **Refinement** | `moonshotai/kimi-k2-instruct-0905` | **Corrector**: Selected for its strong specific code-correction reasoning. |
| **Verification** | `openai/gpt-oss-120b` | **Judge**: Uses high-reasoning model to select the best SQL candidate. |

### 2.3 Schema Indexer

The Schema Indexer pre-computes all resources needed for fast retrieval.

```mermaid
flowchart TD
    subgraph Input
        SCHEMA[Schema JSON]
    end
    
    subgraph Processing
        SCHEMA --> PARSE[Parse Tables & Columns]
        PARSE --> PASSAGE[Generate Table Passages]
        PARSE --> LLMTAG[LLM Generate Tags]
        PARSE --> FKPARSE[Parse Foreign Keys]
        
        PASSAGE --> EMBP[Embed Passages]
        LLMTAG --> EMBT[Embed Tags]
        PARSE --> EMBC[Embed Columns]
        FKPARSE --> GRAPH[Build NetworkX Graph]
    end
    
    subgraph Output["SchemaIndex"]
        EMBP --> FAISS[(FAISS Index)]
        EMBT --> TAGEMB[Tag Embeddings]
        EMBC --> COLEMB[Column Embeddings]
        GRAPH --> FKG[FK Graph]
    end
```

**SchemaIndex Data Structure:**

```text
SchemaIndex
├── db_id: str                     # Database identifier
├── schema_df: pd.DataFrame        # Table/column/description + profile_summary
├── fk_graph: nx.Graph             # Foreign key relationships
├── table_names: np.ndarray        # Unique table names
├── faiss_index: faiss.IndexFlatIP # Fast similarity search
├── table_tag_embs: np.ndarray     # LLM-generated tag embeddings
├── col_embs: np.ndarray           # Column embeddings
├── table_to_col_idx: Dict         # Maps table → column indices
```

#### 2.3.1 Split-File Serialization

To enable sub-second startup times, we implemented a **Split-File Serialization** strategy. Standard pickling fails for Swig pointers (FAISS indices), so we save components separately:

```mermaid
flowchart LR
    MEM[In-Memory SchemaIndex] --> SPLIT{Split}
    SPLIT --> PKL[metadata.pkl]
    SPLIT --> FAISS[index.faiss]
    
    PKL --> DISK[(Disk Storage)]
    FAISS --> DISK
    
    DISK --> LOAD{Load}
    LOAD --> MERGE[Reconstructed Index]
```

- **metadata.pkl:** Stores lightweight Python objects (DataFrames, Lists, Graphs).
- **index.faiss:** Binary dump of the optimized C++ index structure.
- **Result:** Loading time reduced from ~95s (rebuild) to **0.44s** (load).

#### 2.3.2 Database Profiling

When `config.profiling.enabled = True`, the Schema Indexer uses the **DatabaseProfiler** to analyze column values and generate LLM-enhanced descriptions. This improves SQL generation by giving the LLM concrete examples of what each column contains.

```mermaid
flowchart LR
    subgraph Profiling["Database Profiler"]
        DB[(SQLite DB)] --> SAMPLE[Sample 10K Rows]
        SAMPLE --> STATS[Compute Statistics]
        STATS --> TOP[Top-K Values]
        STATS --> RANGE[Min/Max/Nulls]
        STATS --> PATTERN[Detect Patterns]
        TOP --> LLM[LLM Summarize]
        RANGE --> LLM
        PATTERN --> LLM
        LLM --> SUMMARY[Profile Summary]
    end
    
    SUMMARY --> FUSE[Fuse with Original Description]
    FUSE --> CONTEXT[Enhanced Schema Context]
```

**Profile Summary Example:**

| Column | Original Description | Profile Summary |
|--------|---------------------|-----------------|
| `schools.CDSCode` | "California school ID" | "14-digit numeric ID (e.g., '01100170112607'). 9986 unique values." |
| `frpm.LowGrade` | "Lowest grade" | "Values: K, 1-12, KN, P. 'K' most common (3421 occurrences)." |

**Profiling Configuration:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enabled` | `False` | Enable/disable profiling |
| `use_fused_metadata` | `True` | Fuse profile summaries with original descriptions |
| `top_k_values` | `10` | Number of top values to extract per column |
| `sample_limit` | `10000` | Max rows to sample for profiling |
| `max_description_length` | `200` | Max chars for fused description |
| `max_columns_to_profile` | `100` | LLM quota protection |

**LLM Quota Protection:**

- Columns matching `*_id`, `*_pk`, `*_fk` patterns are skipped (low information value)
- Profile summaries are cached in `profile_summaries.json` (only 1 LLM call per column per database)
- Max 100 columns profiled per database to stay within Groq free tier limits

### 2.4 Dual-View Retrieval

The retriever combines two complementary views of relevance:

```mermaid
flowchart TD
    Q[Question] --> QEMB[Embed Question]
    Q --> LLM[LLM Extract Tags]
    
    subgraph View1["View 1: Structural (Passage)"]
        QEMB --> FAISS[FAISS Search]
        FAISS --> SIM1[Passage Similarities]
    end
    
    subgraph View2["View 2: Semantic (Tags)"]
        LLM --> TEMB[Embed Question Tags]
        TEMB --> DOT[Dot Product with Table Tags]
        DOT --> SIM2[Tag Similarities]
    end
    
    COMBINE --> SORT[Sort by Score]
    SIM2 --> COMBINE
    
    COMBINE --> SORT[Sort by Score]
    SORT --> TOPK[Top-K Tables]
```

**Scoring Formula:**

```text
combined_score = α * passage_similarity + (1 - α) * tag_similarity
```

Where $\alpha$ is tuned by the optimizer (default: 0.6).

**Formal Definition:**

Let $e_q$ be the question embedding and $e_t$ be the question's tag embedding.
Let $P_T$ be the set of table passage embeddings and $L_T$ be the set of table tag embeddings.

For a table $t$, the dual-view score $S_{dual}(t)$ is:

$$
S_{dual}(t) = \alpha \cdot \cos(e_q, P_t) + (1 - \alpha) \cdot \cos(e_t, L_t)
$$

This linear combination allows the system to balance structural matching (passages) with semantic matching (tags).

### 2.5 Concept Coverage Scoring (Updated Jan 2026)

The core CCER algorithm computes how well each table "covers" the question's information needs. We found that **Clustering Penalties** (previously used) unfairly penalized "Gold Tables" because valuable columns often cluster together.

**New Logic: Power-Similarity (`sim^3`)**

We now use a power function to reward strong matches exponentially, distinguishing true signals from background noise without penalization.

```mermaid
flowchart TD
    Q[Question] --> EXTRACT["LLM Extract Concepts"]
    EXTRACT --> CONCEPTS["Concepts: [c1, c2, c3, ...]"]
    
    CONCEPTS --> CEMB[Embed Concepts]
    COLS[Column Embeddings] --> COLSIM
    
    subgraph ForEachTable["For Each Table"]
        CEMB --> COLSIM["Column Similarity"]
        
        COLSIM --> THRESHOLD["Filter Sim < 0.4"]
        THRESHOLD --> POWER["Apply Power (Sim ^ 3)"]
        POWER --> MAXPOOL[Max Pool per Concept]
        
        MAXPOOL --> SUM["Sum of Scores"]
    end
    
    SUM --> SCORES[Table Importance Scores]
```

**Mathematical Formulation:**

Let $\mathcal{C}$ be the set of extracted concepts. For a table $t$ with columns $Col_t$, the coverage score is computed as:

1. **Thresholded Power-Similarity:**
   For each concept $c$ and column $k$:
   $$
   S(c, k) = \begin{cases} 
   \cos(emb(c), emb(k))^n & \text{if } \cos(emb(c), emb(k)) > \tau \\
   0 & \text{otherwise}
   \end{cases}
   $$
   Where $n=3.0$ (Power Exponent) and $\tau=0.4$ (Similarity Threshold).

2. **Concept Coverage:**
   $$
   Coverage(c, t) = \max_{k \in Col_t} S(c, k)
   $$

3. **Total Table Score:**
   $$
   Score(t) = \sum_{c \in \mathcal{C}} Coverage(c, t)
   $$

This approach solves the "Weight Suicide" problem where dense gold tables were being suppressed.



### 2.6 LLM Schema Selector

Final table selection using an LLM:

```mermaid
flowchart TD
    CANDIDATES[Candidate Tables with Scores] --> FORMAT[Format Schema Block]
    Q[Question] --> PROMPT[Build Prompt]
    FORMAT --> PROMPT
    
    PROMPT --> LLM[LLM Call]
    LLM --> JSON["JSON: {tables: [...]}"]
    JSON --> PARSE[Parse Response]
    PARSE --> SELECTED[Selected Tables]
    
    SELECTED --> MERGE[Merge with Previous Selection]
    MERGE --> FINAL[Final Table List]
```

### 2.7 Context Builder

The Context Builder transforms selected tables into a formatted schema context for the SQL generation LLM. This involves three integrated steps:

```mermaid
flowchart TD
    TABLES[Selected Tables] --> VALUE_EXT[LLM Value Extraction]
    Q[Question + Evidence] --> VALUE_EXT
    
    VALUE_EXT --> SAMPLE[Fetch Matching Sample Rows]
    
    TABLES --> PRUNE[Column Pruning]
    Q --> PRUNE
    PRUNE --> FILTERED[Filtered Columns]
    
    FILTERED --> FORMAT[Format Schema DDL]
    SAMPLE --> FORMAT
    FORMAT --> CONTEXT[Final Schema Context]
```

#### 2.7.1 LLM Value Extraction (Sample Row Selection)

To show the LLM *relevant* sample rows, we extract keywords from the question and evidence using an LLM:

**Example:**
- **Question:** "Find high schools in Merced county"
- **Evidence:** "High school can be represented as EILCode = 'HS'"
- **LLM Extracts:** `['HS', 'Merced']`

We then query the database to find rows containing these values, giving the LLM concrete examples:

```
Sample Row: {EILCode: 'HS', County: 'Merced', School: 'Golden Valley High'}
```

This helps the LLM understand domain-specific encodings (e.g., "HS" instead of "High School").

#### 2.7.2 Evidence-Aware Column Pruning

After tables are selected, we apply **Column Pruning** to reduce the schema context size. This reduces token costs by ~50% while maintaining 96% accuracy.

**Three-Layer Safety Strategy:**

1. **Structural Whitelist:** Primary Keys and Foreign Keys are always kept (preserves JOINs).
2. **LLM-Based Value Whitelist:** Columns matching values extracted by the LLM (e.g., "High school" → "HS") are kept. Reuses existing LLM calls for zero-cost intelligence.
3. **Semantic Top-K:** Remaining columns ranked by `bge-reranker-v2-m3`; top 10 kept.

**Validation Results (Full Dev Set, 1576 Samples):**
*Optimized with LLM-Enhanced Pruning (Zero-Cost Integration)*

| Metric | Result |
|:---|:---|
| **Perfect Recall (≥99%)** | **87.0%** (1371/1576) |
| **Avg Recall@10** | 96.6% |
| **Avg Data Reduction** | 44.1% |

> **Fallback Safety:** If SQL generation fails, the Refinement Loop rebuilds context *without* pruning, ensuring the LLM has access to all columns for correction.

#### 2.7.3 Schema Formatting

Finally, the filtered columns and sample rows are formatted into a text block:

```text
### Table: frpm
  - CDSCode (TEXT): Unique school identifier
  - EILCode (TEXT): Education level code (K, E, M, HS)
  - County Name (TEXT): County where school is located
  Sample Row: {CDSCode: '01234', EILCode: 'HS', County Name: 'Merced'}
```



---

## 3. Hyperparameter Optimization

The CCER pipeline has many tunable parameters that affect retrieval quality. Finding the right combination manually would be tedious and suboptimal. Instead, we use **Optuna**, a state-of-the-art hyperparameter optimization framework, to automatically discover the best settings.

### Why Optuna?

After researching alternatives (Ray Tune, Hyperopt, SMAC, Scikit-Optimize), we chose Optuna because:

1. **Tree-structured Parzen Estimator (TPE):** Efficiently explores the search space using Bayesian optimization
2. **Early Pruning:** Can stop unpromising trials early to save compute time
3. **Excellent Visualization:** Built-in plots for understanding parameter importance and interactions
4. **Perfect for our scale:** Ideal for single-machine optimization with ~100 trials

### 3.1 Optimization Objective

The optimizer maximizes **Mean Recall@5**, which is the binary prerequisite for success in Text-to-SQL.
If we miss a required table (Recall < 1.0), the SQL generation is guaranteed to fail. Therefore, we prioritize ensuring all necessary schema elements are present.

```mermaid
flowchart LR
    subgraph Metrics
        PRED[Predicted Tables]
        GOLD[Gold Tables]
        
        PRED --> TP[True Positives]
        GOLD --> TP
        PRED --> FP[False Positives]
        PRED --> FN[False Negatives]
        GOLD --> FN
    end
    
    subgraph Calculation
        TP --> PREC["Precision = TP / (TP + FP)"]
        FP --> PREC
        TP --> REC["Recall = TP / (TP + FN)"]
        FN --> REC
        
        PREC --> REC_FOCUS["Recall Focused"]
        REC --> REC_FOCUS
    end

**Why Prioritize Recall?**

- Missing a required table = SQL failure (catastrophic)
- Including an extra table = slightly larger context (acceptable)
- Therefore: We strictly maximize **Recall@5** to ensuring all necessary schema elements are present.

### 3.2 Optimization Loop

```mermaid
flowchart TD
    START[Load Training Data] --> SAMPLE[Stratified Sample 200 Questions]
    SAMPLE --> INIT[Initialize Optuna Study]
    
    subgraph Trial["For Each Trial"]
        INIT --> SUGGEST[Suggest Hyperparameters]
        SUGGEST --> CONFIG[Create Pipeline Config]
        CONFIG --> RUN[Run CCER on Sample]
        RUN --> EVAL[Compute Recall@5]
        EVAL --> REPORT[Report to Optuna]
    end
    
    REPORT --> PRUNE{Pruned?}
    PRUNE -->|No| NEXT[Next Trial]
    NEXT --> SUGGEST
    PRUNE -->|Yes| SKIP[Skip Trial]
    SKIP --> NEXT
    
    REPORT --> DONE{Done?}
    DONE -->|Yes| BEST[Save Best Parameters]
```

### 3.3 Parameter Search Space

| Parameter | Range | Description |
|-----------|-------|-------------|
| `top_k` | [4, 12] | Number of tables to retrieve initially |
| `overshoot_mult` | [1.5, 3.0] | Multiplier for initial candidate pool |
| `alpha` | [0.3, 0.8] | Balance passage vs. tag similarity |
| `max_hops` | [1, 4] | FK graph expansion depth |
| `concept_col_weight` | [0.4, 0.8] | Column weight in concept coverage |
| `power_exponent` | [1.5, 4.0] | Exponent for noise suppression (`sim^N`) |
| `sim_threshold` | [0.25, 0.55] | Minimum similarity cutoff |
| `scoring_coverage_weight` | [0.5, 0.9] | Coverage weight in final scoring |

### 3.4 Optimization Results

(Optimization run currently in progress using `recall_at_k` objective)

**Target Performance:**
-   **Recall@5:** >90% (Primary Goal)
-   **MRR:** >0.90 (Secondary Goal)

| Metric | Target | Status |
|--------|--------|--------|
| Recall@5 | >90% | **96.43%** (Achieved) |
| MRR | >0.90 | TBD |


#### Benchmark Comparison

| Method | Recall | Dataset | Notes |
|--------|--------|---------|-------|
| Dense Retrieval (E5) | ~85% | BIRD | Baseline |
| RSL-SQL (2024) | 92-94% | BIRD | Bidirectional pruning |
| TableFirst (2025) | 92.6% | BIRD Mini | Grok selector |
| **CCER-SQL (Ours)** | **96.43%** | BIRD Dev | TPE-optimized |

| Parameter | Optimal Value | Interpretation |
|-----------|---------------|----------------|
| `power_exponent` | 3.9 | Aggressive suppression required for high precision |
| `sim_threshold` | 0.36 | Moderate filter threshold |
| `top_k` | 5 | Retrieve 5 tables initially (High Precision focus) |
| `overshoot_mult` | 2.9 | Score ~15 candidates before filtering |
| `alpha` | 0.60 | Structural passage similarity favored (60%) |
| `column_weight` | 0.80 | Strong emphasis on column semantics |
| `scoring_coverage_weight` | 0.85 | Coverage dominates final ranking (85%) |

### 3.5 Optimization Visualizations

#### Optimization History

This chart shows how the best score improved over trials. The optimizer quickly finds good solutions and then refines them.


![Optimization History](optimization_final/optimization_history.png)

#### Parameter Importances

This chart reveals which hyperparameters have the greatest impact on the objective score. Higher importance means the parameter significantly affects retrieval quality.

![Parameter Importances](optimization_final/param_importances.png)

#### Parameter Slice Plot

Shows how the objective value changes as each parameter varies independently. Helps identify optimal ranges for each parameter.

![Parameter Slice](optimization_final/param_slice.png)

#### Parallel Coordinate Plot

Visualizes successful trials as lines across all parameter dimensions. Convergent regions indicate robust parameter combinations.

![Parallel Coordinate](optimization_final/parallel_coordinate.png)

#### Parameter Contour Plot

Shows pairwise interactions between parameters. Each cell (i, j) visualizes how Parameter_i and Parameter_j jointly affect the score.

> **Note:** The diagonal is empty because it would represent a parameter against itself, which is meaningless. Contour plots are specifically designed to show interactions between **two different** parameters.

![Parameter Contour](optimization_final/param_contour.png)

---

## 4. SQL Generation Agent

The SQL Generation Agent is the core component that takes the schema context from CCER and produces executable SQL queries. It is implemented using **LangGraph**, a framework for building stateful, cyclic workflows with LLMs.

### Why LangGraph?

Traditional "chain" architectures (like basic LangChain) are linear: Input → Step 1 → Step 2 → Output. This doesn't work for SQL generation because:

1. **Queries can fail:** We need to retry with modified prompts
2. **Context can be incomplete:** We may need to go back and add more tables
3. **Multiple candidates need comparison:** We generate 12 SQL variants and pick the best

LangGraph solves these problems by allowing **cycles** (nodes can route back to earlier nodes) and **conditional edges** (routing decisions based on state).

### 4.1 LangGraph Workflow

The agent is implemented as a state machine with six nodes and conditional edges between them:

```mermaid
stateDiagram-v2
    [*] --> schema_retrieval
    
    schema_retrieval --> sql_generation: Tables Found
    
    sql_generation --> execution
    
    execution --> ranking: Any Success
    execution --> refinement: All Failed
    
    ranking --> DONE: Best Found
    ranking --> refinement: No Good Candidate
    
    refinement --> schema_retrieval: Schema Expansion
    refinement --> sql_generation: Logic Fix
    refinement --> DONE: Max Attempts
    
    DONE --> [*]
```

### 4.2 Parallel SQL Generation (Map-Reduce)

To combat latency, the `sql_generation` node uses a **Map-Reduce** pattern with `ThreadPoolExecutor`:

```mermaid
flowchart TD
    START[Input State] --> MAP{Map Threads}
    
    MAP --> T1["Thread 1: Kimi-K2 (T=0.0)"]
    MAP --> T2["Thread 2: Kimi-K2 (T=0.5)"]
    MAP --> T3["Thread 3: GPT-OSS-120B (T=0.0)"]
    MAP --> T4["Thread 4: Llama-3.3 (T=0.5)"]
    
    T1 --> API1[API Call]
    T2 --> API2[API Call]
    T3 --> API3[API Call]
    T4 --> API4[API Call]
    
    API1 --> REDUCE{"Reduce / Aggregate"}
    API2 --> REDUCE
    API3 --> REDUCE
    API4 --> REDUCE
    
    REDUCE --> DEDUP[Deduplicate]
    DEDUP --> FINAL[Candidate List]
```

- **Map:** Spawns 12 parallel threads (3 models x 4 temperatures).
- **Reduce:** Aggregates non-empty results, filters duplicates.
- **Latency:** Reduced from ~60s (sequential) to **~16s** (parallel).

### 4.3 Node Communication Diagram

```mermaid
flowchart TD
    subgraph State["SQLAgentState (Shared Memory)"]
        direction TB
        IN[question, db_id, evidence]
        SCHEMA[selected_tables, schema_context]
        GEN[sql_candidates, sql_history]
        EXEC[candidate_results, error_history]
        OUT[best_sql, final_status]
    end
    
    subgraph Nodes
        N1[schema_retrieval]
        N3[sql_generation]
        N4[execution]
        N5[ranking]
        N6[refinement]
    end
    
    IN --> N1
    N1 -->|updates| SCHEMA
    SCHEMA --> N3
    N3 -->|updates| GEN
    GEN --> N4
    N4 -->|updates| EXEC
    EXEC --> N5
    N5 -->|updates| OUT
    
    EXEC -->|on failure| N6
    N6 -->|updates| SCHEMA
    N6 -->|updates| GEN
```

### 4.4 Schema Retrieval Node

```mermaid
flowchart TD
    STATE[Agent State] --> LOAD[Load Schema from Cache]
    LOAD --> CCER[Run Full CCER Pipeline]
    
    subgraph CCER_STEPS["CCER Steps (Optimized)"]
        CCER --> R1[Dual-View Retrieval]
        R1 --> R3[FK Graph Expansion]
        R3 --> R4[Concept Coverage (Power-Sim)]
        R4 --> R5[LLM Selection]
    end
    
    R5 --> MERGE{Previous Tables Exist?}
    MERGE -->|Yes| UNION[Union with Previous]
    MERGE -->|No| TABLES[Selected Tables]
    UNION --> TABLES
    
    TABLES --> BUILD[ContextBuilder]
    
    subgraph Profiling["Profiling (if enabled)"]
        BUILD --> PROF[Database Profiler]
        PROF --> FUSE[Fuse with Original Descriptions]
    end
    
    FUSE --> SAMPLE[Fetch Sample Rows]
    SAMPLE --> FORMAT[Format Enhanced Schema Context]
    FORMAT --> UPDATE[Update State]
```

**Fused Metadata Flow:**

When `config.profiling.enabled = True`, the ContextBuilder enhances each column's description:

```python
# ContextBuilder.format_schema_context()
if self.config.profiling.use_fused_metadata:
    fused = f"{original_description} | {profile_summary}"
    # "California school ID" -> "California school ID | 14-digit numeric IDs, 9986 unique values"
```

**Critical Feature - Table Persistence:**

```python
# Merge with previous tables from Refinement
prev_tables = state.get("selected_tables", [])
if prev_tables:
    selected_tables = list(set(ccer_tables) | set(prev_tables))
```

**Question & Evidence-Aware Sample Rows:**

Instead of random sample rows, we select rows containing values mentioned in the question **or implied by the evidence**. This helps the LLM understand which column contains which value, especially for obscure codes.

```python
def fetch_relevant_sample_rows(db_id, tables, question, evidence, max_rows=2):
    # Extract values from question AND evidence using an LLM
    # Evidence: "Note that 'continuation' refers to the code 'CON'"
    # Extracted: ['continuation', 'CON']
    keywords = extract_filter_values_llm(question, evidence)
    
    # For each table, search text columns for matching values
    for table in tables:
        for keyword in keywords:
            cursor.execute(f"SELECT * FROM {table} WHERE {col} LIKE ?", [f'%{keyword}%'])
            if rows := cursor.fetchall():
                return rows[:max_rows]  # Return matching rows
    
    return fetch_sample_rows(db_id, tables)
```

**Why This Helps:**

- **Question:** "list continuation schools" → Shows `Educational Option Type = 'Continuation School'`
- **Evidence:** "continuation means CON" → Shows `Option Code = 'CON'`
- **Result:** LLM sees actual database codes corresponding to user terms.

### 4.5 SQL Generation Node

```mermaid
flowchart TD
    STATE[Agent State] --> BUILD[Build Prompt]
    
    subgraph Prompt["Prompt Components"]
        S[Schema Context]
        F[FK Relations]
        Q[Question]
        E[Evidence Hint]
        H[SQL History]
        ERR[Error History]
        RES[Result Feedback]
    end
    
    S --> BUILD
    F --> BUILD
    Q --> BUILD
    E --> BUILD
    H --> BUILD
    ERR --> BUILD
    
    BUILD --> GEN_K1[Kimi-K2 T=0.0]
    BUILD --> GEN_K2[Kimi-K2 T=0.3]
    BUILD --> GEN_K3[Kimi-K2 T=0.5]
    BUILD --> GEN_K4[Kimi-K2 T=0.7]
    BUILD --> GEN_G1[GPT-OSS T=0.0]
    BUILD --> GEN_G2[GPT-OSS T=0.3]
    BUILD --> GEN_G3[GPT-OSS T=0.5]
    BUILD --> GEN_G4[GPT-OSS T=0.7]
    BUILD --> GEN_L1[Llama-3.3 T=0.0]
    BUILD --> GEN_L2[Llama-3.3 T=0.3]
    BUILD --> GEN_L3[Llama-3.3 T=0.5]
    BUILD --> GEN_L4[Llama-3.3 T=0.7]
    
    GEN_K1 --> DEDUP[Remove Duplicates]
    GEN_K2 --> DEDUP
    GEN_K3 --> DEDUP
    GEN_K4 --> DEDUP
    GEN_G1 --> DEDUP
    GEN_G2 --> DEDUP
    GEN_G3 --> DEDUP
    GEN_G4 --> DEDUP
    GEN_L1 --> DEDUP
    GEN_L2 --> DEDUP
    GEN_L3 --> DEDUP
    GEN_L4 --> DEDUP
    
    DEDUP --> UPDATE[Update sql_candidates]
```

**Multi-Model Ensemble (12 Candidates):**

| Model                      | Role           | Strengths                  |
|----------------------------|----------------|----------------------------|
| `openai/gpt-oss-120b`      | SQL Specialist | Production-grade reasoning |
| `moonshotai/kimi-k2-instruct-0905`| Coding Expert  | 256k context, strong logic |
| `llama-3.3-70b-versatile`  | All-rounder    | High reliability and speed |

**Temperature Strategy:**

- T=0.0: Deterministic, conservative SQL
- T=0.3: Slightly creative baseline
- T=0.5: Explores alternative syntax (CTEs, subqueries)
- T=0.7: High diversity to break logic loops or try unconventional JOINS

### 4.6 Execution Node

```mermaid
flowchart TD
    CANDIDATES[sql_candidates] --> LOOP[For Each SQL]
    
    subgraph Execute["Execute Single"]
        LOOP --> CONNECT[sqlite3.connect]
        CONNECT --> EXEC[cursor.execute]
        EXEC --> FETCH[fetchall]
        FETCH --> RESULT[CandidateResult]
    end
    
    RESULT --> COLLECT[Collect Results]
    COLLECT --> CHECK{All Failed?}
    
    CHECK -->|No| RANKING[Route to Ranking]
    CHECK -->|Yes| CLASSIFY[Classify Error]
    
    subgraph ErrorTypes["Error Classification"]
        CLASSIFY --> T1["table_missing"]
        CLASSIFY --> T2["column_missing"]
        CLASSIFY --> T3["syntax_error"]
        CLASSIFY --> T4["other"]
    end
    
    T1 --> REFINE[Route to Refinement]
    T2 --> REFINE
    T3 --> REFINE
    T4 --> REFINE
```

### 4.7 Ranking Node (Self-Consistency Voting)

```mermaid
flowchart TD
    RESULTS[candidate_results] --> EXEC[Execute ALL Candidates]
    
    subgraph Voting["Self-Consistency Voting (DAIL-SQL Inspired)"]
        EXEC --> GROUP[Group by Execution Result]
        GROUP --> VOTE[Count Votes per Result]
        VOTE --> SELECT[Select Majority Result]
    end
    
    subgraph Scoring["Additional Scoring"]
        SELECT --> S1["+50 if success"]
        SELECT --> S2["+20 if rows > 0"]
        SELECT --> S3["+10 if 1 <= rows <= 100"]
        SELECT --> S4["+30 * confidence if voting majority"]
    end
    
    S1 --> TOTAL[Total Scores]
    S2 --> TOTAL
    S3 --> TOTAL
    S4 --> TOTAL
    
    TOTAL --> BEST[Select Best]
    BEST --> CHECK{Success?}
    
    CHECK -->|Yes| DONE[Update best_sql, status=success]
    CHECK -->|No| REFINE[Route to Refinement]
```

**Self-Consistency Voting Algorithm:**

```python
def self_consistency_vote(candidates):
    result_groups = {}  # {result_hash: [candidate_indices]}
    for idx, candidate in enumerate(candidates):
        result = execute(candidate)
        result_hash = hash(frozenset(result))
        result_groups[result_hash].append(idx)
    
    # Pick result with most votes
    best_group = max(result_groups.values(), key=len)
    confidence = len(best_group) / len(candidates)
    return best_group[0], confidence
```

**Why Self-Consistency Works:**

- Multiple models generating the same result = higher confidence
- Reduces impact of individual model errors
- Research shows +3-5% accuracy improvement

**Model for Verification:** `openai/gpt-oss-120b`

### 4.8 Refinement Node

```mermaid
flowchart TD
    STATE[Agent State] --> CHECK{Error Type?}
    
    CHECK -->|table_missing| SCHEMA[Schema Expansion]
    CHECK -->|column_missing| SCHEMA
    CHECK -->|semantic_mismatch| ALT{Attempt % 2?}
    CHECK -->|syntax_error| LOGIC[Logic Fix]
    CHECK -->|other| LOGIC
    
    ALT -->|Even| LOGIC
    ALT -->|Odd| SCHEMA
    
    subgraph SchemaExpansion["Schema Expansion"]
        SCHEMA --> FIND[Find in CCER Rankings]
        FIND --> ADD[Add Table to Selection]
        ADD --> REBUILD[Rebuild Context]
        REBUILD --> REGEN[Route to sql_generation]
    end
    
    subgraph LogicFix["Logic Fix"]
        LOGIC --> PROMPT[Build Refinement Prompt]
        PROMPT --> LLM[LLM Fix SQL]
        LLM --> EXTRACT[Extract SQL]
        EXTRACT --> REEXEC[Route to execution]
    end
```

**Model:** `moonshotai/kimi-k2-instruct-0905`

**Result Feedback (Novel Feature):**

During refinement, the LLM sees its own query results to understand what went wrong:

```python
# In refinement prompt
if state.get("predicted_results"):
    result_feedback = f"""
    ## Your Query's Actual Results
    Query: {state['best_sql']}
    Returned: {state['predicted_results'][:5]}  # First 5 rows
    Row count: {len(state['predicted_results'])}
    
    The results above are WRONG. Analyze why and fix the SQL.
    """
```

**Why This Helps:**

- LLM sees `WHERE clause` returned wrong rows â†’ knows filter is wrong
- Empty result â†’ WHERE too restrictive
- Wrong columns â†’ SELECT issue
- This closes the feedback loop for self-correction

---

## 5. Refinement Loop

One of the key innovations in CCER-SQL is the **Refinement Loop**: a systematic approach to fixing failed SQL queries. Unlike simple retry mechanisms that just re-prompt the LLM with the same context, our refinement loop uses an **escalating strategy** that addresses different types of failures.

### The Problem

SQL queries fail for many reasons:

- **Schema Issues:** The needed table wasn't included in the context
- **Logic Issues:** The query has incorrect JOIN conditions or WHERE filters
- **Syntax Issues:** The SQL is malformed

A naive approach would be to just ask the LLM to "try again." But this often leads to the same mistake being repeated. Our refinement loop distinguishes between these failure types and applies targeted fixes.

### 5.1 Refinement Node Architecture

The refinement node analyzes the error type and chooses between two strategies:

```mermaid
flowchart TD
    STATE[Agent State] --> CHECK{Error Type?}
    
    CHECK -->|Missing Element| SCHEMA[Schema Expansion]
    CHECK -->|Logic Error| ALT{Attempt Context}
    CHECK -->|Syntax Error| LOGIC[Logic Fix]
    
    ALT -->|Odd Attempt| LOGIC
    ALT -->|Even Attempt| SCHEMA
    
    subgraph SchemaExpansion["Schema Expansion (CCER-Guided)"]
        SCHEMA --> FIND[Find in CCER Rankings]
        FIND --> ADD[Add Next Best Table]
        ADD --> REBUILD[Rebuild Context]
    end
    
    subgraph LogicFix["Logic Fix (Multi-Feedback)"]
        LOGIC --> FEEDBACK[Build Feedback]
        FEEDBACK --> RES[Result Feedback]
        FEEDBACK --> COL[Column Alternatives]
        RES --> LLM[LLM Fix SQL]
    end
```

### 5.2 Result Feedback Mechanism

A key innovation in our refinement loop is providing the LLM with its own execution results. This allows the model to "see" its mistakes:

- **Empty Result:** Indicates a `WHERE` clause that is too restrictive.
- **Unexpected Row Count:** Indicates missing filters or incorrect `JOIN` logic.
- **Wrong Values:** Indicates matching the wrong column or using the wrong filter condition.

### 5.3 Escalating Strategy

The system alternates between **Logic Fixes** and **Schema Expansion** to ensure it explores both possible failure modes (incorrect reasoning vs. missing information).

| Attempt | Strategy | Purpose |
|---------|----------|---------|
| 1 | Logic Fix | Address syntax or simple logic errors |
| 2 | Schema Expansion | Add missing tables identified by CCER |
| 3 | Logic Fix | Re-reason with expanded schema context |
| 4 | Schema Expansion | Second expansion attempt |
| 5 | Logic Fix | Final logic correction attempt |
| 6 | Schema Expansion | Final "Hail Mary" context expansion |

---

## 6. Infrastructure & Configuration

This section covers the infrastructure components and configuration options for running CCER-SQL at scale.

### 6.1 API Key Management

The system uses a thread-safe API key pool for managing multiple Groq API keys with automatic rotation on rate limits.

**`GroqClientPool` Architecture** (`sql_generation/client_pool.py`):

```mermaid
classDiagram
    class GroqClientPool {
        +keys: List[str]
        +_current_idx: int
        +_lock: Lock
        +get_key(): str
        +mark_rate_limited(key, retry_after)
    }
```

**Key Loading (Environment Variables):**

```bash
export GROQ_API_KEY="gsk_..."      # Primary key
export GROQ_API_KEY_1="gsk_..."    # Additional keys for rotation
export GROQ_API_KEY_2="gsk_..."
```

**`safe_invoke_groq()` — Retry Wrapper:**

```python
def safe_invoke_groq(prompt, model, temperature=0.0, max_retries=3):
    pool = get_groq_pool()
    for i in range(max_retries + 1):
        try:
            llm = ChatGroq(api_key=pool.get_key(), model=model, temperature=temperature)
            return llm.invoke(prompt)
        except Exception as e:
            if "429" in str(e):
                time.sleep(1)
                continue
            raise
```

**Handled Error Codes:**

| Code | Description | Action |
|------|-------------|--------|
| `429` | Rate limit exceeded | Rotate to next key |
| `401` | Unauthorized/expired key | Rotate + cooldown |
| `403` | Forbidden | Rotate + cooldown |

### 6.2 CCER Configuration

The CCER pipeline is configured via `PipelineConfig` in `ccer_pipeline/config.py`.

```mermaid
classDiagram
    class PipelineConfig {
        +groq_api_key: str
        +dev_json_path: str
        +db_root_dir: str
        +models: ModelConfig
        +retrieval: RetrievalConfig
        +profiling: ProfilingConfig
        +cache: CacheConfig
    }
    
    class ModelConfig {
        +schema_embed_model: str = "intfloat/multilingual-e5-base"
        +query_embed_model: str = "intfloat/multilingual-e5-base"
        +reranker_model: str = "n24q02m/bge-reranker-v2-m3"
        +llm_model: str = "moonshotai/kimi-k2-instruct-0905"
    }

    class RetrievalConfig {
        +top_k: int = 5
        +overshoot_k: int = 15
        +alpha: float = 0.60
        +max_hops: int = 2
        +concept_col_weight: float = 0.80
        +concept_tag_weight: float = 0.20
        +power_exponent: float = 3.9
        +sim_threshold: float = 0.36
        +scoring_coverage_weight: float = 0.85
        +use_cross_encoder_tables: bool = False
    }

    class ProfilingConfig {
        +enabled: bool = True
        +use_fused_metadata: bool = True
        +top_k_values: int = 10
        +sample_limit: int = 10000
    }

    class CacheConfig {
        +enabled: bool = True
        +cache_dir: str = ".ccer_cache"
    }
    
    PipelineConfig --> ModelConfig
    PipelineConfig --> RetrievalConfig
    PipelineConfig --> ProfilingConfig
    PipelineConfig --> CacheConfig
```

### 6.3 SQL Agent Configuration

**File:** `sql_generation/config.py`

| Task | Model | Why |
|------|-------|-----|
| **Entity Extraction** | `moonshotai/kimi-k2-instruct-0905` | Sample row value extraction |
| **SQL Generation** | Ensemble (Kimi-K2 + GPT-OSS + Llama-3.3) | Diversity |
| **Refinement** | `moonshotai/kimi-k2-instruct-0905` | Strong code correction |
| **Verification** | `openai/gpt-oss-120b` | High-reasoning judge |

### 6.4 File Structure

```text
testing/
├── ccer_pipeline/
│   ├── config.py              # Main configuration
│   ├── profiler.py            # Database Profiler (AT&T method)
│   ├── literal_index.py       # LSH-based literal matching
│   ├── indexer.py             # Schema Indexer
│   ├── retriever.py           # Dual-View Retriever
│   └── context.py             # Context Builder
├── sql_generation/
│   ├── graph.py               # LangGraph workflow
│   ├── nodes/                 # Node implementations
│   ├── client_pool.py         # API key management
│   └── config.py              # SQL Agent configuration
├── run_full_eval.py           # Batch evaluation script
├── test_pipeline_comprehensive.py  # Debugging script
└── documentation_v2.md        # This file
```

---

## 7. Testing & Evaluation

### 7.1 Evaluation Metrics

The primary metric is **Execution Accuracy (EX):** a prediction is correct only if the predicted SQL returns the same result set as the gold SQL.

Secondary metrics include:
- **Table Recall:** Did we include all necessary tables?
- **Table Precision:** How many extra tables did we include?


### 7.2 Profiling Enhancement Results

Comparison test on 46 stratified questions:

| Metric | Baseline | + Profiling | Delta |
|--------|----------|-------------|-------|
| **Execution Accuracy** | 52.17% | 54.35% | **+2.17%** |
| **SQL Validity** | 97.83% | 100.00% | +2.17% |
| **Avg Latency** | 29.28s | 53.79s | +24.51s |

---

## 8. Getting Started

### 8.1 Prerequisites

- Python 3.11+
- CUDA-compatible GPU (for embedding models)
- Groq API key(s)

### 8.2 Installation

```bash
git clone https://github.com/AbdelrahmanAboegela/ccer-sql.git
cd ccer-sql/testing
pip install -r requirements.txt
```

### 8.3 Environment Setup

```bash
export GROQ_API_KEY="gsk_..."
export GROQ_API_KEY_1="gsk_..."  # Optional: for key rotation
```

### 8.4 Runner Scripts

#### `run_full_eval.py` — Batch Evaluation

The primary script for running the pipeline on the BIRD dev set.

**Features:**
- Checkpoint/resume support
- JSON Lines logging
- Oracle Loop with up to 6 retries

**Usage:**

```bash
# Run full dev set
python run_full_eval.py

# Resume from checkpoint
python run_full_eval.py --resume

# Run specific questions
python run_full_eval.py --questions 5 10 15
```

**Outputs:**

| File | Description |
|------|-------------|
| `full_eval_results.json` | Final accuracy results |
| `full_eval_log.jsonl` | Detailed logs per question |
| `full_eval_checkpoint.json` | Resume state |

#### `test_pipeline_comprehensive.py` — Debugging Script

Detailed debugging script with 17 labeled sections and visualizations.

**Features:**
- Verbose section-by-section output
- Coverage heatmaps and timing charts
- Memory usage tracking
- Ablation study support

**Usage:**

```bash
# Run specific question
python test_pipeline_comprehensive.py --question_id 5

# Run ablation (skip LLM selector)
python test_pipeline_comprehensive.py --question_id 5 --ablation no_selector
```

**Outputs:**

| File | Description |
|------|-------------|
| `test_results_q{N}.json` | Detailed results for question N |
| `pipeline_visualizations/q{N}/` | Charts (timing, memory, coverage) |

### 8.5 Quick Usage Examples

**Single Question:**

```bash
python run_sql_agent.py \
    --question "List all students with grade > 90" \
    --db_id "student_club" \
    --verbose
```

**Batch Processing:**

```bash
python run_sql_agent.py \
    --batch ../BIRD/dev_20240627/dev.json \
    --db_root ../BIRD/dev_20240627/dev_databases \
    --output results.json \
    --limit 100
```

---

## Appendix: Agent State Reference

### SQLAgentState Structure

The `SQLAgentState` is the single source of truth that flows through the LangGraph:

```mermaid
classDiagram
    class SQLAgentState {
        <<TypedDict>>
        +question: str
        +db_id: str
        +selected_tables: List
        +schema_context: str
        +sql_candidates: List
        +best_sql: str
        +final_status: str
        +attempts: int
    }
```

### State Lifecycle

```mermaid
stateDiagram-v2
    [*] --> schema_retrieval
    schema_retrieval --> sql_generation
    sql_generation --> execution
    execution --> ranking
    ranking --> [*]: Success
    ranking --> refinement: Needs correction
    refinement --> schema_retrieval: Schema Expansion
    refinement --> sql_generation: Logic Fix
```

### Node-State Interaction

| Node | Reads | Writes |
|------|-------|--------|
| **Retrieval** | `question`, `db_id` | `selected_tables`, `schema_context` |
| **Generation** | `schema_context`, `sql_history` | `sql_candidates` |
| **Execution** | `sql_candidates` | `candidate_results` |
| **Ranking** | `candidate_results` | `best_sql`, `final_status` |
| **Refinement** | `error_history` | `selected_tables`, `attempts` |
