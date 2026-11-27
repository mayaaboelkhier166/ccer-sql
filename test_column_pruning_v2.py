import json
import os
import sys
import numpy as np
from tqdm import tqdm
from typing import List, Dict, Tuple, Set
from collections import defaultdict
import sqlite3
import re
import random

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ccer_pipeline.embeddings import EmbeddingModels

# Configuration
DEV_GOLD_PATH = r"c:\Graduation\BIRD\dev_20240627\dev_gold_graphs.json"
SCHEMA_PATH = r"c:\Graduation\BIRD\dev_20240627\dev_tables_with_fk_desc.json"
DB_ROOT_DIR = r"c:\Graduation\BIRD\dev_20240627\dev_databases"
MODEL_NAME = "n24q02m/bge-reranker-v2-m3"
TOP_K = 10 

STOP_WORDS = {
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 
    'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 
    'did', 'will', 'would', 'shall', 'should', 'can', 'could', 'may', 'might', 'must', 
    'please', 'list', 'show', 'tell', 'me', 'what', 'which', 'who', 'whom', 'whose', 
    'where', 'when', 'why', 'how', 'many', 'much', 'count', 'sum', 'avg', 'average', 
    'min', 'minimum', 'max', 'maximum', 'lowest', 'highest', 'top', 'bottom', 'total',
    'select', 'from', 'where', 'group', 'order', 'limit', 'greater', 'less', 'than'
}

def load_data(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def extract_tokens(text: str) -> Set[str]:
    if not isinstance(text, str):
        return set()
    t = text.lower()
    t = re.sub(r'[^\w\s]', ' ', t)
    words = set(t.split())
    # Optimized filter
    return {w for w in words if len(w) > 2 and w not in STOP_WORDS and not w.isdigit()}

def build_whitelist_map(schema_data: List[Dict]) -> Dict[str, Dict[str, set]]:
    whitelist = {}
    for db in schema_data:
        db_id = db['db_id']
        whitelist[db_id] = {}
        table_names = db['table_names_original']
        col_names = [c[1] for c in db['column_names_original']]
        col_table_idxs = [c[0] for c in db['column_names_original']]
        
        for t in table_names:
            whitelist[db_id][t] = set()
            
        # PKs
        for pk_idx in db.get('primary_keys', []):
            if isinstance(pk_idx, list):
                for idx in pk_idx:
                    if col_table_idxs[idx] >= 0:
                        whitelist[db_id][table_names[col_table_idxs[idx]]].add(col_names[idx])
            else:
                if col_table_idxs[pk_idx] >= 0:
                    whitelist[db_id][table_names[col_table_idxs[pk_idx]]].add(col_names[pk_idx])
        # FKs
        for fk in db.get('foreign_keys', []):
            for idx in fk:
                if col_table_idxs[idx] >= 0:
                    whitelist[db_id][table_names[col_table_idxs[idx]]].add(col_names[idx])
    return whitelist

def build_db_value_index(db_id: str, tables: List[str]) -> Dict[str, Dict[str, Set[str]]]:
    """
    Scans DB once. Returns Table -> Col -> Set(Tokens)
    """
    index = defaultdict(lambda: defaultdict(set))
    db_path = os.path.join(DB_ROOT_DIR, db_id, f"{db_id}.sqlite")
    
    if not os.path.exists(db_path):
        return index

    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Limit tables to optimize
        for table in tables:
            try:
                # Find Text Columns
                cursor.execute(f"PRAGMA table_info('{table}')")
                cols = cursor.fetchall()
                # Indexing TEXT and VARCHAR columns
                text_cols = [c[1] for c in cols if 'CHAR' in c[2].upper() or 'TEXT' in c[2].upper()]
                
                for col in text_cols:
                    # Scan sample values (Limit 500 for speed per column)
                    cursor.execute(f'SELECT DISTINCT "{col}" FROM "{table}" LIMIT 500')
                    rows = cursor.fetchall()
                    
                    full_text = " ".join([str(r[0]) for r in rows if r[0]])
                    tokens = extract_tokens(full_text)
                    if tokens:
                        index[table][col] = tokens
            except:
                continue
                
        conn.close()
    except Exception as e:
        print(f"⚠️ Index Error {db_id}: {e}")
        
    return index

def run_optimized_test():
    print(f"Loading Data...")
    data = load_data(DEV_GOLD_PATH)
    schema_data = load_data(SCHEMA_PATH)
    pk_fk_whitelist_map = build_whitelist_map(schema_data)
    
    print(f"Loading Reranker: {MODEL_NAME}...")
    models = EmbeddingModels(reranker_model=MODEL_NAME)
    reranker = models.reranker
    if not reranker: return

    # GROUP BY DB_ID
    questions_by_db = defaultdict(list)
    # Use ALL data
    for idx, item in enumerate(data):
        questions_by_db[item['db_id']].append(item)
        
    print("\n" + "="*80)
    print(f"🔬 FULL DEV SET (Optimized V2) - {len(data)} Questions")
    print(f"   grouped into {len(questions_by_db)} Databases")
    print("="*80)

    total_recall = 0
    total_reduction = 0
    total_samples = 0
    perfect_recall_count = 0
    
    failures = []

    # Iterate by DB
    pbar = tqdm(total=len(data), desc="Processing")
    
    for db_id, items in questions_by_db.items():
        # 1. Build Index for this DB (ONCE)
        # Identify all relevant tables across all questions for this DB to minimize scope?
        # Or just index all tables present in the whitelist map for this DB?
        tables_in_db = list(pk_fk_whitelist_map.get(db_id, {}).keys())
        if not tables_in_db:
             # Fallback: gather from gold graphs if schema missing
             tables_in_db = set()
             for item in items:
                 for n in item['gold_graph']['nodes']:
                     tables_in_db.add(n['table_name'])
             tables_in_db = list(tables_in_db)
             
        # BUILD INDEX
        value_index = build_db_value_index(db_id, tables_in_db)
        
        # 2. Process Questions for this DB
        for item in items:
            q_id = item['question_id']
            question = item['question_en']
            gold_graph = item['gold_graph']
            
            # Extract Keywords
            q_tokens = extract_tokens(question)
            
            # Find Value Matches from Index
            value_matches = defaultdict(set)
            
            for t_name, cols in value_index.items():
                for c_name, c_tokens in cols.items():
                    # Intersection
                    if not q_tokens.isdisjoint(c_tokens):
                        value_matches[t_name].add(c_name)
            
            # Whitelist Logic
            db_pk_fk = pk_fk_whitelist_map.get(db_id, {})
            final_whitelist = {}
            # Union of tables in PK/FK map and Index
            all_tables = set(db_pk_fk.keys()).union(value_matches.keys())
            
            for t in all_tables:
                pk_set = db_pk_fk.get(t, set())
                val_set = value_matches.get(t, set())
                final_whitelist[t] = pk_set.union(val_set)

            # Build Candidates
            candidates = []
            gold_columns = set()
            total_cols = 0
            
            for node in gold_graph['nodes']:
                t_name = node['table_name']
                t_white = final_whitelist.get(t_name, set())
                
                for col in node['columns']:
                    c_name = col['name']
                    desc = col['description']
                    is_gold = col['is_gold']
                    full_name = f"{t_name}.{c_name}"
                    
                    is_kept = c_name in t_white
                    
                    text = f"{full_name}"
                    if desc: text += f": {desc}"
                    
                    candidates.append({
                        "full_name": full_name,
                        "text": text,
                        "is_gold": is_gold,
                        "is_kept": is_kept # Pre-flagged
                    })
                    if is_gold: gold_columns.add(full_name)
                    total_cols += 1
            
            # Rerank Semantic
            semantic_candidates = [c for c in candidates if not c['is_kept']]
            kept_candidates = [c for c in candidates if c['is_kept']]
            
            if semantic_candidates:
                pairs = [[question, c['text']] for c in semantic_candidates]
                scores = reranker.predict(pairs)
                for i, c in enumerate(semantic_candidates):
                    c['score'] = float(scores[i])
                
                semantic_candidates.sort(key=lambda x: x['score'], reverse=True)
                top_sem = semantic_candidates[:TOP_K]
            else:
                top_sem = []
                
            final_selection = kept_candidates + top_sem
            final_names = {c['full_name'] for c in final_selection}
            
            # Metrics
            found_gold = final_names.intersection(gold_columns)
            num_gold = len(gold_columns)
            recall = len(found_gold) / num_gold if num_gold else 1.0
            reduction = 1.0 - (len(final_selection) / total_cols) if total_cols else 0.0
            
            total_recall += recall
            total_reduction += reduction
            total_samples += 1
            
            if recall >= 0.99:
                perfect_recall_count += 1
            else:
                failures.append({"q_id": q_id, "recall": recall, "missed": list(gold_columns - final_names)})
            
            pbar.update(1)

    pbar.close()
    
    # Report
    avg_recall = total_recall / total_samples
    avg_red = total_reduction / total_samples
    perf_pct = perfect_recall_count / total_samples
    
    print("\n" + "="*80)
    print("🏁 FINAL RESULTS (Optimized)")
    print(f"  Samples: {total_samples}")
    print(f"  🏆 Perfect Recall: {perfect_recall_count} ({perf_pct:.1%})")
    print(f"  📈 Avg Recall@{TOP_K}: {avg_recall:.1%}")
    print(f"  📉 Avg Reduction: {avg_red:.1%}")
    print("="*80)

if __name__ == "__main__":
    run_optimized_test()
