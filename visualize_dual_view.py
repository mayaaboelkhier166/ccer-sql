"""
Dual-View Schema Visualization using PyVis.

Creates interactive HTML graphs showing:
- Tables with their LLM-generated tags (semantic view)
- FK relationships between tables (structural view)

Style matches the graph_viewer for consistency.
"""
import json
import os
import hashlib
from typing import Dict, List, Any, Tuple
from collections import defaultdict
from pyvis.network import Network


def make_cache_key(*args: str) -> str:
    """Create the same hash key as LLMCache uses."""
    content = "||".join(str(a) for a in args)
    return hashlib.md5(content.encode()).hexdigest()


def parse_schema(schema: Dict[str, Any]) -> Tuple[Dict[str, List[str]], List[Tuple[str, str]]]:
    """
    Parse BIRD schema format into table->columns dict and FK edges.
    """
    tables_list = schema["table_names_original"]
    columns = schema["column_names_original"]
    fk_pairs = schema.get("foreign_keys", [])
    
    # Build table -> columns dict
    tables_dict = defaultdict(list)
    col_to_table = {}  # col_idx -> table_name
    
    for i, (tbl_idx, col_name) in enumerate(columns):
        if tbl_idx == -1:
            continue
        table_name = tables_list[tbl_idx]
        tables_dict[table_name].append(col_name)
        col_to_table[i] = table_name
    
    # Build FK edges
    fk_edges = []
    for src_col_idx, dst_col_idx in fk_pairs:
        src_table = col_to_table.get(src_col_idx)
        dst_table = col_to_table.get(dst_col_idx)
        if src_table and dst_table and src_table != dst_table:
            fk_edges.append((src_table, dst_table))
    
    return dict(tables_dict), fk_edges


def load_cached_tags(
    cache_dir: str,
    schemas: List[Dict[str, Any]],
) -> Dict[str, List[str]]:
    """Load cached table tags and map them to table_name."""
    tags_file = os.path.join(cache_dir, "table_tags.json")
    if not os.path.exists(tags_file):
        print(f"[WARN] Cache file not found: {tags_file}")
        return {}
    
    with open(tags_file, "r", encoding="utf-8") as f:
        raw_tags = json.load(f)
    
    table_tags = {}
    
    for schema in schemas:
        db_id = schema.get("db_id", "")
        tables_dict, _ = parse_schema(schema)
        
        for table_name, columns in tables_dict.items():
            key = make_cache_key(table_name, ",".join(columns))
            if key in raw_tags:
                table_tags[f"{db_id}::{table_name}"] = raw_tags[key]
    
    return table_tags


def create_dual_view_graph(
    db_id: str,
    schema: Dict[str, Any],
    table_tags: Dict[str, List[str]],
    output_dir: str = "visualizations",
) -> str:
    """
    Create an interactive PyVis graph for a database.
    Style matches graph_viewer for consistency.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Parse schema
    tables_dict, fk_edges = parse_schema(schema)
    
    # Create network - matches graph_viewer style
    net = Network(
        height="600px",
        width="100%",
        directed=False,
        bgcolor="#ffffff",  # Light background
        font_color="#222",
    )
    net.toggle_physics(True)  # Enable physics for better layout
    
    tags_found = 0
    
    # Add table nodes
    for table_name, columns in tables_dict.items():
        # Get tags for this table
        tag_key = f"{db_id}::{table_name}"
        tags = table_tags.get(tag_key, [])
        
        if tags:
            tags_found += 1
        
        # Build HTML tooltip (like graph_viewer)
        tooltip_parts = [f"<b>{table_name}</b>"]
        tooltip_parts.append("<hr/>")
        
        # Add tags section
        if tags:
            tooltip_parts.append("<b>Tags:</b> " + ", ".join(tags))
            tooltip_parts.append("<hr/>")
        
        # Add columns
        tooltip_parts.append(f"<b>Columns ({len(columns)}):</b>")
        for col in columns[:10]:  # Limit columns shown
            tooltip_parts.append(f"  • {col}")
        if len(columns) > 10:
            tooltip_parts.append(f"  ... (+{len(columns) - 10} more)")
        
        tip = "<br/>".join(tooltip_parts)
        
        # Add table node (box shape, blue color)
        net.add_node(
            table_name,
            label=table_name,
            shape="box",
            title=tip,
            color="#2196F3",  # Material blue
        )
    
    # Add tag nodes as separate small nodes (purple)
    for table_name in tables_dict.keys():
        tag_key = f"{db_id}::{table_name}"
        tags = table_tags.get(tag_key, [])
        
        for i, tag in enumerate(tags):  # Show all tags
            tag_node_id = f"tag_{table_name}_{i}"
            net.add_node(
                tag_node_id,
                label=tag,
                shape="ellipse",
                title=f"Semantic Tag: {tag}",
                color="#9C27B0",  # Material purple
                size=15,
                font={"size": 10},
            )
            # Connect tag to table (semantic edge - light)
            net.add_edge(
                table_name,
                tag_node_id,
                color="#9C27B066",
                dashes=True,
                width=1,
            )
    
    # Add FK edges (structural edges - solid, with labels)
    for src_table, dst_table in fk_edges:
        if src_table in tables_dict and dst_table in tables_dict:
            net.add_edge(
                src_table,
                dst_table,
                color="#F44336",  # Material red
                width=2,
                title="FK relationship",
            )
    
    # Save HTML
    output_path = os.path.join(output_dir, f"{db_id}_dual_view.html")
    net.save_graph(output_path)
    
    print(f"[OK] Created: {output_path} ({tags_found}/{len(tables_dict)} tables have tags)")
    return output_path


def visualize_all_databases(
    schema_path: str = r"c:\Graduation\BIRD\dev_20240627\dev_tables_with_fk_desc.json",
    cache_dir: str = ".ccer_cache",
    output_dir: str = "visualizations",
) -> List[str]:
    """Create dual-view graphs for all databases."""
    print("[*] Loading schemas...")
    with open(schema_path, "r", encoding="utf-8") as f:
        schemas = json.load(f)
    
    print("[*] Loading and mapping cached tags...")
    table_tags = load_cached_tags(cache_dir, schemas)
    print(f"    Mapped {len(table_tags)} tables to their tags")
    
    output_paths = []
    
    for schema in schemas:
        db_id = schema.get("db_id", "unknown")
        print(f"\n[*] Processing: {db_id}")
        
        path = create_dual_view_graph(
            db_id=db_id,
            schema=schema,
            table_tags=table_tags,
            output_dir=output_dir,
        )
        output_paths.append(path)
    
    print(f"\n[OK] Created {len(output_paths)} visualization(s) in {output_dir}/")
    print("\nOpen an HTML file in your browser to view the interactive graph!")
    return output_paths


if __name__ == "__main__":
    visualize_all_databases()
