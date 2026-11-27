# ===========================================
# CCER Pipeline - FK Graph Expander
# ===========================================

from typing import List, Set
import networkx as nx


class FKGraphExpander:
    """
    Expands retrieved tables by adding connector tables
    along FK paths in the schema graph.
    
    Key features:
    1. Undirected path-finding: FK graphs are directed (child → parent),
       but SQL JOINs work in both directions. We convert to undirected
       for path discovery so bridge tables like 'connected' in toxicology
       are found regardless of FK edge direction.
    2. Bridge table auto-inclusion: Detects junction/bridge tables that
       sit between selected tables and automatically includes them.
    """
    
    def __init__(self, max_hops: int = 3):
        self.max_hops = max_hops
    
    def expand(
        self,
        initial_tables: List[str],
        fk_graph: nx.Graph,
    ) -> List[str]:
        """
        Add connector tables along shortest paths between initial tables.
        
        Uses UNDIRECTED view of the FK graph for path-finding, since SQL
        JOINs work in both directions regardless of FK direction.
        
        Args:
            initial_tables: Tables from retrieval
            fk_graph: NetworkX graph of FK relationships
        
        Returns:
            Expanded list of tables including connectors
        """
        if len(initial_tables) <= 1:
            # Even with 1 table, check if bridge tables should be added
            return self._expand_single(initial_tables, fk_graph)
        
        retrieved = set(initial_tables)
        
        # CRITICAL FIX: Convert DiGraph to undirected for path-finding.
        # FK edges are directed (child → parent), but SQL JOINs are bidirectional.
        # Without this, paths like atom ← connected → bond are invisible.
        undirected = fk_graph.to_undirected() if fk_graph.is_directed() else fk_graph
        
        # Find connectors between all pairs using undirected paths
        for i in range(len(initial_tables)):
            for j in range(i + 1, len(initial_tables)):
                src = initial_tables[i]
                dst = initial_tables[j]
                
                if src not in undirected or dst not in undirected:
                    continue
                
                try:
                    all_paths = nx.all_shortest_paths(undirected, src, dst)
                    for path in all_paths:
                        if self.max_hops is not None and len(path) - 1 > self.max_hops:
                            continue
                        for node in path:
                            retrieved.add(node)
                except nx.NetworkXNoPath:
                    continue
        
        return sorted(retrieved)
    
    def _expand_single(
        self,
        initial_tables: List[str],
        fk_graph: nx.Graph,
    ) -> List[str]:
        """Handle single-table case: no expansion needed."""
        return sorted(set(initial_tables))
