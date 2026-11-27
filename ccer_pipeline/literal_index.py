"""
DEPRECATED: LSH Indexing has been removed from the CCER pipeline.
See documentation_v2.md for details on the new Entity Extraction approach.
"""
class LiteralIndex:
    def __init__(self, *args, **kwargs):
        raise DeprecationWarning("LiteralIndex has been removed.")
