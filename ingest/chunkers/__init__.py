from .fixed_size import FixedSizeChunker
from .recursive import RecursiveChunker
from .semantic import SemanticChunker
from .structural import StructuralChunker

CHUNKER_MAP = {
    "fixed": FixedSizeChunker,
    "recursive": RecursiveChunker,
    "semantic": SemanticChunker,
    "structural": StructuralChunker,
}


def get_chunker(strategy: str, config: dict):
    """Factory function to get the appropriate chunker."""
    if strategy not in CHUNKER_MAP:
        raise ValueError(
            f"Unknown chunking strategy: '{strategy}'. "
            f"Valid options: {list(CHUNKER_MAP.keys())}"
        )
    return CHUNKER_MAP[strategy](config)
