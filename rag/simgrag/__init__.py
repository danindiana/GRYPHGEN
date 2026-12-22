"""
SimGRAG: Similarity-based Graph Retrieval-Augmented Generation.

A novel method for Knowledge Graph-driven RAG that aligns query texts with
KG structures through query-to-pattern and pattern-to-subgraph alignment.

Reference: https://arxiv.org/pdf/2412.15272
Implementation: https://github.com/YZ-Cai/SimGRAG
"""

from .gsd_calculator import GSDCalculator
from .pattern_generator import PatternGenerator
from .simgrag_engine import SimGRAGEngine
from .subgraph_retriever import Subgraph, SubgraphRetriever

__version__ = "1.0.0"

__all__ = [
    "PatternGenerator",
    "SubgraphRetriever",
    "Subgraph",
    "GSDCalculator",
    "SimGRAGEngine",
]
