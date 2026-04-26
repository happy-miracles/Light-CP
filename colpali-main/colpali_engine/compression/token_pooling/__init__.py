from typing import Dict, Type

from .base_token_pooling import BaseTokenPooler, TokenPoolingOutput
from .dbscan_token_pooling import DBSCANTokenPooler
from .gmm_token_pooling import GMMTokenPooler
from .gmm_threshold_token_pooling import GMMThresholdTokenPooler
from .gmm_threshold_weighted_token_pooling import GMMThresholdWeightedTokenPooler
from .gmm_weighted_token_pooling import GMMWeightedTokenPooler
from .hierarchical_token_pooling import HierarchicalTokenPooler
from .kmeans_token_pooling import KMeansTokenPooler
from .lambda_token_pooling import LambdaTokenPooler

POOLER_REGISTRY: Dict[str, Type[BaseTokenPooler]] = {
    "hierarchical": HierarchicalTokenPooler,
    "kmeans": KMeansTokenPooler,
    "dbscan": DBSCANTokenPooler,
    "gmm_hard": GMMTokenPooler,
    "gmm_soft": GMMTokenPooler,
    "gmm_threshold": GMMThresholdTokenPooler,
    "gmm_weighted": GMMWeightedTokenPooler,
    "gmm_threshold_weighted": GMMThresholdWeightedTokenPooler,
}


def get_pooler(pooler_type: str, **kwargs) -> BaseTokenPooler:
    """
    Factory method to create a pooler by type name.
    
    Args:
        pooler_type: Type of pooler ("hierarchical", "kmeans", "dbscan", "gmm_hard", "gmm_soft")
        **kwargs: Arguments to pass to the pooler constructor
        
    Returns:
        An instance of the requested pooler
        
    Raises:
        ValueError: If pooler_type is not registered
    """
    if pooler_type not in POOLER_REGISTRY:
        raise ValueError(
            f"Unknown pooler type: {pooler_type}. "
            f"Available types: {list(POOLER_REGISTRY.keys())}"
        )
    
    pooler_class = POOLER_REGISTRY[pooler_type]
    
    if pooler_type == "gmm_hard":
        kwargs["assignment_type"] = "hard"
    elif pooler_type == "gmm_soft":
        kwargs["assignment_type"] = "soft"
    
    return pooler_class(**kwargs)


def register_pooler(name: str, pooler_class: Type[BaseTokenPooler]) -> None:
    """
    Register a custom pooler class.
    
    Args:
        name: Name to register the pooler under
        pooler_class: The pooler class to register
    """
    if name in POOLER_REGISTRY:
        raise ValueError(f"Pooler type '{name}' is already registered")
    
    POOLER_REGISTRY[name] = pooler_class


def list_available_poolers() -> list:
    """Return a list of all registered pooler types."""
    return list(POOLER_REGISTRY.keys())
