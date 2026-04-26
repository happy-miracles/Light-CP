from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple, cast

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.cluster import KMeans

from colpali_engine.compression.token_pooling.base_token_pooling import BaseTokenPooler


class KMeansTokenPooler(BaseTokenPooler):
    """
    K-Means token pooling of multi-vector embeddings.
    
    Uses K-Means clustering to group similar tokens and pool them by averaging.
    
    Example:
    
    ```python
    list_embeddings = [torch.rand(10, 128), torch.rand(20, 128)]
    pooler = KMeansTokenPooler(n_init=10, max_iter=300)
    outputs = pooler.pool_embeddings(list_embeddings, pool_factor=12)
    ```
    
    Args:
        n_init: Number of times to run K-Means with different centroid seeds (default: 10)
        max_iter: Maximum number of iterations (default: 300)
        tol: Convergence tolerance (default: 1e-4)
        random_state: Random seed for reproducibility (default: 42)
        algorithm: K-Means algorithm to use (default: "lloyd")
    """
    
    def __init__(
        self,
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int = 42,
        algorithm: str = "lloyd",
        **kwargs,
    ):
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.algorithm = algorithm
    
    def _pool_embeddings_impl(
        self,
        embeddings: List[torch.Tensor],
        pool_factor: int,
        num_workers: Optional[int] = None,
    ) -> Tuple[
        List[torch.Tensor],
        List[Dict[int, Tuple[torch.Tensor]]],
    ]:
        """
        Apply K-Means pooling to each embedding in the list.
        
        Args:
            embeddings: A list of 2D tensors (token_length, embedding_dim)
            pool_factor: Determines max_clusters = max(token_length // pool_factor, 1)
            num_workers: Number of workers for parallel processing
            
        Returns:
            Tuple containing:
            - List of pooled embeddings
            - List of dictionaries mapping cluster IDs to token indices
        """
        if num_workers and num_workers > 1:
            with ThreadPoolExecutor(num_workers) as executor:
                results = list(
                    executor.map(
                        lambda x: self._pool_single_embedding(x, pool_factor=pool_factor),
                        embeddings
                    )
                )
        elif num_workers is None or num_workers == 1:
            results = [
                self._pool_single_embedding(embedding, pool_factor=pool_factor)
                for embedding in embeddings
            ]
        else:
            raise ValueError(f"Invalid number of workers: {num_workers}")
        
        pooled_embeddings = [result[0] for result in results]
        cluster_id_to_indices = [result[1] for result in results]
        
        return pooled_embeddings, cluster_id_to_indices
    
    def _pool_single_embedding(
        self,
        embedding: torch.Tensor,
        pool_factor: int,
    ) -> Tuple[torch.Tensor, Dict[int, Tuple[torch.Tensor]]]:
        """
        Apply K-Means clustering to a single embedding.
        
        Args:
            embedding: A tensor of shape (token_length, embedding_dim)
            pool_factor: Determines max_clusters = max(token_length // pool_factor, 1)
            
        Returns:
            pooled_embedding: A tensor of shape (num_clusters, embedding_dim)
            cluster_id_to_indices: A dictionary mapping cluster ID to token indices
        """
        if embedding.dim() != 2:
            raise ValueError("The input tensor must be a 2D tensor.")
        
        token_length = embedding.size(0)
        if token_length == 1:
            raise ValueError("The input tensor must have more than one token.")
        
        if pool_factor == 1:
            cluster_id_to_indices = {0: (torch.arange(token_length),)}
            return embedding, cluster_id_to_indices
        
        dtype = embedding.dtype
        device = embedding.device
        embedding_np = embedding.to(torch.float32).cpu().numpy()
        
        max_clusters = max(token_length // pool_factor, 1)
        
        if max_clusters >= token_length:
            cluster_id_to_indices = {i: (torch.tensor([i]),) for i in range(token_length)}
            return embedding, cluster_id_to_indices
        
        kmeans = KMeans(
            n_clusters=max_clusters,
            n_init=self.n_init,
            max_iter=self.max_iter,
            tol=self.tol,
            random_state=self.random_state,
            algorithm=self.algorithm,
        )
        
        cluster_labels = kmeans.fit_predict(embedding_np)
        
        cluster_id_to_indices: Dict[int, Tuple[torch.Tensor]] = {}
        list_pooled_embeddings: List[torch.Tensor] = []
        
        with torch.no_grad():
            for cluster_id in range(max_clusters):
                cluster_indices = cast(
                    Tuple[torch.Tensor],
                    torch.where(torch.tensor(cluster_labels == cluster_id)),
                )
                cluster_id_to_indices[cluster_id] = cluster_indices
                
                if cluster_indices[0].numel() > 0:
                    cluster_mask = cluster_labels == cluster_id
                    pooled_embedding = torch.tensor(
                        embedding_np[cluster_mask],
                        dtype=torch.float32
                    ).mean(dim=0)
                    pooled_embedding = torch.nn.functional.normalize(pooled_embedding, p=2, dim=-1)
                    list_pooled_embeddings.append(pooled_embedding)
            
            if not list_pooled_embeddings:
                pooled_embeddings = torch.zeros((0, embedding.size(1)), dtype=dtype, device=device)
            else:
                pooled_embeddings = torch.stack(list_pooled_embeddings, dim=0)
        
        pooled_embeddings = pooled_embeddings.to(device).to(dtype)
        
        return pooled_embeddings, cluster_id_to_indices
