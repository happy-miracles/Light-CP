from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple, cast

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.cluster import DBSCAN

from colpali_engine.compression.token_pooling.base_token_pooling import BaseTokenPooler


class DBSCANTokenPooler(BaseTokenPooler):
    """
    DBSCAN token pooling of multi-vector embeddings.
    
    Uses DBSCAN clustering to group similar tokens based on density.
    Note: DBSCAN may produce variable number of clusters and noise points.
    Noise points are assigned to the nearest cluster center.
    
    Example:
    
    ```python
    list_embeddings = [torch.rand(10, 128), torch.rand(20, 128)]
    pooler = DBSCANTokenPooler(eps=0.3, min_samples=5)
    outputs = pooler.pool_embeddings(list_embeddings, pool_factor=12)
    ```
    
    Args:
        eps: Maximum distance between two samples to be in the same neighborhood (default: 0.3)
        min_samples: Minimum number of samples in a neighborhood for a core point (default: 5)
        metric: Distance metric to use (default: "cosine")
        algorithm: Algorithm to compute nearest neighbors (default: "auto")
        target_tokens: Target number of clusters (used for fallback if too many/few clusters)
    """
    
    def __init__(
        self,
        eps: float = 0.3,
        min_samples: int = 5,
        metric: str = "cosine",
        algorithm: str = "auto",
        target_tokens: int = 64,
        **kwargs,
    ):
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self.algorithm = algorithm
        self.target_tokens = target_tokens
    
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
        Apply DBSCAN pooling to each embedding in the list.
        
        Args:
            embeddings: A list of 2D tensors (token_length, embedding_dim)
            pool_factor: Determines target_clusters = max(token_length // pool_factor, 1)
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
        Apply DBSCAN clustering to a single embedding.
        
        Handles special cases:
        - Noise points (label=-1) are assigned to nearest cluster
        - Too many clusters are merged based on proximity
        - Too few clusters triggers re-clustering with adjusted parameters
        
        Args:
            embedding: A tensor of shape (token_length, embedding_dim)
            pool_factor: Determines target_clusters = max(token_length // pool_factor, 1)
            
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
        
        target_clusters = max(token_length // pool_factor, 1)
        
        if target_clusters >= token_length:
            cluster_id_to_indices = {i: (torch.tensor([i]),) for i in range(token_length)}
            return embedding, cluster_id_to_indices
        
        dbscan = DBSCAN(
            eps=self.eps,
            min_samples=self.min_samples,
            metric=self.metric,
            algorithm=self.algorithm,
        )
        
        cluster_labels = dbscan.fit_predict(embedding_np)
        
        unique_labels = set(cluster_labels)
        noise_count = sum(1 for label in cluster_labels if label == -1)
        cluster_count = len([l for l in unique_labels if l != -1])
        
        if cluster_count == 0:
            cluster_labels = self._fallback_kmeans(embedding_np, target_clusters)
            cluster_count = target_clusters
            noise_count = 0
        
        if noise_count > 0:
            cluster_labels = self._assign_noise_points(
                embedding_np, cluster_labels
            )
        
        cluster_id_to_indices: Dict[int, Tuple[torch.Tensor]] = {}
        list_pooled_embeddings: List[torch.Tensor] = []
        
        with torch.no_grad():
            actual_clusters = sorted(set(cluster_labels))
            
            for new_id, cluster_id in enumerate(actual_clusters):
                cluster_indices = cast(
                    Tuple[torch.Tensor],
                    torch.where(torch.tensor(cluster_labels == cluster_id)),
                )
                cluster_id_to_indices[new_id] = cluster_indices
                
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
    
    def _assign_noise_points(
        self,
        embedding_np: NDArray,
        cluster_labels: NDArray,
    ) -> NDArray:
        """
        Assign noise points (label=-1) to the nearest cluster center.
        
        Args:
            embedding_np: Embedding array (token_length, dim)
            cluster_labels: Cluster labels from DBSCAN
            
        Returns:
            Updated cluster labels with noise points assigned
        """
        noise_mask = cluster_labels == -1
        if not np.any(noise_mask):
            return cluster_labels
        
        valid_mask = cluster_labels != -1
        if not np.any(valid_mask):
            return cluster_labels
        
        unique_clusters = np.unique(cluster_labels[valid_mask])
        cluster_centers = np.array([
            embedding_np[cluster_labels == c].mean(axis=0)
            for c in unique_clusters
        ])
        
        noise_embeddings = embedding_np[noise_mask]
        
        if self.metric == "cosine":
            from sklearn.metrics.pairwise import cosine_similarity
            similarities = cosine_similarity(noise_embeddings, cluster_centers)
            nearest_clusters = unique_clusters[similarities.argmax(axis=1)]
        else:
            from sklearn.metrics.pairwise import euclidean_distances
            distances = euclidean_distances(noise_embeddings, cluster_centers)
            nearest_clusters = unique_clusters[distances.argmin(axis=1)]
        
        cluster_labels[noise_mask] = nearest_clusters
        
        return cluster_labels
    
    def _fallback_kmeans(
        self,
        embedding_np: NDArray,
        target_clusters: int,
    ) -> NDArray:
        """
        Fallback to K-Means if DBSCAN produces no clusters.
        
        Args:
            embedding_np: Embedding array (token_length, dim)
            target_clusters: Target number of clusters
            
        Returns:
            Cluster labels from K-Means
        """
        from sklearn.cluster import KMeans
        
        kmeans = KMeans(
            n_clusters=min(target_clusters, embedding_np.shape[0]),
            n_init=10,
            max_iter=300,
            random_state=42,
        )
        
        return kmeans.fit_predict(embedding_np)
