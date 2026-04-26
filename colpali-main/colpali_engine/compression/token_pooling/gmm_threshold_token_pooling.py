from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Literal, Optional, Tuple, cast

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.mixture import GaussianMixture

from colpali_engine.compression.token_pooling.base_token_pooling import BaseTokenPooler


class GMMThresholdTokenPooler(BaseTokenPooler):
    """
    GMM token pooling with threshold-based multi-assignment.

    Combines absolute probability threshold with Top-K strategy:
    1. For each token, find the Top-K clusters with highest posterior probability
    2. Among those Top-K, only assign to clusters where P(cluster|token) > threshold
    3. Within each cluster, use simple average (like hard assignment, NOT weighted)

    This is different from:
    - GMM-Hard: each token assigned to exactly 1 cluster (argmax)
    - GMM-Soft: each token contributes to all clusters with weighted average
    - GMM-Threshold: each token assigned to 0~K clusters, equal-weight average

    Example:

    ```python
    list_embeddings = [torch.rand(10, 128), torch.rand(20, 128)]
    pooler = GMMThresholdTokenPooler(n_components=64, assign_threshold=0.01, top_k=2)
    outputs = pooler.pool_embeddings(list_embeddings, pool_factor=12)
    ```

    Args:
        n_components: Number of mixture components (default: 64)
        covariance_type: Type of covariance parameters (default: "full")
        max_iter: Maximum number of EM iterations (default: 100)
        tol: Convergence tolerance (default: 1e-3)
        reg_covar: Covariance regularization (default: 1e-6)
        random_state: Random seed (default: 42)
        n_init: Number of initializations (default: 3)
        init_params: Initialization method (default: "k-means++")
        assign_threshold: Minimum posterior probability for assignment (default: 0.01)
            Only clusters where P(cluster|token) > threshold AND in Top-K are assigned.
            In 128-dim space, posterior probs are very peaked, so typical values:
            - 0.01: conservative, only assigns to clearly relevant clusters
            - 0.005: moderate, allows more multi-assignment
            - 0.001: aggressive, many tokens assigned to multiple clusters
        top_k: Maximum number of clusters a token can be assigned to (default: 2)
            - top_k=1: equivalent to GMM-Hard (if threshold < max_prob)
            - top_k=2: allows boundary tokens to contribute to 2 clusters
            - top_k=3+: rarely useful in high-dim space
    """

    def __init__(
        self,
        n_components: int = 64,
        covariance_type: Literal["full", "tied", "diag", "spherical"] = "full",
        max_iter: int = 100,
        tol: float = 1e-3,
        reg_covar: float = 1e-6,
        random_state: int = 42,
        n_init: int = 3,
        init_params: Literal["kmeans", "k-means++", "random", "random_from_data"] = "k-means++",
        assign_threshold: float = 0.01,
        top_k: int = 2,
        **kwargs,
    ):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.random_state = random_state
        self.n_init = n_init
        self.init_params = init_params
        self.assign_threshold = assign_threshold
        self.top_k = top_k

    def _pool_embeddings_impl(
        self,
        embeddings: List[torch.Tensor],
        pool_factor: int,
        num_workers: Optional[int] = None,
    ) -> Tuple[
        List[torch.Tensor],
        List[Dict[int, Tuple[torch.Tensor]]],
    ]:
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

        n_components = max(token_length // pool_factor, 1)

        if n_components >= token_length:
            cluster_id_to_indices = {i: (torch.tensor([i]),) for i in range(token_length)}
            return embedding, cluster_id_to_indices

        return self._pool_threshold_assignment(
            embedding, embedding_np, n_components, dtype, device
        )

    def _pool_threshold_assignment(
        self,
        embedding: torch.Tensor,
        embedding_np: NDArray,
        n_components: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, Dict[int, Tuple[torch.Tensor]]]:
        """
        Threshold + Top-K multi-assignment.

        For each token:
        1. Find Top-K clusters with highest posterior probability
        2. Among Top-K, only assign to clusters where P(cluster|token) > threshold
        3. Within each cluster, use simple average (equal weight)
        """
        gmm = GaussianMixture(
            n_components=n_components,
            covariance_type=self.covariance_type,
            max_iter=self.max_iter,
            tol=self.tol,
            reg_covar=self.reg_covar,
            random_state=self.random_state,
            n_init=self.n_init,
            init_params=self.init_params,
        )

        gmm.fit(embedding_np)

        posterior_probs = gmm.predict_proba(embedding_np)

        top_k = min(self.top_k, n_components)
        top_k_indices = np.argsort(posterior_probs, axis=1)[:, -top_k:]

        assignment_mask = np.zeros((len(embedding_np), n_components), dtype=bool)

        for i in range(len(embedding_np)):
            for c_idx in top_k_indices[i]:
                if posterior_probs[i, c_idx] > self.assign_threshold:
                    assignment_mask[i, c_idx] = True

        cluster_id_to_indices: Dict[int, Tuple[torch.Tensor]] = {}
        list_pooled_embeddings: List[torch.Tensor] = []

        with torch.no_grad():
            for cluster_id in range(n_components):
                member_indices = np.where(assignment_mask[:, cluster_id])[0]

                if len(member_indices) > 0:
                    cluster_members = embedding_np[member_indices]
                    pooled_embedding = torch.tensor(
                        cluster_members,
                        dtype=torch.float32
                    ).mean(dim=0)
                    pooled_embedding = torch.nn.functional.normalize(pooled_embedding, p=2, dim=-1)
                    list_pooled_embeddings.append(pooled_embedding)

                    indices_tensor = torch.tensor(member_indices, dtype=torch.long)
                    cluster_id_to_indices[cluster_id] = (indices_tensor,)
                else:
                    mean_vec = torch.tensor(
                        gmm.means_[cluster_id],
                        dtype=torch.float32
                    )
                    pooled_embedding = torch.nn.functional.normalize(mean_vec, p=2, dim=-1)
                    list_pooled_embeddings.append(pooled_embedding)

            if not list_pooled_embeddings:
                pooled_embeddings = torch.zeros((0, embedding.size(1)), dtype=dtype, device=device)
            else:
                pooled_embeddings = torch.stack(list_pooled_embeddings, dim=0)

        pooled_embeddings = pooled_embeddings.to(device).to(dtype)

        return pooled_embeddings, cluster_id_to_indices
