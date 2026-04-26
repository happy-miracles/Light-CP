from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Literal, Optional, Tuple, cast

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.mixture import GaussianMixture

from colpali_engine.compression.token_pooling.base_token_pooling import BaseTokenPooler


class GMMWeightedTokenPooler(BaseTokenPooler):
    """
    GMM token pooling with probability-weighted aggregation within each cluster.

    Same as GMM-Hard in the assignment phase (each token assigned to its
    highest-probability cluster via argmax), but differs in the aggregation
    phase: instead of equal-weight average, uses posterior probability as
    the weight for each token.

    Key difference from GMM-Hard:
        - Hard:  center_c = mean(tokens where argmax(P) == c)
        - Weighted: center_c = Σ_i P(c|x_i) · x_i / Σ_i P(c|x_i)
                    for tokens where argmax(P) == c

    This naturally down-weights boundary tokens (low P(c|x)) and up-weights
    core tokens (high P(c|x)), providing a "soft denoising" effect without
    any extra hyperparameters.

    Example:

    ```python
    list_embeddings = [torch.rand(10, 128), torch.rand(20, 128)]
    pooler = GMMWeightedTokenPooler(n_components=64)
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

        return self._pool_weighted_assignment(
            embedding, embedding_np, n_components, dtype, device
        )

    def _pool_weighted_assignment(
        self,
        embedding: torch.Tensor,
        embedding_np: NDArray,
        n_components: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, Dict[int, Tuple[torch.Tensor]]]:
        """
        Probability-weighted aggregation within hard-assigned clusters.

        Assignment: same as GMM-Hard (argmax of posterior probabilities)
        Aggregation: weighted by posterior probability P(c|x) instead of equal weight

        This is equivalent to a sparse version of the EM M-step:
        only the highest-probability cluster for each token contributes,
        but the contribution is weighted by how confident the assignment is.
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
        cluster_labels = posterior_probs.argmax(axis=1)

        cluster_id_to_indices: Dict[int, Tuple[torch.Tensor]] = {}
        list_pooled_embeddings: List[torch.Tensor] = []

        with torch.no_grad():
            for cluster_id in range(n_components):
                cluster_indices = cast(
                    Tuple[torch.Tensor],
                    torch.where(torch.tensor(cluster_labels == cluster_id)),
                )
                cluster_id_to_indices[cluster_id] = cluster_indices

                if cluster_indices[0].numel() > 0:
                    mask = cluster_labels == cluster_id
                    member_embeddings = embedding_np[mask]
                    member_probs = posterior_probs[mask, cluster_id]

                    prob_sum = member_probs.sum()
                    if prob_sum > 1e-10:
                        center = np.average(member_embeddings, axis=0, weights=member_probs)
                    else:
                        center = member_embeddings.mean(axis=0)

                    pooled_embedding = torch.tensor(center, dtype=torch.float32)
                    pooled_embedding = torch.nn.functional.normalize(pooled_embedding, p=2, dim=-1)
                    list_pooled_embeddings.append(pooled_embedding)

            if not list_pooled_embeddings:
                pooled_embeddings = torch.zeros((0, embedding.size(1)), dtype=dtype, device=device)
            else:
                pooled_embeddings = torch.stack(list_pooled_embeddings, dim=0)

        pooled_embeddings = pooled_embeddings.to(device).to(dtype)

        return pooled_embeddings, cluster_id_to_indices
