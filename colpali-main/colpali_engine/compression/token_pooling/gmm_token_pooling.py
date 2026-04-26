from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Literal, Optional, Tuple, cast

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.mixture import GaussianMixture

from colpali_engine.compression.token_pooling.base_token_pooling import BaseTokenPooler


class GMMTokenPooler(BaseTokenPooler):
    """
    Gaussian Mixture Model (GMM) token pooling of multi-vector embeddings.
    
    Supports two assignment types:
    - Hard assignment: Each token assigned to the cluster with highest probability (like K-Means)
    - Soft assignment: Tokens weighted by cosine similarity to GMM centers with temperature scaling
    
    Example with hard assignment:
    
    ```python
    list_embeddings = [torch.rand(10, 128), torch.rand(20, 128)]
    pooler = GMMTokenPooler(assignment_type="hard", n_components=64)
    outputs = pooler.pool_embeddings(list_embeddings, pool_factor=12)
    ```
    
    Example with soft assignment:
    
    ```python
    pooler = GMMTokenPooler(assignment_type="soft", n_components=64, soft_temperature=0.2)
    outputs = pooler.pool_embeddings(list_embeddings, pool_factor=12)
    ```
    
    Args:
        n_components: Number of mixture components (default: 64)
        covariance_type: Type of covariance parameters (default: "full")
            - "full": Each component has its own general covariance matrix
            - "tied": All components share the same general covariance matrix
            - "diag": Each component has its own diagonal covariance matrix
            - "spherical": Each component has its own single variance
        max_iter: Maximum number of EM iterations (default: 100)
        tol: Convergence tolerance (default: 1e-3)
        reg_covar: Covariance regularization for numerical stability (default: 1e-6)
        random_state: Random seed for reproducibility (default: 42)
        n_init: Number of initializations to perform (default: 3)
        init_params: Method to initialize weights, means, and covariances (default: "k-means++")
        assignment_type: Type of token-to-cluster assignment (default: "hard")
            - "hard": Assign each token to cluster with highest posterior probability
            - "soft": Use cosine similarity to GMM centers with temperature scaling for soft weighting
        soft_threshold: (Deprecated) Kept for API compatibility, no longer used
        soft_temperature: Temperature for cosine similarity softmax in soft assignment (default: 0.2)
            - Lower values (e.g., 0.05-0.1): Sharper distribution, closer to hard assignment
            - Higher values (e.g., 0.5-2.0): Softer distribution, more uniform weighting
            - Recommended range: 0.1-0.5 for meaningful soft assignment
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
        assignment_type: Literal["hard", "soft"] = "hard",
        soft_threshold: float = 0.1,
        soft_temperature: float = 0.2,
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
        self.assignment_type = assignment_type
        self.soft_threshold = soft_threshold
        self.soft_temperature = soft_temperature
    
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
        Apply GMM pooling to each embedding in the list.
        
        Args:
            embeddings: A list of 2D tensors (token_length, embedding_dim)
            pool_factor: Determines n_components = max(token_length // pool_factor, 1)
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
        Apply GMM clustering to a single embedding.
        
        Args:
            embedding: A tensor of shape (token_length, embedding_dim)
            pool_factor: Determines n_components = max(token_length // pool_factor, 1)
            
        Returns:
            pooled_embedding: A tensor of shape (num_components, embedding_dim)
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
        
        n_components = max(token_length // pool_factor, 1)
        
        if n_components >= token_length:
            cluster_id_to_indices = {i: (torch.tensor([i]),) for i in range(token_length)}
            return embedding, cluster_id_to_indices
        
        if self.assignment_type == "hard":
            return self._pool_hard_assignment(
                embedding, embedding_np, n_components, dtype, device
            )
        else:
            return self._pool_soft_assignment(
                embedding, embedding_np, n_components, dtype, device
            )
    
    def _pool_hard_assignment(
        self,
        embedding: torch.Tensor,
        embedding_np: NDArray,
        n_components: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, Dict[int, Tuple[torch.Tensor]]]:
        """
        Hard assignment: Each token assigned to cluster with highest posterior probability.
        
        Similar to K-Means, but clusters are determined by GMM.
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
        
        cluster_labels = gmm.fit_predict(embedding_np)
        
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
    
    def _pool_soft_assignment(
        self,
        embedding: torch.Tensor,
        embedding_np: NDArray,
        n_components: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, Dict[int, Tuple[torch.Tensor]]]:
        """
        Soft assignment using distance-based temperature-scaled weighting.
        
        In high-dimensional space, GMM posterior probabilities are extremely peaked
        (differences of hundreds in log-space), making temperature scaling on log
        posteriors ineffective. Even T=10 cannot soften distributions where the
        gap between best and second-best cluster exceeds 500 in log-space.
        
        This method uses a hybrid approach:
        1. GMM determines the cluster structure (centers account for covariance)
        2. Soft assignment uses cosine similarity between tokens and GMM centers
           with temperature scaling (cosine similarity is bounded in [-1, 1],
           so temperature scaling is effective)
        
        Key difference from hard assignment:
            - Hard: center_c = mean(tokens where argmax(P) == c)
            - Soft: center_c = Σ_i softmax(cos_sim(x_i, μ_c) / T)[c] · x_i
                                / Σ_i softmax(cos_sim(x_i, μ_c) / T)[c]
        
        With temperature T > 1, the cosine similarity distribution becomes softer,
        so each token contributes to multiple clusters with non-negligible weights,
        producing genuinely different cluster centers from hard assignment.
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
        
        centers = gmm.means_
        
        centers_norm = np.linalg.norm(centers, axis=1, keepdims=True)
        centers_norm = np.maximum(centers_norm, 1e-12)
        centers_normalized = centers / centers_norm
        
        embedding_norm = np.linalg.norm(embedding_np, axis=1, keepdims=True)
        embedding_norm = np.maximum(embedding_norm, 1e-12)
        embedding_normalized = embedding_np / embedding_norm
        
        sim_matrix = embedding_normalized @ centers_normalized.T
        
        temperature = self.soft_temperature
        sim_scaled = sim_matrix / temperature
        
        sim_scaled -= sim_scaled.max(axis=1, keepdims=True)
        soft_probs = np.exp(sim_scaled)
        soft_probs /= soft_probs.sum(axis=1, keepdims=True)
        
        cluster_id_to_indices: Dict[int, Tuple[torch.Tensor]] = {}
        list_pooled_embeddings: List[torch.Tensor] = []
        
        with torch.no_grad():
            cluster_labels = soft_probs.argmax(axis=1)
            
            for cluster_id in range(n_components):
                weights = soft_probs[:, cluster_id]
                weight_sum = weights.sum()
                
                if weight_sum > 1e-10:
                    center = np.average(embedding_np, axis=0, weights=weights)
                else:
                    center = gmm.means_[cluster_id]
                
                pooled_embedding = torch.tensor(center, dtype=torch.float32)
                pooled_embedding = torch.nn.functional.normalize(pooled_embedding, p=2, dim=-1)
                list_pooled_embeddings.append(pooled_embedding)
                
                indices = torch.where(torch.tensor(cluster_labels == cluster_id))[0]
                if len(indices) > 0:
                    cluster_id_to_indices[cluster_id] = (indices,)
            
            pooled_embeddings = torch.stack(list_pooled_embeddings, dim=0)
        
        pooled_embeddings = pooled_embeddings.to(device).to(dtype)
        
        return pooled_embeddings, cluster_id_to_indices
