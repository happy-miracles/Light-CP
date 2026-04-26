from typing import List, Optional, Union
import torch
from PIL import Image

from colpali_engine.models.qwen2.colqwen2.processing_colqwen2 import ColQwen2Processor


class LightColQwen2Processor(ColQwen2Processor):
    """
    Light-ColQwen2 处理器
    
    继承自 ColQwen2Processor，添加了处理聚类后 embeddings 的方法
    """
    
    def score_multi_vector(
        self,
        query_embeddings: torch.Tensor,
        document_embeddings: torch.Tensor,
        scores_per_page: Optional[bool] = False,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """
        计算查询和文档的多向量相似度分数
        
        支持聚类后的文档 embeddings（64 tokens）与查询 embeddings（768 tokens）的匹配
        
        Args:
            query_embeddings: (batch_size, query_tokens, dim) 查询嵌入
            document_embeddings: (batch_size, doc_tokens, dim) 文档嵌入（可能是 64 或 768 tokens）
            scores_per_page: 是否每页返回单独的分数
        
        Returns:
            scores: (batch_size,) 或 List[(batch_size,)] 相似度分数
        """
        # ColBERT-style late interaction
        # 计算每个 query token 与所有 doc token 的最大相似度
        # 注意：einsum 在 float16 下可能有问题，先转换为 float32
        orig_dtype = query_embeddings.dtype
        if query_embeddings.dtype == torch.float16:
            query_embeddings = query_embeddings.float()
            document_embeddings = document_embeddings.float()
        
        similarity_matrix = torch.einsum("bnd,bsd->bns", query_embeddings, document_embeddings)
        max_similarities, _ = similarity_matrix.max(dim=2)  # (batch_size, query_tokens)
        
        # 对所有 query token 求和得到最终分数
        scores = max_similarities.sum(dim=1)  # (batch_size,)
        
        # 恢复原始数据类型
        if orig_dtype == torch.float16:
            scores = scores.half()
        
        if scores_per_page:
            return [score for score in scores]
        
        return scores
    
    def process_images(
        self,
        images: List[Image.Image],
        **kwargs
    ):
        """
        处理图像列表为模型输入
        
        Args:
            images: PIL 图像列表
            **kwargs: 传递给父类的参数
        
        Returns:
            模型输入字典
        """
        return super().process_images(images, **kwargs)
    
    def process_queries(
        self,
        queries: List[str],
        **kwargs
    ):
        """
        处理查询文本为模型输入
        
        Args:
            queries: 查询文本列表
            **kwargs: 传递给父类的参数
        
        Returns:
            模型输入字典
        """
        return super().process_queries(queries, **kwargs)
