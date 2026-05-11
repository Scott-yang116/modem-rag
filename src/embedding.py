"""
Embedding 生成模块
使用 BGE-Large-ZH-v1.5 中文优化模型生成文本向量
本地运行，不依赖外部 API
"""

from typing import List, Optional
import yaml
from loguru import logger


class ModemEmbedding:
    """
    Embedding 生成器

    使用 BAAI/bge-large-zh-v1.5 模型
    针对中文技术文档优化，输出 1024 维向量
    """

    def __init__(self, config_path: str = "config.yaml"):
        """
        初始化 Embedding 模型

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        emb_cfg = config.get("embedding", {})
        self.model_name = emb_cfg.get("model", "BAAI/bge-large-zh-v1.5")
        self.dimension = emb_cfg.get("dimension", 1024)
        self.device = emb_cfg.get("device", "cpu")
        self.batch_size = emb_cfg.get("batch_size", 32)

        self._model = None
        logger.info(f"Embedding 初始化: model={self.model_name}, device={self.device}")

    @property
    def model(self):
        """延迟加载模型（首次使用时加载）"""
        if self._model is None:
            self._load_model()
        return self._model

    def _load_model(self):
        """加载 sentence-transformers 模型"""
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"正在加载 Embedding 模型: {self.model_name}")
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
            )
            logger.info("Embedding 模型加载成功")
        except Exception as e:
            logger.error(f"Embedding 模型加载失败: {e}")
            raise

    def embed_texts(self, texts: List[str], progress_callback=None) -> List[List[float]]:
        """
        批量生成文本向量

        Args:
            texts: 文本列表
            progress_callback: 可选进度回调 fn(batch_done, total)

        Returns:
            float 向量列表，每个向量维度为 self.dimension
        """
        if not texts:
            return []

        try:
            # BGE 模型需要添加前缀以获得更好的检索效果
            prefixed_texts = [f"为这个句子生成表示以用于检索相关文章：{t}" if t else t for t in texts]

            # 手动分批编码，支持进度回调
            all_embeddings = []
            total = len(prefixed_texts)
            batch_size = min(self.batch_size, total)

            # 首次调用 encode 会触发模型加载，先 warmup 一小批
            all_embeddings.extend(self.model.encode(
                prefixed_texts[:1],
                batch_size=1,
                normalize_embeddings=True,
            ).tolist())
            if progress_callback:
                progress_callback(1, total)

            # 分批处理剩余文本
            for i in range(1, total, batch_size):
                batch = prefixed_texts[i:i + batch_size]
                batch_emb = self.model.encode(
                    batch,
                    batch_size=batch_size,
                    normalize_embeddings=True,
                )
                all_embeddings.extend(batch_emb.tolist())
                if progress_callback:
                    progress_callback(min(i + batch_size, total), total)

            logger.debug(f"生成 {len(texts)} 个向量，维度 {len(all_embeddings[0])}")
            return all_embeddings

        except Exception as e:
            logger.error(f"向量生成失败: {e}")
            raise

    def embed_query(self, text: str) -> List[float]:
        """
        生成查询文本的向量（不加前缀）

        Args:
            text: 查询文本

        Returns:
            查询向量
        """
        if not text:
            return []

        try:
            embedding = self.model.encode(
                text,
                normalize_embeddings=True,
            )
            return embedding.tolist()

        except Exception as e:
            logger.error(f"查询向量生成失败: {e}")
            raise

    def get_dimension(self) -> int:
        """返回向量维度"""
        return self.dimension
