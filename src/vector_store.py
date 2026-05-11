"""
向量库管理模块
基于 ChromaDB 的本地持久化向量数据库
支持增/删/查/批量操作
"""

import os
import hashlib
from typing import List, Optional, Dict, Any
import yaml
from loguru import logger
import chromadb
from chromadb.config import Settings

from src.embedding import ModemEmbedding
from src.text_splitter import DocumentChunk


class VectorStore:
    """
    向量库管理器

    基于 ChromaDB 实现本地持久化存储
    自动管理集合的创建、更新和查询
    """

    def __init__(self, config_path: str = "config.yaml"):
        """
        初始化向量库

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        vs_cfg = config.get("vector_store", {})
        self.persist_directory = vs_cfg.get("persist_directory", "./chroma_db")
        self.collection_name = vs_cfg.get("collection_name", "modem_knowledge")
        self.top_k = vs_cfg.get("top_k", 5)

        # 确保持久化目录存在
        os.makedirs(self.persist_directory, exist_ok=True)

        # 初始化 ChromaDB 客户端
        self._client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )

        # 初始化 BGE Embedding 模型（手动传入向量）
        self._embedder = ModemEmbedding(config_path)

        # 获取或创建集合
        self._collection = self._get_or_create_collection()

        logger.info(f"向量库初始化完成：{self.persist_directory}/{self.collection_name}")

    def add_chunks(self, chunks: List[DocumentChunk], progress_callback=None) -> int:
        """
        添加文档切片到向量库（自动去重）
        使用 BGE 模型生成向量后传入 ChromaDB

        Args:
            chunks: 文档切片列表
            progress_callback: 可选进度回调 fn(done, total)

        Returns:
            新增数量
        """
        if not chunks:
            return 0

        # 检查已存在的 ID，跳过重复
        existing_ids = set()
        try:
            existing = self._collection.get(limit=self._collection.count())
            if existing and existing["ids"]:
                existing_ids = set(existing["ids"])
        except Exception:
            pass

        new_chunks = [c for c in chunks if c.chunk_id not in existing_ids]
        if not new_chunks:
            logger.info("无新增切片（全部已存在）")
            return 0

        # 准备批量数据
        ids = []
        texts = []
        metadatas = []

        for chunk in new_chunks:
            ids.append(chunk.chunk_id)
            texts.append(chunk.content)
            metadatas.append(self._flatten_metadata(chunk.metadata))

        # 使用 BGE 模型预计算向量
        logger.info(f"正在为 {len(new_chunks)} 个切片生成 BGE 向量...")
        embeddings = self._embedder.embed_texts(texts, progress_callback=progress_callback)

        # 批量添加（传入预计算向量，避免 ChromaDB 下载内置模型）
        try:
            self._collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )
            logger.info(f"向量库新增 {len(new_chunks)} 个切片")
            return len(new_chunks)

        except Exception as e:
            logger.error(f"向量库添加失败：{e}")
            raise

    def similarity_search(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter: Optional[Dict[str, Any]] = None,
        score_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        向量相似度检索

        Args:
            query: 查询文本
            top_k: 返回数量，默认使用配置值
            filter: 元数据过滤条件
            score_threshold: 相似度阈值

        Returns:
            [{"chunk_id": str, "content": str, "metadata": dict, "score": float}, ...]
        """
        k = top_k or self.top_k
        threshold = score_threshold or 0.0

        try:
            # 使用 BGE 生成查询向量
            query_embedding = self._embedder.embed_query(query)

            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                where=filter,
            )

            if not results or not results["ids"] or not results["ids"][0]:
                return []

            # 整理结果
            items = []
            for i in range(len(results["ids"][0])):
                score = 1.0 - (results["distances"][0][i] if results.get("distances") else 0)
                if score < threshold:
                    continue

                items.append({
                    "chunk_id": results["ids"][0][i],
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i] if results.get("metadatas") else {},
                    "score": round(score, 4),
                })

            # 按相似度排序
            items.sort(key=lambda x: x["score"], reverse=True)
            logger.debug(f"检索完成：query='{query[:50]}...' → {len(items)} 结果")
            return items

        except Exception as e:
            logger.error(f"向量检索失败：{e}")
            return []

    def keyword_search(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        关键词检索（基于 BGE 向量 + where_document 文本过滤）

        Args:
            query: 关键词
            top_k: 返回数量
            filter: 元数据过滤条件

        Returns:
            检索结果列表
        """
        k = top_k or self.top_k
        try:
            # 使用 BGE 生成查询向量
            query_embedding = self._embedder.embed_query(query)

            # 使用 where_document 进行关键词匹配
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                where=filter,
                where_document={"$contains": query},
            )

            if not results or not results["ids"] or not results["ids"][0]:
                return []

            items = []
            for i in range(len(results["ids"][0])):
                score = 1.0 - (results["distances"][0][i] if results.get("distances") else 0)
                items.append({
                    "chunk_id": results["ids"][0][i],
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i] if results.get("metadatas") else {},
                    "score": round(score, 4),
                })

            items.sort(key=lambda x: x["score"], reverse=True)
            return items

        except Exception as e:
            logger.error(f"关键词检索失败：{e}")
            return []

    def delete_document(self, source: str) -> int:
        """
        删除指定来源文档的所有切片

        Args:
            source: 文档来源路径

        Returns:
            删除数量
        """
        try:
            result = self._collection.delete(where={"source": source})
            count = len(result) if result else 0
            logger.info(f"删除文档切片：{source} → {count} 个")
            return count
        except Exception as e:
            logger.error(f"删除失败：{e}")
            return 0

    def remove_by_source(self, source_path: str) -> int:
        """
        根据来源路径删除文档（别名，兼容旧代码）

        Args:
            source_path: 文档来源路径

        Returns:
            删除数量
        """
        return self.delete_document(source_path)

    def get_all_sources(self) -> List[str]:
        """获取向量库中所有唯一的文档来源路径"""
        try:
            count = self._collection.count()
            if count == 0:
                return []

            all_data = self._collection.get(limit=count)
            if not all_data or not all_data.get("metadatas"):
                return []

            sources = set()
            for metadata in all_data["metadatas"]:
                if metadata and isinstance(metadata, dict):
                    src = metadata.get("source")
                    if src and isinstance(src, str):
                        sources.add(src)

            return sorted(sources)

        except Exception as e:
            logger.error(f"获取所有来源失败：{e}")
            return []

    def get_stats(self) -> Dict[str, Any]:
        """获取向量库统计信息"""
        try:
            count = self._collection.count()
            sample = None
            total_documents = 0
            if count > 0:
                sources = self.get_all_sources()
                total_documents = len(sources)
                # 取一条作为 sample
                result = self._collection.get(limit=1)
                if result and result.get("metadatas") and result["metadatas"]:
                    sample = result["metadatas"][0]

            logger.info(f"get_stats: chunks={count}, docs={total_documents}")

            return {
                "total_chunks": count,
                "total_documents": total_documents,
                "collection_name": self.collection_name,
                "persist_directory": self.persist_directory,
                "sample_metadata": sample,
            }

        except Exception as e:
            logger.error(f"获取统计失败：{e}")
            return {"total_chunks": 0, "error": str(e)}

    def clear(self) -> bool:
        """清空向量库"""
        try:
            self._client.delete_collection(self.collection_name)
            self._collection = self._get_or_create_collection()
            logger.warning("向量库已清空")
            return True
        except Exception as e:
            logger.error(f"清空向量库失败：{e}")
            return False

    # ============================================================
    # 内部方法
    # ============================================================

    def _get_or_create_collection(self):
        """获取或创建 ChromaDB 集合"""
        try:
            return self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},  # 余弦相似度
            )
        except Exception as e:
            logger.error(f"集合操作失败：{e}")
            raise

    def _flatten_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        展平嵌套元数据（ChromaDB 不支持嵌套字典）
        """
        flat = {}
        for key, value in metadata.items():
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    flat[f"{key}_{sub_key}"] = str(sub_value) if not isinstance(sub_value, (str, int, float, bool)) else sub_value
            elif isinstance(value, (list, tuple)):
                flat[key] = ",".join(str(v) for v in value)
            else:
                flat[key] = value if isinstance(value, (str, int, float, bool)) else str(value)
        return flat
