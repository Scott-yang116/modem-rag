"""
文档处理模块
支持增量处理、单个文档处理、删除文档等功能
基于文件 hash 实现增量更新
"""

import hashlib
import os
from pathlib import Path
from typing import List, Optional, Dict, Any

from loguru import logger

from src.document_loader import DocumentLoader
from src.text_splitter import ModemTextSplitter, DocumentChunk
from src.vector_store import VectorStore


class DocumentProcessor:
    """
    文档处理器

    支持：
    - process_single: 处理单个文档
    - process_incremental: 增量处理（基于文件 hash）
    - remove_document: 从向量库删除指定文档
    - get_processed_list: 获取已处理文档列表
    """

    def __init__(self, config_path: str = "config.yaml"):
        """
        初始化文档处理器

        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path
        self.vector_store = VectorStore(config_path=config_path)
        self.text_splitter = ModemTextSplitter(config_path=config_path)

    def _calculate_file_hash(self, file_path: str) -> str:
        """
        计算文件 MD5 hash

        Args:
            file_path: 文件路径

        Returns:
            文件 hash 字符串
        """
        hash_md5 = hashlib.md5()
        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
            return hash_md5.hexdigest()
        except Exception as e:
            logger.error(f"计算文件 hash 失败：{file_path}, 错误：{e}")
            return ""

    def _get_all_source_paths(self) -> List[str]:
        """
        获取向量库中所有已处理的文档来源路径

        Returns:
            来源路径列表
        """
        return self.vector_store.get_all_sources()

    def process_single(self, file_path: str) -> bool:
        """
        处理单个文档

        Args:
            file_path: 文档文件路径

        Returns:
            是否成功
        """
        try:
            file_path = str(Path(file_path).resolve())
            logger.info(f"开始处理单个文档：{file_path}")

            # 计算文件 hash
            file_hash = self._calculate_file_hash(file_path)
            if not file_hash:
                logger.error("无法计算文件 hash")
                return False

            # 加载文档
            loader = DocumentLoader()
            doc = loader.load_document(file_path)
            if not doc:
                logger.warning(f"文档加载为空：{file_path}")
                return False

            # 在元数据中添加文件 hash
            doc.metadata["file_hash"] = file_hash

            # 切片
            chunks = self.text_splitter.split_document(doc)
            if not chunks:
                logger.warning(f"文档切片为空：{file_path}")
                return False

            # 为每个 chunk 添加 file_hash 元数据
            for chunk in chunks:
                chunk.metadata["file_hash"] = file_hash

            # 存储到向量库
            added = self.vector_store.add_chunks(chunks)
            logger.info(f"单个文档处理完成：{file_path} → {added} 个切片")
            return True

        except Exception as e:
            logger.error(f"处理单个文档失败：{file_path}, 错误：{e}")
            return False

    def process_incremental(
        self,
        docs_root: str,
        progress_callback=None,
    ) -> Dict[str, Any]:
        """
        增量处理文档（只处理新增或修改的文档）

        Args:
            docs_root: 文档目录路径
            progress_callback: 可选进度回调 fn(done, total, message)

        Returns:
            处理结果统计
        """
        try:
            docs_root = str(Path(docs_root).resolve())
            logger.info(f"开始增量处理文档目录：{docs_root}")

            if progress_callback:
                progress_callback(0, 1, "扫描文档目录...")

            # 1. 获取已处理文档的 hash 映射
            existing_sources = self._get_all_source_paths()
            existing_hashes = {}
            for source in existing_sources:
                # 从向量库获取该 source 的 file_hash
                # 这里通过查询第一个 chunk 的元数据获取
                results = self.vector_store.similarity_search(
                    query=".",  # 任意查询，只为了获取元数据
                    top_k=1,
                    filter={"source": source},
                )
                if results and results[0].get("metadata", {}).get("file_hash"):
                    existing_hashes[source] = results[0]["metadata"]["file_hash"]

            # 2. 扫描文档目录
            loader = DocumentLoader(docs_root=docs_root)
            documents = loader.load_directory()
            if not documents:
                logger.warning("未找到支持的文档文件")
                return {"processed": 0, "skipped": 0, "failed": 0}

            total_docs = len(documents)
            processed_count = 0
            skipped_count = 0
            failed_count = 0
            new_chunks_count = 0

            if progress_callback:
                progress_callback(0, total_docs, f"开始处理 {total_docs} 个文档...")

            # 3. 逐个处理文档
            for i, doc in enumerate(documents):
                source_path = doc.metadata.get("source", "")
                current_hash = self._calculate_file_hash(source_path)

                # 检查是否需要处理
                if source_path in existing_hashes:
                    if existing_hashes[source_path] == current_hash:
                        # hash 相同，跳过
                        skipped_count += 1
                        logger.debug(f"跳过未变更文档：{source_path}")
                        if progress_callback:
                            progress_callback(
                                i + 1, total_docs, f"跳过：{Path(source_path).name}"
                            )
                        continue

                # 4. 处理文档
                try:
                    if progress_callback:
                        progress_callback(
                            i + 1, total_docs, f"处理：{Path(source_path).name}"
                        )

                    # 添加 file_hash 到元数据
                    doc.metadata["file_hash"] = current_hash

                    # 切片
                    chunks = self.text_splitter.split_document(doc)
                    if not chunks:
                        logger.warning(f"文档切片为空：{source_path}")
                        failed_count += 1
                        continue

                    # 为每个 chunk 添加 file_hash
                    for chunk in chunks:
                        chunk.metadata["file_hash"] = current_hash
                        chunk.metadata["source"] = source_path

                    # 存储到向量库
                    added = self.vector_store.add_chunks(chunks)
                    new_chunks_count += added
                    processed_count += 1
                    logger.info(
                        f"处理文档 [{i+1}/{total_docs}]: {Path(source_path).name} "
                        f"→ {added} 个切片"
                    )

                except Exception as e:
                    logger.error(f"处理文档失败：{source_path}, 错误：{e}")
                    failed_count += 1

            result = {
                "processed": processed_count,
                "skipped": skipped_count,
                "failed": failed_count,
                "new_chunks": new_chunks_count,
                "total_docs": total_docs,
            }
            logger.info(
                f"增量处理完成：{processed_count} 新增，{skipped_count} 跳过，"
                f"{failed_count} 失败，{new_chunks_count} 新切片"
            )
            return result

        except Exception as e:
            logger.error(f"增量处理失败：{e}")
            return {
                "processed": 0,
                "skipped": 0,
                "failed": 1,
                "new_chunks": 0,
                "error": str(e),
            }

    def remove_document(self, source: str) -> int:
        """
        从向量库删除指定文档

        Args:
            source: 文档来源路径

        Returns:
            删除的切片数量
        """
        try:
            logger.info(f"删除文档：{source}")
            deleted = self.vector_store.delete_document(source)
            logger.info(f"删除完成：{source} → {deleted} 个切片")
            return deleted
        except Exception as e:
            logger.error(f"删除文档失败：{source}, 错误：{e}")
            return 0

    def get_processed_list(self) -> List[Dict[str, Any]]:
        """
        获取已处理文档列表

        Returns:
            [{"source": str, "file_hash": str, "chunk_count": int}, ...]
        """
        try:
            sources = self._get_all_source_paths()
            result = []

            for source in sources:
                # 查询该 source 的所有 chunks
                results = self.vector_store.similarity_search(
                    query=".",
                    top_k=1000,  # 假设单个文档不超过 1000 个切片
                    filter={"source": source},
                )

                if results:
                    file_hash = results[0].get("metadata", {}).get("file_hash", "")
                    result.append(
                        {
                            "source": source,
                            "file_hash": file_hash,
                            "chunk_count": len(results),
                        }
                    )

            # 按来源路径排序
            result.sort(key=lambda x: x["source"])
            return result

        except Exception as e:
            logger.error(f"获取已处理列表失败：{e}")
            return []
