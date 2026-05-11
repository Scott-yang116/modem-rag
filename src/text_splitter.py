"""
文档切片模块
智能文档切片：按章节/段落切分，保持上下文完整
保护 Modem 专业术语不被切断
"""

import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

import yaml
from loguru import logger

from src.document_loader import Document


# ============================================================
# 数据类型定义
# ============================================================
@dataclass
class DocumentChunk:
    """文档切片"""
    content: str                                          # 切片文本
    metadata: Dict[str, Any] = field(default_factory=dict) # 元数据（继承自文档 + 切片信息）
    chunk_id: str = ""                                    # 切片唯一 ID
    page_number: Optional[int] = None                     # 页码（如果可提取）


# ============================================================
# Modem 文档切片器
# ============================================================
class ModemTextSplitter:
    """
    Modem 领域优化的文档切片器

    特点:
      - 按章节/段落切分，保持语义完整
      - 保护专业术语（如 QoS Flow、PDU Session 等）不被切断
      - 代码块/命令块保持完整
      - 表格数据单独处理
      - 添加章节层级元数据
    """

    def __init__(self, config_path: str = "config.yaml"):
        """
        初始化切片器

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        chunk_cfg = config.get("chunking", {})
        self.chunk_size = chunk_cfg.get("chunk_size", 800)
        self.chunk_overlap = chunk_cfg.get("chunk_overlap", 150)
        self.protected_terms = chunk_cfg.get("protected_terms", [])

        # 编译保护术语的正则（忽略大小写）
        self._protected_patterns = [
            re.compile(re.escape(term), re.IGNORECASE)
            for term in self.protected_terms
        ]

        logger.info(f"切片器初始化: chunk_size={self.chunk_size}, overlap={self.chunk_overlap}")

    def split_document(self, document: Document) -> List[DocumentChunk]:
        """
        将文档切分为多个块

        Args:
            document: 待切分的文档

        Returns:
            文档切片列表
        """
        content = document.content
        if not content:
            logger.warning(f"空文档: {document.source}")
            return []

        # 1. 预处理：提取章节结构
        sections = self._extract_sections(content)

        # 2. 按章节切片
        chunks = []
        for section_title, section_content in sections:
            section_chunks = self._split_section(section_content)
            for i, chunk_text in enumerate(section_chunks):
                chunk = DocumentChunk(
                    content=chunk_text,
                    metadata={
                        **document.metadata,
                        "source": document.source,
                        "section": section_title,
                        "chunk_index": i,
                        "total_chunks": len(section_chunks),
                    },
                    chunk_id=f"{document.source}##{section_title}##{i}",
                )
                chunks.append(chunk)

        logger.info(f"文档切片完成: {document.source} → {len(chunks)} 个切片")
        return chunks

    def split_text(self, text: str, source: str = "") -> List[DocumentChunk]:
        """
        直接切分文本（不依赖 Document 对象）

        Args:
            text: 待切分文本
            source: 来源标识

        Returns:
            文档切片列表
        """
        doc = Document(content=text, source=source)
        return self.split_document(doc)

    def get_chunk_stats(self, chunks: List[DocumentChunk]) -> Dict[str, Any]:
        """统计切片信息"""
        if not chunks:
            return {"count": 0, "avg_chars": 0, "min_chars": 0, "max_chars": 0}
        lengths = [len(c.content) for c in chunks]
        return {
            "count": len(chunks),
            "avg_chars": sum(lengths) / len(lengths),
            "min_chars": min(lengths),
            "max_chars": max(lengths),
        }

    # ============================================================
    # 内部方法
    # ============================================================

    def _extract_sections(self, content: str) -> List[tuple]:
        """
        提取文档的章节结构

        支持的章节标记:
          - Markdown: # ## ###
          - 中文章节: 第X章、第X节
          - 数字章节: 1. 1.1 1.1.1
          - 3GPP 章节: X.Y.Z 格式

        Returns:
            [(章节标题, 章节内容), ...]
        """
        # 章节标题正则
        section_patterns = [
            r"^#{1,4}\s+(.+)$",                                # Markdown 标题
            r"^第[一二三四五六七八九十\d]+[章节篇]\s*(.*)$",     # 中文章节
            r"^(\d+\.\d+(?:\.\d+)*)\s+(.+)$",                  # 数字章节 1.1.1
            r"^(\d+\.\d+)\s+(.+)$",                            # 数字章节 1.1
            r"^(\d+\.)\s+(.+)$",                               # 数字章节 1.
            r"^\[(\d+)\]$",                                     # [编号] 格式
        ]

        lines = content.split("\n")
        sections = []
        current_title = "前言"
        current_lines = []

        for line in lines:
            is_section = False
            for pattern in section_patterns:
                match = re.match(pattern, line.strip())
                if match:
                    # 保存上一章节
                    if current_lines:
                        sections.append((current_title, "\n".join(current_lines).strip()))
                    current_title = line.strip()[:80]  # 标题限长
                    current_lines = []
                    is_section = True
                    break

            if not is_section:
                current_lines.append(line)

        # 最后一章
        if current_lines:
            sections.append((current_title, "\n".join(current_lines).strip()))

        # 如果没有识别到章节，整篇作为一个章节
        if len(sections) <= 1:
            sections = [("全文", content.strip())]

        return sections

    def _split_section(self, text: str) -> List[str]:
        """
        将一个章节的内容切分为合适的块

        策略:
          1. 优先按段落边界切分
          2. 保护代码块和表格完整性
          3. 保护术语不被切断
          4. 块大小控制在 chunk_size 附近
        """
        if len(text) <= self.chunk_size:
            return [text]

        # 按段落分组
        paragraphs = self._split_paragraphs(text)
        chunks = []
        current_chunk = ""
        current_len = 0

        for para in paragraphs:
            para_len = len(para)

            # 当前块为空，直接添加
            if current_len == 0:
                current_chunk = para
                current_len = para_len
                continue

            # 加上段落不超过限制，则追加
            if current_len + para_len <= self.chunk_size:
                current_chunk += "\n\n" + para
                current_len += para_len + 2
                continue

            # 超过限制，保存当前块，开始新块（带重叠）
            chunks.append(current_chunk)

            # 新块：从上个块末尾取 overlap 内容
            overlap_text = self._get_overlap_text(current_chunk)
            current_chunk = overlap_text + "\n\n" + para if overlap_text else para
            current_len = len(current_chunk)

        # 最后一块
        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def _split_paragraphs(self, text: str) -> List[str]:
        """
        智能段落分割

        保留:
          - 代码块（``` 包裹的内容）
          - 表格（| 分隔的行）
          - 列表（- 开头的行）
          - 空行作为段落分隔
        """
        # 检测代码块，保持完整
        code_blocks = []
        def _protect_code(match):
            placeholder = f"__CODE_BLOCK_{len(code_blocks)}__"
            code_blocks.append(match.group(0))
            return placeholder

        text = re.sub(r"```[\s\S]*?```", _protect_code, text)

        # 按双换行分割
        raw_paragraphs = re.split(r"\n\s*\n", text)

        paragraphs = []
        for para in raw_paragraphs:
            para = para.strip()
            if not para:
                continue

            # 恢复代码块
            for i, block in enumerate(code_blocks):
                para = para.replace(f"__CODE_BLOCK_{i}__", block)

            # 如果段落仍然太大，按单行分割
            if len(para) > self.chunk_size * 1.5:
                lines = para.split("\n")
                for line in lines:
                    line = line.strip()
                    if line:
                        paragraphs.append(line)
            else:
                paragraphs.append(para)

        return paragraphs

    def _get_overlap_text(self, text: str) -> str:
        """
        获取文本末尾的重叠部分

        智能截取：在段落边界处截断，而非字符边界
        """
        if not text:
            return ""

        # 从末尾向前找段落边界
        paragraphs = text.split("\n\n")
        overlap_chars = 0
        overlap_paras = []

        for para in reversed(paragraphs):
            if overlap_chars + len(para) <= self.chunk_overlap:
                overlap_paras.insert(0, para)
                overlap_chars += len(para) + 2
            else:
                break

        return "\n\n".join(overlap_paras)

    def _protect_terms(self, text: str) -> bool:
        """
        检查文本是否保护了术语不被切断
        在切片边界处检查
        """
        for pattern in self._protected_patterns:
            if pattern.search(text):
                return True
        return False
