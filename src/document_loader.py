"""
文档加载模块
支持 PDF / Word / Markdown / TXT 格式文档的读取和解析
自动识别文档类型并提取元数据（来源/芯片平台/技术代际）
"""

import os
import re
from pathlib import Path
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field

from loguru import logger


# ============================================================
# 数据类型定义
# ============================================================
@dataclass
class Document:
    """统一的文档数据结构"""
    content: str                                          # 文档文本内容
    metadata: Dict[str, Any] = field(default_factory=dict) # 元数据
    source: str = ""                                      # 来源文件路径


# ============================================================
# 文档加载器
# ============================================================
class DocumentLoader:
    """
    文档加载器：支持 PDF/Word/Markdown/TXT 格式
    自动识别文档类型并提取元数据
    """

    # 芯片平台关键词映射
    PLATFORM_KEYWORDS = {
        "qualcomm": ["qualcomm", "高通", "qcom", "msm", "snapdragon", "骁龙"],
        "mtk":      ["mtk", "mediatek", "联发科", "天玑", "dimensity", "m80", "m70"],
    }

    # 技术代际关键词映射
    GEN_KEYWORDS = {
        "5G":   ["5g", "nr", "new radio", "5gs", "5g-core"],
        "4G":   ["4g", "lte", "lte-a", "lte-advanced", "e-utra"],
        "6G":   ["6g", "6gs", "next generation"],
    }

    def __init__(self, docs_root: str = "./docs"):
        """
        初始化文档加载器

        Args:
            docs_root: 文档根目录路径
        """
        self.docs_root = Path(docs_root)
        self.supported_extensions = {".pdf", ".docx", ".md", ".txt"}

    def load_document(self, file_path: str) -> Optional[Document]:
        """
        加载单个文档

        Args:
            file_path: 文档文件路径

        Returns:
            Document 对象，加载失败返回 None
        """
        path = Path(file_path)
        if not path.exists():
            logger.error(f"文件不存在: {file_path}")
            return None

        ext = path.suffix.lower()
        if ext not in self.supported_extensions:
            logger.warning(f"不支持的文档格式: {ext}")
            return None

        try:
            content = self._read_file(path, ext)
            if not content or not content.strip():
                logger.warning(f"文件内容为空: {file_path}")
                return None

            metadata = self._extract_metadata(path, content)
            doc = Document(
                content=content.strip(),
                metadata=metadata,
                source=str(path.relative_to(self.docs_root)).replace("\\", "/") if path.is_relative_to(self.docs_root) else str(path),
            )
            logger.info(f"文档加载成功: {doc.source} ({len(content)} chars)")
            return doc

        except Exception as e:
            logger.error(f"文档加载失败 {file_path}: {e}")
            return None

    def load_directory(self, directory: str = None) -> List[Document]:
        """
        加载目录下所有支持的文档

        Args:
            directory: 子目录路径，默认加载 docs_root 下所有

        Returns:
            Document 列表
        """
        search_root = self.docs_root
        if directory:
            search_root = self.docs_root / directory
            if not search_root.exists():
                logger.error(f"目录不存在: {search_root}")
                return []

        documents = []
        for ext in self.supported_extensions:
            for file_path in search_root.rglob(f"*{ext}"):
                doc = self.load_document(str(file_path))
                if doc:
                    documents.append(doc)

        logger.info(f"批量加载完成: {search_root} → {len(documents)} 个文档")
        return documents

    def get_supported_formats(self) -> List[str]:
        """返回支持的文档格式列表"""
        return [ext.lstrip(".") for ext in self.supported_extensions]

    # ============================================================
    # 内部方法
    # ============================================================

    def _read_file(self, path: Path, ext: str) -> str:
        """根据扩展名读取文件内容"""
        if ext == ".pdf":
            return self._read_pdf(path)
        elif ext == ".docx":
            return self._read_docx(path)
        elif ext == ".md":
            return self._read_markdown(path)
        elif ext == ".txt":
            return self._read_text(path)
        else:
            raise ValueError(f"不支持的格式: {ext}")

    def _read_pdf(self, path: Path) -> str:
        """读取 PDF 文件（支持受限制的 PDF，加密 PDF 返回空）"""
        from pypdf import PdfReader

        reader = PdfReader(str(path))

        # 处理加密/受限制的 PDF
        if reader.is_encrypted:
            try:
                result = reader.decrypt("")
                if result == 0:
                    logger.warning(f"PDF 已加密无法读取（跳过）: {path.name}")
                    return ""
            except Exception:
                logger.warning(f"PDF 解密失败（跳过）: {path.name}")
                return ""

        texts = []
        for page in reader.pages:
            try:
                text = page.extract_text()
                if text:
                    texts.append(text)
            except Exception:
                continue
        return "\n".join(texts)

    def _read_docx(self, path: Path) -> str:
        """读取 Word 文件"""
        from docx import Document as DocxDocument
        doc = DocxDocument(str(path))
        texts = []
        for para in doc.paragraphs:
            texts.append(para.text)
        # 提取表格
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text for cell in row.cells)
                texts.append(row_text)
        return "\n".join(texts)

    def _read_markdown(self, path: Path) -> str:
        """读取 Markdown 文件"""
        return path.read_text(encoding="utf-8")

    def _read_text(self, path: Path) -> str:
        """读取纯文本文件（自动检测编码）"""
        encodings = ["utf-8", "gbk", "gb2312", "utf-16"]
        for enc in encodings:
            try:
                return path.read_text(encoding=enc)
            except UnicodeDecodeError:
                continue
        # 兜底用 latin-1
        return path.read_text(encoding="latin-1")

    def _extract_metadata(self, path: Path, content: str) -> Dict[str, Any]:
        """
        从文件路径和内容中提取元数据

        提取字段:
          - file_name: 文件名
          - file_type: 文件扩展名
          - directory:  所在目录
          - platform:   芯片平台 (qualcomm/mtk/unknown)
          - tech_gen:   技术代际 (4G/5G/6G/unknown)
          - title:      文档标题（文件名或首行）
        """
        metadata = {
            "file_name": path.name,
            "file_type": path.suffix.lower().lstrip("."),
            "directory": str(path.parent.relative_to(self.docs_root)).replace("\\", "/") if path.is_relative_to(self.docs_root) else str(path.parent),
            "platform":  self._detect_platform(path, content),
            "tech_gen":  self._detect_tech_gen(content),
            "title":     self._extract_title(path, content),
        }
        return metadata

    def _detect_platform(self, path: Path, content: str) -> str:
        """检测芯片平台"""
        # 优先根据目录判断
        path_str = str(path).lower()
        if "qualcomm" in path_str or "qcom" in path_str:
            return "qualcomm"
        if "mtk" in path_str or "mediatek" in path_str:
            return "mtk"

        # 根据内容关键词判断
        content_lower = content.lower()[:5000]  # 取前 5000 字符
        for platform, keywords in self.PLATFORM_KEYWORDS.items():
            if any(kw in content_lower for kw in keywords):
                return platform
        return "unknown"

    def _detect_tech_gen(self, content: str) -> str:
        """检测技术代际"""
        content_lower = content.lower()[:3000]
        # 按优先级从高到低检测
        for gen in ["6G", "5G", "4G"]:
            if any(kw in content_lower for kw in self.GEN_KEYWORDS[gen]):
                return gen
        return "unknown"

    def _extract_title(self, path: Path, content: str) -> str:
        """提取文档标题"""
        # 优先用文件名（不含扩展名）
        title = path.stem
        # 对于 md 文件，尝试提取第一个 # 标题
        if path.suffix.lower() == ".md":
            match = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
            if match:
                return match.group(1).strip()
        return title
