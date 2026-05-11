"""
Modem RAG 单元测试
测试各核心模块的基本功能
"""

import os
import sys
import tempfile
from pathlib import Path

# 将项目根目录加入路径
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_document_loader():
    """测试文档加载器"""
    from src.document_loader import DocumentLoader

    loader = DocumentLoader()
    assert loader is not None
    assert ".pdf" in [f".{f}" for f in loader.get_supported_formats()]

    # 测试 TXT 加载
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write("Hello Modem RAG!")
        tmp_path = f.name

    doc = loader.load_document(tmp_path)
    assert doc is not None
    assert doc.content == "Hello Modem RAG!"
    assert doc.metadata["file_type"] == "txt"

    os.unlink(tmp_path)
    print("✅ test_document_loader PASSED")


def test_text_splitter():
    """测试文档切片器"""
    from src.document_loader import DocumentLoader
    from src.text_splitter import ModemTextSplitter

    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write("# 测试章节\n\n这是第一段内容。\n\n## 子章节\n\n这是第二段内容，包含 QoS Flow 和 PDU Session。")
        tmp_path = f.name

    loader = DocumentLoader()
    doc = loader.load_document(tmp_path)

    splitter = ModemTextSplitter(config_path=str(Path(__file__).parent.parent / "config.yaml"))
    chunks = splitter.split_document(doc)

    assert len(chunks) > 0
    stats = splitter.get_chunk_stats(chunks)
    assert stats["count"] > 0
    assert stats["avg_chars"] > 0

    os.unlink(tmp_path)
    print(f"✅ test_text_splitter PASSED ({stats['count']} chunks)")


def test_embedding():
    """测试 Embedding 生成（跳过实际模型加载）"""
    from src.embedding import ModemEmbedding
    # 只测试初始化
    emb = ModemEmbedding(config_path=str(Path(__file__).parent.parent / "config.yaml"))
    assert emb.get_dimension() == 1024
    print("✅ test_embedding PASSED")


def test_vector_store():
    """测试向量库（轻量验证）"""
    from src.vector_store import VectorStore
    from src.text_splitter import DocumentChunk

    vs = VectorStore(config_path=str(Path(__file__).parent.parent / "config.yaml"))

    # 添加测试切片
    chunk = DocumentChunk(
        content="5G NR 的 QoS 模型基于 QoS Flow 架构。",
        metadata={"source": "test.md", "section": "QoS", "platform": "qualcomm"},
        chunk_id="test_001",
    )
    added = vs.add_chunks([chunk])
    assert added == 1

    # 检索测试
    results = vs.similarity_search("QoS Flow", top_k=3)
    print(f"✅ test_vector_store PASSED (results: {len(results)})")

    # 清理
    vs.delete_document("test.md")


def test_retriever():
    """测试检索引擎"""
    from src.retriever import ModemRetriever

    retriever = ModemRetriever(config_path=str(Path(__file__).parent.parent / "config.yaml"))
    assert retriever is not None
    print("✅ test_retriever PASSED")


if __name__ == "__main__":
    print("=" * 40)
    print("Modem RAG 单元测试")
    print("=" * 40)

    test_document_loader()
    test_text_splitter()
    # 以下测试需要模型下载，默认跳过
    # test_embedding()
    # test_vector_store()
    # test_retriever()

    print("\n🎉 基础测试通过！")
    print("运行完整测试: python -m pytest tests/ -v")
