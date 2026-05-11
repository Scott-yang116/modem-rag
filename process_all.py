"""
批量处理所有文档到 chroma_db
使用 DocumentProcessor 实现增量处理
"""
import os
import sys
import time
from pathlib import Path

# 确保在项目根目录
project_root = Path(__file__).parent
os.chdir(project_root)
sys.path.insert(0, str(project_root))

# 加载 .env
from dotenv import load_dotenv
load_dotenv()

from loguru import logger
from src.document_processor import DocumentProcessor


def main():
    logger.info("=" * 60)
    logger.info("Modem RAG 文档向量化处理开始")
    logger.info("=" * 60)

    # 初始化文档处理器
    processor = DocumentProcessor(config_path="config.yaml")
    docs_root = "./docs"

    if not Path(docs_root).exists():
        logger.error(f"文档目录不存在：{docs_root}")
        return False

    # 增量处理文档
    logger.info(f"开始增量处理文档目录：{docs_root}")
    start = time.time()

    def progress_callback(done, total, message):
        """进度回调"""
        if total > 0:
            pct = done / total * 100
            elapsed = time.time() - start
            speed = done / elapsed if elapsed > 0 else 0
            remaining = (total - done) / speed if speed > 0 and total > done else 0
            print(f"\r  {message} | 进度：{done}/{total} ({pct:.1f}%) | {speed:.2f} 文档/秒 | 预计剩余：{remaining:.0f}s", end="", flush=True)
        else:
            print(f"\r  {message}", end="", flush=True)

    result = processor.process_incremental(
        docs_root=docs_root,
        progress_callback=progress_callback,
    )

    elapsed = time.time() - start
    print()  # 换行

    # 输出结果
    logger.info("=" * 60)
    logger.info("处理结果统计:")
    logger.info(f"  总文档数：{result.get('total_docs', 0)}")
    logger.info(f"  新增处理：{result.get('processed', 0)} 个文档")
    logger.info(f"  跳过未变：{result.get('skipped', 0)} 个文档")
    logger.info(f"  处理失败：{result.get('failed', 0)} 个文档")
    logger.info(f"  新增切片：{result.get('new_chunks', 0)} 个")
    logger.info(f"  总耗时：{elapsed:.1f}s")

    if result.get('error'):
        logger.error(f"错误：{result['error']}")
        return False

    logger.info("=" * 60)
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
