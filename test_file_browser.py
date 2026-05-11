"""
文件浏览器功能测试 — 验证路径一致性 & 计数逻辑
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

# 将项目根目录加入路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.web_ui import scan_docs_directory


def collect_paths(tree):
    """从目录树中收集所有文件路径"""
    paths = []
    def _collect(t):
        for f in t.get("files", []):
            paths.append(f["path"])
        for d in t.get("dirs", {}).values():
            _collect(d)
    _collect(tree)
    return paths


class TestScanDocsDirectory(unittest.TestCase):
    """测试 scan_docs_directory 路径正确性"""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        # 根目录文件
        (self.tmpdir / "root_file1.txt").write_text("txt1")
        (self.tmpdir / "root_file2.txt").write_text("txt2")
        # 不支持格式（应被过滤）
        (self.tmpdir / "image.png").write_text("png")
        # 子目录
        subdir = self.tmpdir / "3gpp"
        subdir.mkdir()
        (subdir / "TS_38_300.txt").write_text("3gpp spec")
        (subdir / "TS_38_301.txt").write_text("3gpp docx")
        # 子目录下的 .hidden 文件（应被忽略）
        (subdir / ".hidden.txt").write_text("hidden")
        # 嵌套子目录
        subdir2 = self.tmpdir / "qualcomm"
        subdir2.mkdir()
        (subdir2 / "chip_spec.txt").write_text("qualcomm chip")
        # 深层嵌套
        subdir3 = subdir2 / "internal"
        subdir3.mkdir()
        (subdir3 / "deep_file.txt").write_text("deep nested")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir)

    def test_scan_root_files_have_relative_paths(self):
        """根目录文件的 path 应该是文件名（不含目录前缀）"""
        tree = scan_docs_directory(str(self.tmpdir))
        file_paths = [f["path"] for f in tree["files"]]
        self.assertIn("root_file1.txt", file_paths)
        self.assertIn("root_file2.txt", file_paths)

    def test_scan_subdir_files_have_prefixed_paths(self):
        """子目录文件的 path 应该包含子目录前缀（正斜杠）"""
        tree = scan_docs_directory(str(self.tmpdir))
        all_paths = collect_paths(tree)
        self.assertIn("3gpp/TS_38_300.txt", all_paths,
                      "子目录文件路径应包含 '3gpp/' 前缀")
        self.assertIn("3gpp/TS_38_301.txt", all_paths)
        self.assertIn("qualcomm/chip_spec.txt", all_paths)
        self.assertIn("qualcomm/internal/deep_file.txt", all_paths)

    def test_subdir_file_path_not_bare_filename(self):
        """子目录文件的 path 不能只是裸文件名（避免同名文件冲突）"""
        tree = scan_docs_directory(str(self.tmpdir))
        all_paths = collect_paths(tree)
        self.assertNotIn("TS_38_300.txt", all_paths,
                         "子目录文件的 path 不能只是裸文件名！")

    def test_path_uses_forward_slash(self):
        """路径分隔符必须是正斜杠（跨平台一致）"""
        tree = scan_docs_directory(str(self.tmpdir))
        all_paths = collect_paths(tree)
        for p in all_paths:
            self.assertNotIn("\\", p,
                             f"路径 '{p}' 包含反斜杠！")

    def test_hidden_files_ignored(self):
        """以 . 开头的文件应被忽略"""
        tree = scan_docs_directory(str(self.tmpdir))
        all_paths = collect_paths(tree)
        self.assertNotIn(".hidden.txt", all_paths)
        self.assertNotIn("3gpp/.hidden.txt", all_paths)

    def test_filtered_count(self):
        """不支持的格式应计入 filtered_count"""
        tree = scan_docs_directory(str(self.tmpdir), filter_supported=True)
        self.assertGreaterEqual(tree["filtered_count"], 1)

    def test_directory_structure_preserved(self):
        """目录结构应正确保留"""
        tree = scan_docs_directory(str(self.tmpdir))
        self.assertIn("3gpp", tree["dirs"])
        self.assertIn("qualcomm", tree["dirs"])
        self.assertIn("internal", tree["dirs"]["qualcomm"]["dirs"])


class TestPathConsistency(unittest.TestCase):
    """
    测试 scan_docs_directory 输出的路径格式与
    DocumentLoader 存储的 source 路径格式一致
    """

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        (self.tmpdir / "doc1.txt").write_text("txt content")
        subdir = self.tmpdir / "3gpp"
        subdir.mkdir()
        (subdir / "spec1.txt").write_text("3gpp content")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir)

    def test_scan_path_matches_loader_source_path(self):
        """
        scan_docs_directory 输出的 path 应与
        DocumentLoader 处理同文件时存储的 source 一致
        """
        # scan_docs_directory 的输出
        tree = scan_docs_directory(str(self.tmpdir))
        scan_paths = set(collect_paths(tree))

        # DocumentLoader 的 source
        from src.document_loader import DocumentLoader
        loader = DocumentLoader(docs_root=str(self.tmpdir))
        doc1 = loader.load_document(str(self.tmpdir / "doc1.txt"))
        doc2 = loader.load_document(str(self.tmpdir / "3gpp" / "spec1.txt"))
        loader_sources = {doc.source for doc in [doc1, doc2] if doc}

        # 验证一致性
        self.assertEqual(scan_paths, loader_sources,
                         "scan_docs_directory 和 DocumentLoader 的路径不一致")

        # 验证子目录文件路径
        self.assertIn("3gpp/spec1.txt", scan_paths)
        self.assertEqual(doc2.source, "3gpp/spec1.txt",
                         "DocumentLoader 中 spec1.txt 的 source 不对")

    def test_all_paths_forward_slash(self):
        """DocumentLoader 的 source 也必须是正斜杠"""
        from src.document_loader import DocumentLoader
        loader = DocumentLoader(docs_root=str(self.tmpdir))
        doc = loader.load_document(str(self.tmpdir / "3gpp" / "spec1.txt"))
        self.assertIsNotNone(doc)
        self.assertNotIn("\\", doc.source,
                         f"DocumentLoader source 含反斜杠: {doc.source}")


class TestProcessSelectedFilesPath(unittest.TestCase):
    """
    测试 process_selected_files 的路径处理
    """
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        (self.tmpdir / "doc1.txt").write_text("doc1 content")
        subdir = self.tmpdir / "3gpp"
        subdir.mkdir()
        (subdir / "spec1.txt").write_text("spec1 content")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir)

    def test_load_document_with_scanned_path(self):
        """
        模拟真实流程：
        scan_docs_directory → get_selected_files → load_document
        """
        doc_path = str(self.tmpdir)
        tree = scan_docs_directory(doc_path)
        selected = collect_paths(tree)

        from src.document_loader import DocumentLoader
        loader = DocumentLoader(docs_root=doc_path)

        for file_path in selected:
            full_path = os.path.join(doc_path, file_path)
            doc = loader.load_document(full_path)
            self.assertIsNotNone(doc,
                                 f"load_document('{full_path}') 返回 None！"
                                 f" 扫描路径='{file_path}', doc_path='{doc_path}'")
            if doc:
                self.assertEqual(
                    doc.source, file_path,
                    f"Document source '{doc.source}' 与扫描路径 '{file_path}' 不一致"
                )

    def test_load_with_bare_path_fails(self):
        """
        验证：如果用裸相对路径（不加 doc_path 前缀）加载子目录文件，
        load_document 会失败
        """
        from src.document_loader import DocumentLoader
        loader = DocumentLoader(docs_root=str(self.tmpdir))

        # 复现 bug：直接传相对路径而不拼接 doc_path
        bare_path = "3gpp/spec1.txt"
        doc = loader.load_document(bare_path)
        self.assertIsNone(doc,
                          "直接传 '3gpp/spec1.txt' 应返回 None（文件不存在于运行目录）")

        # 修复后的做法：拼接 doc_path
        fixed_path = os.path.join(str(self.tmpdir), "3gpp/spec1.txt")
        doc = loader.load_document(fixed_path)
        self.assertIsNotNone(doc, "拼接 doc_path 后应能加载成功")


class TestCountProcessed(unittest.TestCase):
    """测试已处理文件的计数逻辑"""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        (self.tmpdir / "a.txt").write_text("a")
        (self.tmpdir / "b.txt").write_text("b")
        sub = self.tmpdir / "sub"
        sub.mkdir()
        (sub / "c.txt").write_text("c")
        (sub / "d.txt").write_text("d")
        sub2 = self.tmpdir / "sub" / "deep"
        sub2.mkdir()
        (sub2 / "e.txt").write_text("e")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir)

    def test_count_processed_works_correctly(self):
        """验证 count_processed 正确递归统计已处理文件"""
        tree = scan_docs_directory(str(self.tmpdir))
        all_paths = collect_paths(tree)

        # 模拟：只有 a.txt 和 sub/c.txt 已处理
        processed = {"a.txt", "sub/c.txt"}

        def count_processed(t):
            cnt = len([f for f in t.get("files", []) if f["path"] in processed])
            for dir_tree in t.get("dirs", {}).values():
                cnt += count_processed(dir_tree)
            return cnt

        total = len(all_paths)
        processed_count = count_processed(tree)

        self.assertEqual(total, 5)
        self.assertEqual(processed_count, 2)

    def test_processed_zero_when_no_match(self):
        """无匹配时已处理计数应为 0"""
        tree = scan_docs_directory(str(self.tmpdir))
        processed = set()

        def count_processed(t):
            cnt = len([f for f in t.get("files", []) if f["path"] in processed])
            for dir_tree in t.get("dirs", {}).values():
                cnt += count_processed(dir_tree)
            return cnt

        self.assertEqual(count_processed(tree), 0)

    def test_processed_all_when_all_match(self):
        """全部匹配时计数应等于总文件数"""
        tree = scan_docs_directory(str(self.tmpdir))
        all_paths = set(collect_paths(tree))

        def count_processed(t):
            cnt = len([f for f in t.get("files", []) if f["path"] in all_paths])
            for dir_tree in t.get("dirs", {}).values():
                cnt += count_processed(dir_tree)
            return cnt

        self.assertEqual(count_processed(tree), 5)

    def test_backslash_vs_forward_slash_no_match(self):
        """反斜杠路径不应匹配正斜杠路径"""
        tree = scan_docs_directory(str(self.tmpdir))
        all_paths = collect_paths(tree)

        # 确认 scan 输出都是正斜杠
        sub_c = [p for p in all_paths if p.endswith("c.txt")][0]
        self.assertEqual(sub_c, "sub/c.txt",
                         "scan_docs_directory 应该输出正斜杠路径")

        # 如果 processed_files 有反斜杠格式，不应匹配
        processed_backslash = {"sub\\c.txt"}
        processed_forwardslash = {"sub/c.txt"}

        def count_processed(t, ps):
            cnt = len([f for f in t.get("files", []) if f["path"] in ps])
            for dir_tree in t.get("dirs", {}).values():
                cnt += count_processed(dir_tree, ps)
            return cnt

        tree2 = scan_docs_directory(str(self.tmpdir))
        self.assertEqual(count_processed(tree2, processed_backslash), 0,
                         "反斜杠格式应匹配 0 个")
        self.assertEqual(count_processed(tree2, processed_forwardslash), 1,
                         "正斜杠格式应匹配 1 个")


if __name__ == "__main__":
    unittest.main(verbosity=2)
