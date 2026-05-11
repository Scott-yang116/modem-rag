"""
Streamlit Web UI
Modem RAG 知识库前端界面
三栏布局：对话历史 + 聊天 + 检索溯源
"""

import os
import sys
import concurrent.futures
from pathlib import Path
from typing import List, Optional, Dict, Any

# 必须在任何第三方 import 之前加载 .env 环境变量（尤其是缓存路径）
from dotenv import load_dotenv
_env_path = Path(__file__).parent.parent / ".env"
if _env_path.exists():
    load_dotenv(str(_env_path))

import streamlit as st
from loguru import logger

# 将项目根目录加入 Python 路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.qa_engine import QaEngine
from src.document_loader import DocumentLoader
from src.text_splitter import ModemTextSplitter
from src.vector_store import VectorStore


# ============================================================
# 页面配置
# ============================================================
st.set_page_config(
    page_title="Modem RAG 知识库",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 样式 — 使用 rgba 半透明色实现主题自适应（不依赖 Streamlit CSS 变量）
# 所有背景用半透明灰，文字 color: inherit 从父容器继承
# ============================================================
st.markdown("""
<style>
    /* ===== 响应式布局基础 ===== */
    @media (max-width: 768px) {
        .main .block-container {
            padding-top: 1rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }
    }

    /* ===== 聊天消息气泡 - 颜色用 inherit 自适应主题 ===== */
    .chat-message {
        padding: 1rem 1.25rem;
        border-radius: 1rem;
        margin-bottom: 0.75rem;
        max-width: 85%;
        line-height: 1.6;
        color: inherit;
    }
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        margin-left: auto;
        border-bottom-right-radius: 0.25rem;
    }
    .assistant-message {
        background-color: rgba(128, 128, 128, 0.07);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-bottom-left-radius: 0.25rem;
        color: inherit;
    }
    .chat-message strong {
        font-size: 0.85rem;
        opacity: 0.7;
        display: block;
        margin-bottom: 0.5rem;
        color: inherit;
    }

    /* ===== 引用卡片 - 颜色继承 ===== */
    .reference-card {
        background: rgba(128, 128, 128, 0.07);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 0.75rem;
        padding: 1rem;
        margin-bottom: 0.75rem;
        font-size: 0.9rem;
        transition: all 0.2s ease;
        color: inherit;
    }
    .reference-card:hover {
        border-color: #667eea;
        transform: translateY(-2px);
    }
    .reference-source {
        font-weight: 600;
        color: #667eea;
        font-size: 0.85rem;
        margin-bottom: 0.5rem;
    }
    .reference-meta {
        font-size: 0.8rem;
        color: inherit;
        opacity: 0.65;
        margin-bottom: 0.5rem;
    }
    .reference-content {
        background-color: rgba(128, 128, 128, 0.05);
        border-radius: 0.5rem;
        padding: 0.75rem;
        margin-top: 0.5rem;
        font-size: 0.85rem;
        max-height: 200px;
        overflow-y: auto;
        color: inherit;
    }
    .reference-score {
        display: inline-block;
        padding: 0.25rem 0.5rem;
        border-radius: 1rem;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .score-high { background-color: rgba(40, 167, 69, 0.2); color: inherit; }
    .score-medium { background-color: rgba(255, 193, 7, 0.2); color: inherit; }
    .score-low { background-color: rgba(108, 117, 125, 0.15); color: inherit; }

    /* ===== 状态卡片 ===== */
    .status-card {
        background: rgba(128, 128, 128, 0.07);
        border-radius: 0.75rem;
        padding: 1rem;
        margin-bottom: 1rem;
        border: 1px solid rgba(128, 128, 128, 0.2);
        color: inherit;
    }
    .status-dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 6px;
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
    .status-ready { background-color: #28a745; }
    .status-error { background-color: #dc3545; }
    .status-loading { background-color: #ffc107; }

    /* ===== 快捷问题按钮 ===== */
    .quick-question-btn {
        background-color: rgba(128, 128, 128, 0.07);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 0.5rem;
        padding: 0.5rem 0.75rem;
        font-size: 0.85rem;
        transition: all 0.2s;
        text-align: left;
        white-space: normal;
        height: auto;
        min-height: 3rem;
        color: inherit;
    }
    .quick-question-btn:hover {
        background-color: #667eea;
        color: white;
        border-color: #667eea;
    }

    /* ===== 复制按钮 ===== */
    .copy-btn {
        float: right;
        padding: 0.25rem 0.5rem;
        font-size: 0.75rem;
        background-color: rgba(128, 128, 128, 0.1);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 0.25rem;
        cursor: pointer;
        transition: all 0.2s;
        color: inherit;
    }
    .copy-btn:hover {
        background-color: #667eea;
        color: white;
    }

    /* ===== 折叠面板优化 ===== */
    .streamlit-expanderHeader {
        background-color: rgba(128, 128, 128, 0.07);
        border-radius: 0.5rem;
        padding: 0.75rem 1rem;
        color: inherit;
    }
    .streamlit-expanderHeader:hover {
        background-color: rgba(128, 128, 128, 0.12);
    }

    /* ===== 侧边栏优化 ===== */
    div[data-testid="stSidebarNav"] {display: none;}

    /* ===== 输入框优化 ===== */
    .stTextInput > div > div > input {
        border-radius: 1.5rem;
        padding: 0.75rem 1.25rem;
    }

    /* ===== 输入区域按钮与输入框对齐 ===== */
    div[data-testid="stForm"] textarea {
        height: 38px !important;
        min-height: 38px !important;
        padding-top: 6px !important;
        padding-bottom: 6px !important;
        font-size: 0.9rem;
    }
    div[data-testid="stForm"] button {
        height: 38px;
        line-height: 1;
        font-size: 0.9rem;
    }

    /* ===== 文件浏览器 - 已处理文件标识 ===== */
    .file-badge-processed {
        display: inline-block;
        background-color: #28a745;
        color: white;
        font-size: 0.7rem;
        font-weight: 600;
        padding: 0.1rem 0.45rem;
        border-radius: 0.25rem;
        margin-left: 0.5rem;
        line-height: 1.4;
    }
    .file-name-processed {
        font-weight: 500;
        color: inherit;
    }

    /* ===== 回到顶部按钮 ===== */
    .back-to-top-btn {
        position: fixed;
        bottom: 2rem;
        right: 2rem;
        width: 44px;
        height: 44px;
        border-radius: 50%;
        background: #667eea;
        color: white;
        border: none;
        font-size: 1.4rem;
        cursor: pointer;
        box-shadow: 0 2px 12px rgba(102, 126, 234, 0.4);
        z-index: 9999;
        display: none;
        align-items: center;
        justify-content: center;
        transition: all 0.2s;
        line-height: 1;
    }
    .back-to-top-btn:hover {
        transform: translateY(-3px);
        box-shadow: 0 4px 16px rgba(102, 126, 234, 0.6);
    }
</style>

<script>
    (function() {
        const btn = document.createElement('button');
        btn.className = 'back-to-top-btn';
        btn.innerHTML = '&#8593;';
        btn.title = '回到顶部';
        document.body.appendChild(btn);

        window.addEventListener('scroll', function() {
            btn.style.display = window.scrollY > 400 ? 'flex' : 'none';
        });

        btn.addEventListener('click', function() {
            window.scrollTo({ top: 0, behavior: 'smooth' });
        });
    })();
</script>
""", unsafe_allow_html=True)


# ============================================================
# Session 状态初始化
# ============================================================
def init_session_state():
    """初始化 Streamlit session state"""
    if "qa_engine" not in st.session_state:
        st.session_state.qa_engine = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "doc_loaded" not in st.session_state:
        st.session_state.doc_loaded = False
    if "vector_stats" not in st.session_state:
        st.session_state.vector_stats = None
    if "current_references" not in st.session_state:
        st.session_state.current_references = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = ""
    if "api_key" not in st.session_state:
        # 优先从 .env 读取默认值
        st.session_state.api_key = os.getenv("DEEPSEEK_API_KEY", "")
    # 文件浏览器状态
    if "file_selection" not in st.session_state:
        st.session_state.file_selection = set()
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = set()
    if "file_browser_expanded" not in st.session_state:
        st.session_state.file_browser_expanded = {}


init_session_state()


# ============================================================
# 初始化引擎
# ============================================================
@st.cache_resource
def get_qa_engine(api_key: str = ""):
    """初始化（或获取缓存的）问答引擎"""
    try:
        engine = QaEngine(config_path="config.yaml", api_key=api_key or None)
        logger.info("问答引擎初始化成功")
        return engine
    except Exception as e:
        logger.error(f"问答引擎初始化失败：{e}")
        st.error(f"引擎初始化失败：{e}")
        return None


@st.cache_resource
def get_vector_store():
    """初始化向量库"""
    try:
        vs = VectorStore(config_path="config.yaml")
        return vs
    except Exception as e:
        logger.error(f"向量库初始化失败：{e}")
        return None


# ============================================================
# 文档处理函数
# ============================================================
def process_documents(doc_path: str) -> bool:
    """
    处理文档：加载 → 切片 → 向量化存储

    Args:
        doc_path: 文档目录路径

    Returns:
        是否成功
    """
    with st.status("正在处理文档...", expanded=True) as status:
        try:
            # 1. 加载文档
            st.write("📂 扫描文档目录...")
            loader = DocumentLoader(docs_root=doc_path)
            documents = loader.load_directory()
            if not documents:
                st.warning("未找到支持的文档文件")
                status.update(label="未找到文档", state="error")
                return False
            st.write(f"✅ 加载 {len(documents)} 个文档")

            # 2. 切片
            st.write("✂️ 智能文档切片...")
            splitter = ModemTextSplitter(config_path="config.yaml")
            all_chunks = []
            for doc in documents:
                chunks = splitter.split_document(doc)
                all_chunks.extend(chunks)

            if not all_chunks:
                st.warning("文档切片结果为空")
                status.update(label="切片失败", state="error")
                return False

            stats = splitter.get_chunk_stats(all_chunks)
            st.write(f"✅ 生成 {len(all_chunks)} 个切片 "
                     f"(平均 {stats['avg_chars']:.0f} 字符/切片)")

            # 3. 存储到向量库（带进度条）
            st.write("💾 正在编码并保存到向量库...")
            progress_bar = st.progress(0, text="BGE 向量编码中...")
            status_text = st.empty()

            def on_embed_progress(done, total):
                pct = done / total
                progress_bar.progress(pct, text=f"BGE 向量编码：{done}/{total}")
                status_text.caption(f"已处理 {done}/{total} 个切片 ({(done/total*100):.1f}%)")

            vs = VectorStore(config_path="config.yaml")
            added = vs.add_chunks(all_chunks, progress_callback=on_embed_progress)
            progress_bar.empty()
            status_text.empty()
            st.write(f"✅ 新增 {added} 个向量 (去重后)")

            # 更新统计
            st.session_state.vector_stats = vs.get_stats()

            status.update(label=f"✅ 文档处理完成！共 {len(documents)} 个文档 → {len(all_chunks)} 个切片",
                         state="complete")
            return True

        except Exception as e:
            logger.error(f"文档处理失败：{e}")
            status.update(label=f"❌ 处理失败：{e}", state="error")
            return False


# ============================================================
# 文件浏览器函数
# ============================================================
# 支持的文件格式
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md", ".txt"}


def scan_docs_directory(docs_path: str, filter_supported: bool = True, _root: Optional[Path] = None) -> Dict[str, Any]:
    """
    扫描 docs 目录，返回树形结构

    Args:
        docs_path: docs 目录路径
        filter_supported: 是否只保留支持的文件格式 (默认 True)
        _root: 原始根目录（内部递归用）

    Returns:
        {'files': [文件列表], 'dirs': {子目录名：子目录结构}, 'filtered_count': 被过滤的文件数}
    """
    result = {"files": [], "dirs": {}, "filtered_count": 0}
    docs_root = Path(docs_path)
    if _root is None:
        _root = docs_root

    if not docs_root.exists():
        return result

    for item in docs_root.iterdir():
        if item.name.startswith("."):
            continue
        if item.is_file():
            suffix = item.suffix.lower()
            if filter_supported and suffix not in SUPPORTED_EXTENSIONS:
                result["filtered_count"] += 1
                continue
            result["files"].append({
                "name": item.name,
                "path": str(item.relative_to(_root)).replace("\\", "/"),
                "size": item.stat().st_size,
                "modified": item.stat().st_mtime,
                "suffix": suffix,
            })
        elif item.is_dir():
            sub_result = scan_docs_directory(str(item), filter_supported, _root=_root)
            result["dirs"][item.name] = sub_result
            result["filtered_count"] += sub_result["filtered_count"]

    return result


def get_file_type_icon(suffix: str) -> str:
    """根据文件后缀返回图标"""
    icon_map = {
        ".pdf": "📕",
        ".docx": "📘",
        ".doc": "📘",
        ".pptx": "📊",
        ".ppt": "📊",
        ".txt": "📄",
        ".md": "📝",
        ".xlsx": "📗",
        ".xls": "📗",
    }
    return icon_map.get(suffix, "📁")


def format_file_size(size_bytes: int) -> str:
    """格式化文件大小"""
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


def format_timestamp(timestamp: float) -> str:
    """格式化时间戳"""
    from datetime import datetime
    dt = datetime.fromtimestamp(timestamp)
    return dt.strftime("%Y-%m-%d %H:%M")


def _on_checkbox_change(file_path: str):
    """Checkbox 变化回调"""
    # 回调中不需要做任何事，Streamlit 会自动更新 session_state
    pass


def render_file_tree(
    tree: Dict[str, Any],
    docs_path: str,
    processed_files: set,
    key_prefix: str = "",
) -> None:
    """
    递归渲染文件树
    
    Args:
        tree: 目录树结构
        docs_path: docs 根路径
        processed_files: 已处理文件集合
        key_prefix: 组件 key 前缀
    """
    # 渲染文件
    for file_info in tree.get("files", []):
        file_path = file_info["path"]
        file_name = file_info["name"]
        is_processed = file_path in processed_files
        icon = get_file_type_icon(file_info["suffix"])
        
        # 使用唯一的 key 保存选择状态
        checkbox_key = f"chk_{file_path}"
        if checkbox_key not in st.session_state:
            st.session_state[checkbox_key] = False
        
        col1, col2 = st.columns([1, 12])
        with col1:
            # 已处理文件显示绿色勾选标记
            if is_processed:
                st.checkbox(
                    "",
                    value=st.session_state[checkbox_key],
                    key=checkbox_key,
                    label_visibility="collapsed",
                    help="✅ 已处理",
                )
            else:
                st.checkbox(
                    "",
                    value=st.session_state[checkbox_key],
                    key=checkbox_key,
                    label_visibility="collapsed",
                )
        with col2:
            if is_processed:
                st.markdown(
                    f'<span class="file-name-processed">{icon} {file_name}</span>'
                    f'<span class="file-badge-processed">DONE</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(f"{icon} {file_name}")
    
    # 渲染子目录（默认折叠）
    for dir_name, dir_tree in tree.get("dirs", {}).items():
        # 统计子目录已处理文件数
        def count_dir_processed(t):
            cnt = len([f for f in t.get("files", []) if f["path"] in processed_files])
            for d in t.get("dirs", {}).values():
                cnt += count_dir_processed(d)
            return cnt
        def count_dir_total(t):
            cnt = len(t.get("files", []))
            for d in t.get("dirs", {}).values():
                cnt += count_dir_total(d)
            return cnt
        dp = count_dir_processed(dir_tree)
        dt = count_dir_total(dir_tree)
        suffix = f" ({dp}/{dt})" if dt > 0 else ""
        with st.expander(f"📁 {dir_name}{suffix}", expanded=False):
            render_file_tree(
                dir_tree,
                docs_path,
                processed_files,
                key_prefix=f"{key_prefix}{dir_name}_",
            )


def get_selected_files(tree: Dict[str, Any]) -> List[str]:
    """
    从文件树中获取所有选中的文件
    
    Args:
        tree: 目录树结构
        
    Returns:
        选中的文件路径列表
    """
    selected = []
    
    for file_info in tree.get("files", []):
        file_path = file_info["path"]
        checkbox_key = f"chk_{file_path}"
        if st.session_state.get(checkbox_key, False):
            selected.append(file_path)
    
    # 递归检查子目录
    for dir_name, dir_tree in tree.get("dirs", {}).items():
        selected.extend(get_selected_files(dir_tree))
    
    return selected


def render_file_browser(docs_path: str):
    """
    渲染文件浏览器面板
    
    Args:
        docs_path: docs 目录路径
    """
    st.subheader("📁 文件浏览器")
    
    # 获取已处理文件列表
    processed_files = set()
    try:
        vs = get_vector_store()
        if vs:
            sources = vs.get_all_sources()
            processed_files = set(sources)
            st.session_state.processed_files = processed_files
    except Exception as e:
        logger.warning(f"获取已处理文件列表失败：{e}")
    
    # 扫描目录
    with st.spinner("正在扫描文档目录..."):
        tree = scan_docs_directory(docs_path)
    
    if not tree["files"] and not tree["dirs"]:
        st.info(f"目录为空：{docs_path}")
        return
    
    # 统计信息
    def count_files(t):
        count = len(t.get("files", []))
        for dir_tree in t.get("dirs", {}).values():
            count += count_files(dir_tree)
        return count
    
    total_files = count_files(tree)
    filtered_count = tree.get("filtered_count", 0)

    def count_processed(t):
        cnt = len([f for f in t.get("files", []) if f["path"] in processed_files])
        for dir_tree in t.get("dirs", {}).values():
            cnt += count_processed(dir_tree)
        return cnt

    visible_processed = count_processed(tree)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("总文件数", total_files)
    with col2:
        st.metric("已处理", visible_processed)
    with col3:
        st.metric("待处理", max(0, total_files - visible_processed))
    with col4:
        st.metric("已过滤", filtered_count)
    
    if filtered_count > 0:
        st.caption(f"💡 已过滤 {filtered_count} 个不支持的文件格式 (支持：{', '.join(sorted(SUPPORTED_EXTENSIONS))})")
    
    # 显示处理进度
    if total_files > 0:
        progress = visible_processed / total_files
        st.progress(progress, text=f"处理进度：{visible_processed}/{total_files} ({progress:.1%})")
    
    st.divider()
    
    # 全选/取消全选 + 批量操作按钮
    col_select, col_refresh = st.columns([1, 1])
    with col_select:
        # 检查是否所有文件都已选中
        def get_all_checkbox_keys(t):
            keys = [f"chk_{f['path']}" for f in t.get("files", [])]
            for dir_tree in t.get("dirs", {}).values():
                keys.extend(get_all_checkbox_keys(dir_tree))
            return keys
        all_checkbox_keys = get_all_checkbox_keys(tree)
        all_checked = all(st.session_state.get(k, False) for k in all_checkbox_keys) if all_checkbox_keys else False
        
        if st.button("☑️ 全选" if not all_checked else "⬜ 取消全选", use_container_width=True, key="toggle_all_btn"):
            # 使用一个标记来触发全选/取消全选，实际值在初始化时设置
            st.session_state.do_toggle_all = not all_checked
            st.rerun()
    with col_refresh:
        if st.button("🔄 刷新", use_container_width=True, key="refresh_files"):
            st.rerun()
    
    # 处理全选/取消全选请求（在 checkbox 创建之前设置值）
    if "do_toggle_all" in st.session_state and st.session_state.do_toggle_all is not None:
        toggle_value = st.session_state.do_toggle_all
        st.session_state.do_toggle_all = None  # 清除标记
        # 重置所有 checkbox 状态
        for key in list(st.session_state.keys()):
            if key.startswith("chk_"):
                st.session_state[key] = toggle_value
        st.rerun()
    
    st.divider()
    
    # 批量操作按钮
    selected_files = get_selected_files(tree)
    
    st.caption("💡 操作说明：处理文件 = 读取内容 → 切片 → 向量化 → 存入知识库，之后才能用于问答检索")
    
    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        btn_label = f"处理选中文件 ({len(selected_files)})" if selected_files else "处理选中文件"
        if st.button(f"✅ {btn_label}", use_container_width=True, type="primary", key="process_selected", help="将选中的文档进行向量化处理，存入知识库"):
            if selected_files:
                st.session_state.files_to_process = selected_files
                st.rerun()
            else:
                st.warning("请先勾选文件")
    with col2:
        if st.button("🗑️ 删除选中文件", use_container_width=True, key="delete_selected", help="从向量库中删除选中文件的向量数据（不删除原始文件）"):
            if selected_files:
                st.session_state.files_to_delete = selected_files
                st.rerun()
            else:
                st.warning("请先勾选文件")
    with col3:
        if selected_files:
            st.info(f"已选 {len(selected_files)} 个")
    
    st.divider()
    
    # 显示选中状态
    if selected_files:
        st.success(f"已选择 {len(selected_files)} 个文件")
    # 渲染文件树
    st.caption("📂 目录结构")
    
    # 根目录文件
    if tree["files"]:
        st.markdown("**根目录文件:**")
        render_file_tree(
            {"files": tree["files"], "dirs": {}},
            docs_path,
            processed_files,
            key_prefix="root_",
        )
    
    # 子目录
    for dir_name, dir_tree in tree["dirs"].items():
        with st.expander(f"📁 {dir_name}", expanded=True):
            render_file_tree(
                dir_tree,
                docs_path,
                processed_files,
                key_prefix=f"root_dir_{dir_name}_",
            )


def process_selected_files(selected_files: List[str], doc_path: str) -> bool:
    """
    处理选中的文件
    
    Args:
        selected_files: 选中的文件路径列表
        doc_path: docs 根目录路径
        
    Returns:
        是否成功
    """
    if not selected_files:
        return False
    
    with st.status("正在处理选中的文件...", expanded=True) as status:
        try:
            # 加载文档
            st.write(f"📂 正在加载 {len(selected_files)} 个文件...")
            loader = DocumentLoader(docs_root=doc_path)
            documents = []
            skipped = []
            for file_path in selected_files:
                full_path = os.path.join(doc_path, file_path)
                doc = loader.load_document(full_path)
                if doc:
                    documents.append(doc)
                else:
                    skipped.append(file_path)

            if skipped:
                st.write(f"⚠️ {len(skipped)} 个文件跳过（格式不支持/加密/空内容）")
                for s in skipped:
                    st.caption(f"  • {Path(s).name}")
            
            if not documents:
                st.warning("未找到支持的文档文件")
                status.update(label="未找到有效文档", state="error")
                return False
            
            st.write(f"✅ 加载 {len(documents)} 个文档")
            
            # 切片
            st.write("✂️ 智能文档切片...")
            splitter = ModemTextSplitter(config_path="config.yaml")
            all_chunks = []
            for doc in documents:
                chunks = splitter.split_document(doc)
                all_chunks.extend(chunks)
            
            if not all_chunks:
                st.warning("文档切片结果为空")
                status.update(label="切片失败", state="error")
                return False
            
            stats = splitter.get_chunk_stats(all_chunks)
            st.write(f"✅ 生成 {len(all_chunks)} 个切片")
            
            # 存储到向量库
            st.write("💾 正在编码并保存到向量库...")
            progress_bar = st.progress(0, text="BGE 向量编码中...")
            status_text = st.empty()
            
            def on_embed_progress(done, total):
                pct = done / total
                progress_bar.progress(pct, text=f"BGE 向量编码：{done}/{total}")
                status_text.caption(f"已处理 {done}/{total} 个切片 ({(done/total*100):.1f}%)")
            
            vs = VectorStore(config_path="config.yaml")
            added = vs.add_chunks(all_chunks, progress_callback=on_embed_progress)
            progress_bar.empty()
            status_text.empty()
            st.write(f"✅ 新增 {added} 个向量 (去重后)")
            
            # 更新统计
            st.session_state.vector_stats = vs.get_stats()
            
            # 更新已处理文件列表
            st.session_state.processed_files = set(vs.get_all_sources())
            
            status.update(label=f"✅ 处理完成！共 {len(documents)} 个文档 → {len(all_chunks)} 个切片", state="complete")
            return True
            
        except Exception as e:
            logger.error(f"文档处理失败：{e}")
            status.update(label=f"❌ 处理失败：{e}", state="error")
            return False


def delete_selected_files(selected_files: List[str]) -> bool:
    """
    删除选中的文件对应的向量数据
    
    Args:
        selected_files: 选中的文件路径列表
        
    Returns:
        是否成功
    """
    if not selected_files:
        return False
    
    with st.status("正在删除选中的文件...", expanded=True) as status:
        try:
            vs = VectorStore(config_path="config.yaml")
            total_deleted = 0
            
            for file_path in selected_files:
                deleted = vs.delete_document(file_path)
                total_deleted += deleted
                st.write(f"🗑️ {Path(file_path).name}: 删除 {deleted} 个切片")
            
            # 更新统计
            st.session_state.vector_stats = vs.get_stats()
            st.session_state.processed_files = set(vs.get_all_sources())
            
            status.update(label=f"✅ 删除完成！共删除 {total_deleted} 个切片", state="complete")
            return True
            
        except Exception as e:
            logger.error(f"删除失败：{e}")
            status.update(label=f"❌ 删除失败：{e}", state="error")
            return False


# ============================================================
# 渲染函数
# ============================================================
def render_sidebar():
    """渲染左侧栏：状态卡片 + 折叠面板"""
    with st.sidebar:
        st.title("📡 Modem RAG")
        st.caption("3GPP / 高通 / MTK 技术知识库")
        st.divider()

        # === 状态卡片 ===
        with st.container():
            st.markdown('<div class="status-card">', unsafe_allow_html=True)
            
            # 引擎状态
            if st.session_state.qa_engine:
                engine = st.session_state.qa_engine
                st.markdown('<span class="status-dot status-ready"></span>**引擎就绪**', unsafe_allow_html=True)
                st.caption(f"🤖 LLM: {engine.model}")
                st.caption(f"📐 Embedding: BAAI/bge-large-zh-v1.5 (1024d)")
            else:
                st.markdown('<span class="status-dot status-error"></span>**引擎未初始化**', unsafe_allow_html=True)

            # 知识库统计
            if st.session_state.vector_stats:
                stats = st.session_state.vector_stats
                st.caption(f"📚 知识库：{stats.get('total_chunks', 0)} 个文档片段")
                st.caption(f"📄 文档数：{stats.get('total_documents', 0)} 个")
            else:
                st.caption("📚 知识库：未加载")
            
            st.markdown('</div>', unsafe_allow_html=True)

        # === API Key 配置 ===
        with st.container():
            st.markdown('<div class="status-card">', unsafe_allow_html=True)
            current_key = st.session_state.get("api_key", "")
            masked = current_key[:8] + "..." if current_key else ""
            new_key = st.text_input(
                "🔑 DeepSeek API Key",
                value=current_key,
                type="password",
                placeholder="sk-..." if not current_key else masked,
                label_visibility="visible",
                help="输入 DeepSeek API Key，配置后点击「重连引擎」生效",
            )
            if new_key != current_key:
                st.session_state.api_key = new_key
                # 清除旧的引擎缓存，强制重新初始化
                st.cache_resource.clear()
                st.session_state.qa_engine = None
            if st.button("🔄 重连引擎", use_container_width=True):
                if st.session_state.api_key:
                    st.cache_resource.clear()
                    st.session_state.qa_engine = None
                    st.rerun()
                else:
                    st.error("请先输入 API Key")
            st.markdown('</div>', unsafe_allow_html=True)

        # === 对话历史（折叠面板）===
        with st.expander("💬 对话历史", expanded=False):
            if st.session_state.messages:
                # 显示对话摘要
                user_messages = [msg for msg in st.session_state.messages if msg["role"] == "user"]
                for i, msg in enumerate(user_messages[-5:], 1):  # 只显示最近 5 条
                    preview = msg["content"][:40] + ("..." if len(msg["content"]) > 40 else "")
                    st.caption(f"{i}. 🧑 {preview}")
                
                st.divider()
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("🗑️ 清空", use_container_width=True, key="clear_chat"):
                        st.session_state.messages = []
                        st.session_state.current_references = []
                        if st.session_state.qa_engine:
                            st.session_state.qa_engine.clear_history()
                        st.rerun()
                with col2:
                    if st.button("📥 导出", use_container_width=True, key="export_chat"):
                        # 导出对话为文本
                        chat_text = "\n\n".join(
                            f"{msg['role']}: {msg['content']}" 
                            for msg in st.session_state.messages
                        )
                        st.download_button(
                            label="下载对话",
                            data=chat_text,
                            file_name="chat_history.txt",
                            mime="text/plain",
                            use_container_width=True,
                        )
            else:
                st.caption("暂无对话记录")

        # === 文档管理（折叠面板）===
        with st.expander("📁 文档管理", expanded=True):
            # 文档路径配置
            default_doc_path = os.getenv("DOCS_ROOT", "./docs")
            doc_path = st.text_input(
                "📂 文档目录路径",
                value=default_doc_path,
                help="文档存放的根目录路径（修改后需重启服务）",
            )
            resolved = str(Path(default_doc_path).resolve())
            st.caption(f"📌 {resolved}")

            # 处理文档按钮（全部）
            if st.button("🔄 处理全部文档", use_container_width=True, type="primary", key="process_all_docs"):
                if not doc_path:
                    st.error("请填写文档目录路径")
                elif not Path(doc_path).exists():
                    st.error(f"目录不存在：{doc_path}")
                else:
                    success = process_documents(doc_path)
                    if success:
                        st.success("文档处理完成！")
                        st.rerun()
            
            # 打开文件浏览器
            if st.button("📂 打开文件浏览器", use_container_width=True, key="open_file_browser"):
                st.session_state.show_file_browser = not st.session_state.get("show_file_browser", False)
                st.rerun()

            st.divider()

        # === 高级操作（折叠面板）===
        with st.expander("⚠️ 高级操作"):
            st.warning("清空向量库将删除所有已处理的文档数据")
            if st.button("🗑️ 清空向量库", use_container_width=True, key="clear_vectorstore"):
                vs = get_vector_store()
                if vs:
                    vs.clear()
                    st.session_state.vector_stats = None
                    st.success("向量库已清空")
                    st.rerun()
            
            st.divider()
            st.caption("💡 提示：配置修改后请重启服务")


def render_chat():
    """渲染中间聊天区域"""
    st.subheader("💬 Modem 技术问答")

    # 功能介绍（首次访问时显示，有对话后隐藏）
    if not st.session_state.messages:
        st.markdown("""
        <div style="background: linear-gradient(135deg, rgba(102,126,234,0.08) 0%, rgba(118,75,162,0.08) 100%);
                    border: 1px solid rgba(102,126,234,0.25);
                    border-radius: 1rem; padding: 1.5rem; margin-bottom: 1.5rem; color: inherit;">
            <h4 style="margin: 0 0 0.75rem 0; color: #667eea;">🚀 Modem 协议智能知识库</h4>
            <p style="margin: 0 0 0.5rem 0; line-height: 1.7;">
                基于 <strong>RAG（检索增强生成）</strong> 架构，融合 <strong>BGE 语义向量模型</strong>
                与 <strong>大语言模型</strong>，打造面向 Modem 协议栈的专属 AI 专家系统。
            </p>
            <ul style="margin: 0; padding-left: 1.2rem; line-height: 1.9; opacity: 0.85;">
                <li>📡 覆盖 5G NR / LTE / NSA / SA 等 3GPP 协议全栈</li>
                <li>🔍 语义级智能检索，精准定位技术文档与规范细节</li>
                <li>⚡ 毫秒级响应，支持复杂技术问题的多轮对话</li>
                <li>📚 所有回答均附带原文溯源，确保可验证、可追溯</li>
            </ul>
            <p style="margin: 0.75rem 0 0 0; font-size: 0.85rem; opacity: 0.6;">
                💡 在下方输入你的 Modem 技术问题，开始与知识库对话
            </p>
        </div>
        """, unsafe_allow_html=True)

    # 先处理快捷问题（在显示聊天记录之前），确保回答在同一帧渲染
    if st.session_state.pending_question:
        question = st.session_state.pending_question
        st.session_state.pending_question = ""
        with st.spinner("🔍 正在检索知识库并生成回答..."):
            _handle_question(question)

    # 显示聊天记录（含刚添加的新消息）
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="chat-message user-message">'
                f'<strong>🧑 你</strong>{msg["content"]}'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="chat-message assistant-message">'
                f'<strong>🤖 AI</strong>{msg["content"]}'
                f'</div>',
                unsafe_allow_html=True,
            )

    # 输入框 - 支持多行并发输入
    st.divider()

    with st.form("question_form", border=False):
        cols = st.columns([5, 1])
        with cols[0]:
            user_input = st.text_area(
                "",
                placeholder="输入 Modem 技术问题（每行一个，支持多问并发）...",
                label_visibility="collapsed",
                key="question_input",
                height=38,
            )
        with cols[1]:
            send_clicked = st.form_submit_button("发送", use_container_width=True, type="primary")

    if send_clicked and user_input:
        questions = [q.strip() for q in user_input.strip().split("\n") if q.strip()]
        if not questions:
            st.warning("请输入问题")
        elif len(questions) == 1:
            with st.spinner("🔍 正在检索知识库并生成回答..."):
                _handle_question(questions[0])
            st.rerun()
        else:
            _handle_concurrent_questions(questions)
            st.rerun()


def render_references():
    """渲染右侧检索溯源面板"""
    st.subheader("📚 检索溯源")

    if not st.session_state.current_references:
        st.info("发送问题后，这里将显示检索到的文档来源")
        return

    st.caption(f"共 {len(st.session_state.current_references)} 条参考来源")
    st.divider()

    # Top-3 摘要展示
    for i, ref in enumerate(st.session_state.current_references, 1):
        score = ref.get("score", 0)
        metadata = ref.get("metadata", {})
        source = metadata.get("source", "未知来源")
        section = metadata.get("section", "")
        platform = metadata.get("platform", "")
        content = ref.get("content", "")

        # 确定分数颜色
        if score > 0.7:
            score_class = "score-high"
            score_label = "高相关"
        elif score > 0.5:
            score_class = "score-medium"
            score_label = "中相关"
        else:
            score_class = "score-low"
            score_label = "低相关"

        # 卡片式展示
        st.markdown(f'<div class="reference-card">', unsafe_allow_html=True)
        
        # 标题栏
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f'**[{i}] {Path(source).name}**')
        with col2:
            st.markdown(f'<span class="reference-score {score_class}">{score_label} {score:.2f}</span>', unsafe_allow_html=True)
        
        # 元数据
        st.markdown(f'<div class="reference-meta">', unsafe_allow_html=True)
        if section:
            st.caption(f"📖 章节：{section}")
        if platform and platform != "unknown":
            st.caption(f"🔧 平台：{platform}")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # 内容摘要（可折叠）
        with st.expander("📄 查看内容摘要", expanded=i <= 3):
            st.markdown(f'<div class="reference-content">{content}</div>', unsafe_allow_html=True)
            
            # 复制引用按钮
            if st.button("📋 复制引用", key=f"copy_ref_{i}"):
                st.code(content, language="text")
                st.success("已复制到剪贴板（请手动粘贴）")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        if i < len(st.session_state.current_references):
            st.divider()


def _handle_question(question: str):
    """
    处理用户问题

    Args:
        question: 用户输入的问题
    """
    if not st.session_state.qa_engine:
        st.session_state.qa_engine = get_qa_engine(st.session_state.api_key)

    engine = st.session_state.qa_engine
    if not engine:
        st.error("问答引擎未就绪，请检查配置")
        return

    # 添加用户消息
    st.session_state.messages.append({"role": "user", "content": question})

    # 获取检索结果
    retriever = engine.get_retriever()
    platform_filter = None
    gen_filter = None

    references = retriever.retrieve(
        query=question,
        top_k=5,
        platform=platform_filter,
        tech_gen=gen_filter,
    )

    # 保存引用
    st.session_state.current_references = references

    # 调用引擎回答
    answer_msg = engine.ask(question=question)
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer_msg.content,
    })


def _handle_concurrent_questions(questions: List[str]):
    """
    并发处理多个问题

    Args:
        questions: 用户输入的多个问题列表
    """
    if not st.session_state.qa_engine:
        st.session_state.qa_engine = get_qa_engine(st.session_state.api_key)

    engine = st.session_state.qa_engine
    if not engine:
        st.error("问答引擎未就绪，请检查配置")
        return

    retriever = engine.get_retriever()

    # 先添加所有用户消息
    for q in questions:
        st.session_state.messages.append({"role": "user", "content": q})

    # 单个问题处理函数（在线程池中执行）
    def _process_one(q: str) -> Dict:
        try:
            refs = retriever.retrieve(query=q, top_k=5)
            context = engine._format_context(refs)
            messages = [
                {"role": "system", "content": engine.SYSTEM_PROMPT},
                {"role": "user", "content": f"以下是与问题相关的技术文档内容：\n\n{context}\n\n请基于以上文档回答下面的问题。"},
                {"role": "user", "content": q},
            ]
            response = engine._client.chat.completions.create(
                model=engine.model,
                messages=messages,
                temperature=engine.temperature,
                max_tokens=engine.max_tokens,
                top_p=engine.top_p,
            )
            answer = response.choices[0].message.content or ""
            return {"answer": answer, "references": refs}
        except Exception as e:
            logger.error(f"并发处理问题失败 [{q[:30]}]: {e}")
            return {"answer": f"❌ 处理失败：{e}", "references": []}

    results: List[Optional[Dict]] = [None] * len(questions)

    with st.status(f"⚡ 并发处理 {len(questions)} 个问题...", expanded=True) as status:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(len(questions), 5)
        ) as pool:
            future_to_idx = {pool.submit(_process_one, q): i for i, q in enumerate(questions)}
            done = 0
            for future in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    results[idx] = {"answer": f"❌ 处理失败：{e}", "references": []}
                done += 1
                preview = questions[idx][:50] + ("..." if len(questions[idx]) > 50 else "")
                st.write(f"✅ [{done}/{len(questions)}] {preview}")

    # 按原始顺序添加回答
    for r in results:
        if r:
            st.session_state.messages.append({"role": "assistant", "content": r["answer"]})

    # 引用来源显示最后一个问题的结果
    if results and results[-1]:
        st.session_state.current_references = results[-1]["references"]


# ============================================================
# 主布局
# ============================================================
def main():
    """主入口：三栏布局"""
    # 初始化引擎（后台）
    if not st.session_state.qa_engine:
        with st.spinner("正在初始化 Modem RAG 引擎..."):
            st.session_state.qa_engine = get_qa_engine(st.session_state.api_key)

    # 每次页面加载都刷新向量库统计
    if st.session_state.qa_engine:
        vs = get_vector_store()
        if vs:
            st.session_state.vector_stats = vs.get_stats()
    
    # 初始化文件浏览器状态
    if "show_file_browser" not in st.session_state:
        st.session_state.show_file_browser = False
    if "files_to_process" not in st.session_state:
        st.session_state.files_to_process = None
    if "files_to_delete" not in st.session_state:
        st.session_state.files_to_delete = None
    
    # 处理批量操作请求
    doc_path = os.getenv("DOCS_ROOT", "./docs")
    
    if st.session_state.files_to_process:
        selected_files = st.session_state.files_to_process
        st.session_state.files_to_process = None
        success = process_selected_files(selected_files, doc_path)
        if success:
            # 更新向量库统计
            vs = get_vector_store()
            if vs:
                st.session_state.vector_stats = vs.get_stats()
                st.session_state.processed_files = set(vs.get_all_sources())
            st.success(f"成功处理 {len(selected_files)} 个文件！✅")
            # 重置文件选择状态
            for key in list(st.session_state.keys()):
                if key.startswith("chk_"):
                    st.session_state[key] = False

    if st.session_state.files_to_delete:
        selected_files = st.session_state.files_to_delete
        st.session_state.files_to_delete = None
        success = delete_selected_files(selected_files)
        if success:
            # 更新向量库统计
            vs = get_vector_store()
            if vs:
                st.session_state.vector_stats = vs.get_stats()
                st.session_state.processed_files = set(vs.get_all_sources())
            st.success(f"成功删除 {len(selected_files)} 个文件的向量数据！🗑️")
            # 重置文件选择状态
            for key in list(st.session_state.keys()):
                if key.startswith("chk_"):
                    st.session_state[key] = False
    
    # 显示文件浏览器窗口（如果启用）
    if st.session_state.show_file_browser:
        # 顶部导航栏
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown("### 📂 文件浏览器")
        with col3:
            if st.button("← 返回主页", key="close_file_browser", use_container_width=True):
                st.session_state.show_file_browser = False
                st.rerun()
        
        st.divider()
        render_file_browser(doc_path)
        return

    # 三栏布局（响应式）
    left_col, middle_col, right_col = st.columns([0.2, 4.3, 1.5])

    with left_col:
        render_sidebar()

    with middle_col:
        render_chat()

    with right_col:
        render_references()


if __name__ == "__main__":
    main()
