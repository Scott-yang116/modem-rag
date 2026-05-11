# 文件浏览器功能实现说明

## 新增功能

为 Modem RAG 的 web_ui.py 添加了可视化文件浏览器功能，包含以下特性：

### 1. 目录树显示 📂
- 递归扫描 docs 目录，显示完整的树形结构
- 使用 `st.expander` 实现可折叠的目录节点
- 自动识别文件类型并显示对应图标（📕PDF, 📘DOCX, 📊PPTX 等）

### 2. 文件选择 ☑️
- 每个文件前有复选框，支持多选
- 使用 session_state 保存选中状态
- 实时显示已选择文件数量

### 3. 处理状态标记 ✅⚪
- 从 VectorStore 获取已处理文件列表（通过 `get_all_sources()`）
- 已处理文件显示 ✅ 标记
- 未处理文件显示 ⚪ 标记

### 4. 批量操作按钮
- **✅ 处理选中文件**: 将选中的文件添加到向量库
- **🗑️ 删除选中文件**: 从向量库删除选中文件的向量数据
- **🔄 刷新**: 重置所有选择状态并重新扫描目录

### 5. 文件预览 👁️
- 点击文件旁的 👁️ 按钮显示详细信息
- 显示内容：文件名、路径、类型、大小、修改时间、处理状态

### 6. 统计信息 📊
- 总文件数
- 已处理文件数
- 待处理文件数

## 使用方法

1. 启动 Streamlit 应用：
   ```bash
   streamlit run src/web_ui.py
   ```

2. 在左侧边栏的"文档管理"面板中，点击"📂 打开文件浏览器"

3. 在文件浏览器中：
   - 勾选需要处理的文件
   - 点击"✅ 处理选中文件"进行批量处理
   - 或点击"🗑️ 删除选中文件"删除已处理文件的向量数据

4. 点击文件旁的 👁️ 按钮查看文件详细信息

## 技术实现

### 新增函数

| 函数名 | 功能 |
|--------|------|
| `scan_docs_directory()` | 递归扫描目录，返回树形结构 |
| `get_file_type_icon()` | 根据文件后缀返回图标 |
| `format_file_size()` | 格式化文件大小显示 |
| `format_timestamp()` | 格式化时间戳显示 |
| `render_file_tree()` | 递归渲染文件树（可折叠） |
| `get_selected_files()` | 获取所有选中的文件路径 |
| `render_file_browser()` | 渲染完整的文件浏览器面板 |
| `process_selected_files()` | 处理选中的文件（批量） |
| `delete_selected_files()` | 删除选中文件的向量数据 |

### Session State 扩展

```python
st.session_state.file_selection      # 选中的文件集合
st.session_state.processed_files     # 已处理文件集合
st.session_state.file_browser_expanded  # 目录展开状态
st.session_state.show_file_browser   # 是否显示文件浏览器
st.session_state.preview_file        # 当前预览的文件信息
st.session_state.files_to_process    # 待处理的文件列表
st.session_state.files_to_delete     # 待删除的文件列表
```

### 向后兼容性

- 保留原有的"处理全部文档"功能
- 不影响现有的聊天和检索功能
- 文件浏览器作为可选面板，按需打开/关闭

## 文件变更

- **修改**: `src/web_ui.py` - 添加文件浏览器功能
- **新增**: `FILE_BROWSER_FEATURES.md` - 功能说明文档

## 依赖

无需额外依赖，使用现有库：
- streamlit
- pathlib
- chromadb (通过 VectorStore)
