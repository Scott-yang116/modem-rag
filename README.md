# 📡 Modem RAG 智能知识库

基于 **RAG（检索增强生成）** 架构的 Modem 协议栈专属 AI 专家系统，覆盖 5G NR / LTE / NSA / SA 等 3GPP 协议全栈技术问答。

## ✨ 功能

- **智能问答** — 基于语义检索 + 大语言模型，精准回答 Modem 技术问题
- **多问并发** — 一次输入多个问题，并行处理
- **检索溯源** — 每个回答均附带原文引用，可验证可追溯
- **文件浏览器** — 可视化浏览/管理知识库文档
- **网页端 API Key 配置** — 无需编辑配置文件，直接在界面输入

## 🚀 快速开始

### 1. 环境要求

- Python 3.10+
- 操作系统：Windows / Linux / macOS

### 2. 安装依赖

```bash
# 创建虚拟环境（推荐）
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 3. 配置 API Key

方式一（界面配置，推荐）：
```bash
# 启动服务后，在网页侧边栏直接输入 API Key
streamlit run src/web_ui.py
```

方式二（配置文件）：
```bash
cp .env.example .env
# 编辑 .env 填入你的 DeepSeek API Key
```

> API Key 申请地址：[DeepSeek Platform](https://platform.deepseek.com/api_keys)

### 4. 启动服务

```bash
streamlit run src/web_ui.py
```

浏览器自动打开 `http://localhost:8501`

### 5. 准备知识库

项目已预置了向量数据库（`chroma_db/`），启动后即可直接问答。

如需添加新文档：
1. 将文档放入 `./docs/` 目录（支持 PDF / DOCX / MD / TXT）
2. 在网页侧边栏点击「处理全部文档」或使用文件浏览器选择处理

## 📁 项目结构

```
modem-rag/
├── src/
│   ├── web_ui.py              # Streamlit Web 界面
│   ├── qa_engine.py           # 问答引擎（检索 + LLM 调用）
│   ├── retriever.py           # 语义检索器
│   ├── embedding.py           # BGE 向量编码
│   ├── vector_store.py        # 向量数据库操作
│   ├── document_loader.py     # 文档加载器
│   ├── document_processor.py  # 文档处理流水线
│   └── text_splitter.py       # 智能文本切片
├── chroma_db/                 # 预构建向量数据库（开箱即用）
├── config.yaml                # 系统配置
├── .env.example               # 环境变量模板
├── requirements.txt           # Python 依赖
└── start.bat                  # Windows 一键启动脚本
```

## ⚙️ 技术栈

| 组件 | 方案 |
|------|------|
| 向量编码 | BAAI/bge-large-zh-v1.5 |
| 向量数据库 | ChromaDB |
| 大语言模型 | DeepSeek Chat |
| Web UI | Streamlit |
| 文档解析 | PyPDF / python-docx / markdown |

## ⚠️ 注意事项

- 首次运行会自动下载 BGE Embedding 模型（约 2GB），需要网络连接
- 文档资料（`docs/` 目录）未包含在 Git 仓库中，请单独获取
- 请勿提交 `.env` 文件（含 API Key）到 Git 仓库
