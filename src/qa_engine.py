"""
问答引擎模块
基于 RAG 的检索增强生成，支持多轮对话和引用溯源
"""

import json
import os
from pathlib import Path
from typing import List, Optional, Dict, Any, Generator
from dataclasses import dataclass, field
from datetime import datetime

import yaml
from dotenv import load_dotenv
from openai import OpenAI
from loguru import logger

from src.retriever import ModemRetriever

# 加载 .env 文件（从项目根目录）
_env_path = Path(__file__).parent.parent / ".env"
if _env_path.exists():
    load_dotenv(str(_env_path))
    logger.info(f"已加载环境变量: {_env_path}")


# ============================================================
# 数据类型定义
# ============================================================
@dataclass
class Message:
    """对话消息"""
    role: str                            # user / assistant / system
    content: str                         # 消息内容
    timestamp: str = ""                  # 时间戳
    references: List[Dict] = field(default_factory=list)  # 引用来源

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()


@dataclass
class Conversation:
    """对话记录"""
    messages: List[Message] = field(default_factory=list)
    session_id: str = ""
    created_at: str = ""

    def __post_init__(self):
        if not self.created_at:
            self.created_at = datetime.now().isoformat()


# ============================================================
# 问答引擎
# ============================================================
class QaEngine:
    """
    RAG 问答引擎

    流程:
      1. 检索相关知识
      2. 构建 Prompt（上下文 + 历史 + 问题）
      3. 调用 LLM 生成回答
      4. 解析引用来源
    """

    # 系统提示词
    SYSTEM_PROMPT = """你是一个专业的 Modem（调制解调器）技术顾问，精通 3GPP 标准、高通/MTK 芯片方案和移动通信协议栈。

请基于提供的技术文档内容回答用户的问题，遵循以下原则：

1. **基于事实**：只使用提供的上下文信息回答问题，不要编造信息
2. **标注来源**：在回答中引用具体文档来源，如 [文档名]
3. **专业准确**：使用正确的 3GPP 术语，中英文均可
4. **技术深度**：可以涉及协议栈细节、信令流程、参数配置等技术内容
5. **诚实承认**：如果上下文不足以回答问题，明确告知用户

回答格式：
- 先给出简洁的结论
- 再展开技术细节
- 最后标注参考来源"""

    def __init__(self, config_path: str = "config.yaml", api_key: Optional[str] = None):
        """
        初始化问答引擎

        Args:
            config_path: 配置文件路径
            api_key: DeepSeek API Key（可选，优先于 .env 配置）
        """
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        llm_cfg = self.config.get("llm", {})

        # 初始化 OpenAI 兼容客户端（连接 DeepSeek / 任意 OpenAI 兼容 API）
        resolved_key = api_key or os.getenv("DEEPSEEK_API_KEY", "")
        self._client = OpenAI(
            api_key=resolved_key,
            base_url=os.getenv("DEEPSEEK_API_BASE", llm_cfg.get("api_base", "https://api.deepseek.com/v1")),
        )
        self.model = os.getenv("DEEPSEEK_MODEL", llm_cfg.get("model", "deepseek-chat"))
        self.temperature = llm_cfg.get("temperature", 0.3)
        self.max_tokens = llm_cfg.get("max_tokens", 2000)
        self.top_p = llm_cfg.get("top_p", 0.9)

        # 初始化检索器
        self._retriever = ModemRetriever(config_path)

        # 对话上下文
        self.current_conversation = Conversation()

        logger.info(f"问答引擎初始化: model={self.model}")

    def get_retriever(self) -> ModemRetriever:
        """获取检索引擎"""
        return self._retriever

    def ask(
        self,
        question: str,
        top_k: int = 5,
        platform: Optional[str] = None,
        tech_gen: Optional[str] = None,
    ) -> Message:
        """
        提问并获取回答（非流式）

        Args:
            question: 用户问题
            top_k: 检索数量
            platform: 芯片平台过滤
            tech_gen: 技术代际过滤

        Returns:
            Assistant 的回复消息（含引用）
        """
        # 1. 检索相关知识
        references = self._retriever.retrieve(
            query=question,
            top_k=top_k,
            platform=platform,
            tech_gen=tech_gen,
        )

        # 2. 构建上下文
        context = self._format_context(references)

        # 3. 构建消息历史
        messages = self._build_messages(question, context)

        # 4. 调用 LLM
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                top_p=self.top_p,
            )
            answer = response.choices[0].message.content or ""
        except Exception as e:
            logger.error(f"LLM 调用失败: {e}")
            answer = f"抱歉，AI 模型调用失败：{e}"

        # 5. 保存对话
        user_msg = Message(role="user", content=question)
        assistant_msg = Message(
            role="assistant",
            content=answer,
            references=references,
        )
        self.current_conversation.messages.append(user_msg)
        self.current_conversation.messages.append(assistant_msg)

        return assistant_msg

    def ask_stream(
        self,
        question: str,
        top_k: int = 5,
        platform: Optional[str] = None,
        tech_gen: Optional[str] = None,
    ) -> Generator[str, None, None]:
        """
        提问并流式获取回答

        Args:
            question: 用户问题
            top_k: 检索数量
            platform: 芯片平台过滤
            tech_gen: 技术代际过滤

        Yields:
            回答文本片段
        """
        # 1. 检索
        references = self._retriever.retrieve(
            query=question,
            top_k=top_k,
            platform=platform,
            tech_gen=tech_gen,
        )

        # 2. 构建上下文和消息
        context = self._format_context(references)
        messages = self._build_messages(question, context)

        # 3. 流式调用 LLM
        full_answer = ""
        try:
            stream = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                top_p=self.top_p,
                stream=True,
            )
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    full_answer += content
                    yield content

        except Exception as e:
            logger.error(f"流式 LLM 调用失败: {e}")
            yield f"\n\n抱歉，AI 模型调用失败：{e}"

        # 4. 保存对话
        user_msg = Message(role="user", content=question)
        assistant_msg = Message(
            role="assistant",
            content=full_answer,
            references=references,
        )
        self.current_conversation.messages.append(user_msg)
        self.current_conversation.messages.append(assistant_msg)

    def clear_history(self):
        """清空对话历史"""
        self.current_conversation = Conversation()
        logger.info("对话历史已清空")

    def get_history(self) -> List[Message]:
        """获取对话历史"""
        return self.current_conversation.messages

    # ============================================================
    # 内部方法
    # ============================================================

    def _format_context(self, references: List[Dict]) -> str:
        """
        将检索结果格式化为上下文文本
        """
        if not references:
            return "未找到相关文档内容。"

        parts = []
        for i, ref in enumerate(references, 1):
            source = ref.get("metadata", {}).get("source", "未知来源")
            section = ref.get("metadata", {}).get("section", "")
            platform = ref.get("metadata", {}).get("platform", "")
            content = ref.get("content", "")
            header = f"[{i}] 来源: {source}"
            if section:
                header += f" | 章节: {section}"
            if platform and platform != "unknown":
                header += f" | 平台: {platform}"
            parts.append(f"{header}\n{content}\n")

        return "\n".join(parts)

    def _build_messages(self, question: str, context: str) -> List[Dict]:
        """
        构建 LLM 消息列表

        包含: 系统提示 + 知识上下文 + 对话历史 + 当前问题
        """
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": f"以下是与问题相关的技术文档内容：\n\n{context}\n\n请基于以上文档回答下面的问题。"},
        ]

        # 添加上下文历史（最近 3 轮）
        history = self.current_conversation.messages[-6:]  # 最近 3 轮对话
        for msg in history:
            messages.append({"role": msg.role, "content": msg.content})

        # 当前问题
        messages.append({"role": "user", "content": question})

        return messages

