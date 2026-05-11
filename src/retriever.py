"""
检索引擎模块
支持混合检索（向量 + 关键词）、平台过滤、技术代际过滤
"""

import re
from typing import List, Optional, Dict, Any
import yaml
from loguru import logger

from src.vector_store import VectorStore


class ModemRetriever:
    """
    Modem 领域检索引擎

    功能:
      - 混合检索（向量相似度 + 关键词）
      - 芯片平台过滤（高通/MTK）
      - 技术代际过滤（4G/5G/6G）
      - 检索结果重排序和溯源
    """

    # 中英文术语对照词典
    TERM_DICT = {
        "无线承载":   "DRB",
        "信令承载":   "SRB",
        "分组数据":   "PDU",
        "服务质量":   "QoS",
        "无线链路":   "RL",
        "无线资源控制": "RRC",
        "非接入层":   "NAS",
        "接入层":     "AS",
        "小区":       "Cell",
        "小区组":     "CG",
        "主小区组":   "MCG",
        "辅小区组":   "SCG",
        "带宽部分":   "BWP",
        "搜索空间":   "Search Space",
        "控制资源集": "CORESET",
        "下行链路":   "DL",
        "上行链路":   "UL",
        "侧行链路":   "SL",
        "多输入多输出": "MIMO",
        "正交频分复用": "OFDM",
        "循环前缀":   "CP",
        "调制编码方案": "MCS",
        "混合自动重传": "HARQ",
        "自动重传":   "ARQ",
        "波束":       "Beam",
        "波束失败":   "Beam Failure",
        "波束恢复":   "Beam Recovery",
        "随机接入":   "RACH",
        "物理下行共享信道": "PDSCH",
        "物理上行共享信道": "PUSCH",
        "物理下行控制信道": "PDCCH",
        "物理上行控制信道": "PUCCH",
        "同步信号块": "SSB",
        "信道状态信息": "CSI",
        "探测参考信号": "SRS",
        "参考信号":   "RS",
        "跟踪区域":   "TA",
        "跟踪区域码": "TAC",
        "公共陆地移动网": "PLMN",
        "网络切片":   "Network Slice",
        "切片":       "Slice",
        "单网络切片选择": "S-NSSAI",
        "协议数据单元": "PDU",
        "服务质量流": "QoS Flow",
        "数据无线承载": "DRB",
        "信令无线承载": "SRB",
        "主小区":     "PCell",
        "主辅小区":   "PSCell",
        "辅小区":     "SCell",
        "小区重选":   "Cell Reselection",
        "小区切换":   "Handover",
        "条件切换":   "CHO",
        "双连接":     "DC",
        "多连接":     "MC",
        "载波聚合":   "CA",
        "补充上行":   "SUL",
        "频分双工":   "FDD",
        "时分双工":   "TDD",
    }

    def __init__(self, config_path: str = "config.yaml"):
        """
        初始化检索引擎

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        ret_cfg = config.get("retrieval", {})
        self.score_threshold = ret_cfg.get("score_threshold", 0.6)
        self.hybrid_search = ret_cfg.get("hybrid_search", True)
        self.keyword_weight = ret_cfg.get("keyword_weight", 0.3)
        self.vector_weight = ret_cfg.get("vector_weight", 0.7)

        self._vector_store = VectorStore(config_path)
        logger.info(f"检索引擎初始化: hybrid={self.hybrid_search}, threshold={self.score_threshold}")

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        platform: Optional[str] = None,
        tech_gen: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        执行混合检索

        Args:
            query: 用户问题
            top_k: 返回结果数量
            platform: 芯片平台过滤 (qualcomm/mtk)
            tech_gen: 技术代际过滤 (4G/5G/6G)

        Returns:
            [{"chunk_id", "content", "metadata", "score", "source"}, ...]
        """
        # 1. 构建过滤条件
        filter_conditions = self._build_filter(platform, tech_gen)

        # 2. 查询扩展（中英文术语映射）
        expanded_query = self._expand_query(query)

        # 3. 执行检索
        if self.hybrid_search:
            results = self._hybrid_search(expanded_query, top_k, filter_conditions)
        else:
            results = self._vector_store.similarity_search(
                expanded_query, top_k, filter_conditions, self.score_threshold
            )

        # 4. 补充来源信息
        for item in results:
            source = item.get("metadata", {}).get("source", "")
            item["source"] = source

        logger.debug(f"检索完成: '{query}' → {len(results)} 条结果")
        return results

    def get_vector_store(self) -> VectorStore:
        """获取底层的向量库管理器"""
        return self._vector_store

    # ============================================================
    # 内部方法
    # ============================================================

    def _build_filter(
        self,
        platform: Optional[str] = None,
        tech_gen: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        构建 ChromaDB 过滤条件

        ChromaDB 支持 $and/$or/$eq 等操作符
        """
        conditions = []
        if platform and platform != "all":
            conditions.append({"platform": {"$eq": platform}})
        if tech_gen and tech_gen != "all":
            conditions.append({"tech_gen": {"$eq": tech_gen}})

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    def _expand_query(self, query: str) -> str:
        """
        查询扩展：将中文术语映射为英文（反向映射）

        例如 "无线资源控制" → "无线资源控制 RRC"
        """
        expanded = query
        for zh, en in self.TERM_DICT.items():
            if zh in expanded:
                expanded = expanded.replace(zh, f"{zh} {en}")
        return expanded

    def _hybrid_search(
        self,
        query: str,
        top_k: Optional[int],
        filter_conditions: Optional[Dict],
    ) -> List[Dict[str, Any]]:
        """
        混合检索：向量相似度 + 关键词加权

        使用加权融合策略:
          final_score = vector_weight * vector_score + keyword_weight * keyword_score
        """
        k = top_k or 5
        # 多取一些结果用于融合
        fetch_k = max(k * 3, 15)

        # 向量检索
        vector_results = self._vector_store.similarity_search(
            query, fetch_k, filter_conditions, 0.0
        )

        # 关键词检索
        keyword_results = self._vector_store.keyword_search(
            query, fetch_k, filter_conditions
        )

        # 融合结果
        score_map = {}

        for item in vector_results:
            score_map[item["chunk_id"]] = {
                **item,
                "vector_score": item["score"],
                "keyword_score": 0.0,
            }

        for item in keyword_results:
            if item["chunk_id"] in score_map:
                score_map[item["chunk_id"]]["keyword_score"] = item["score"]
            else:
                score_map[item["chunk_id"]] = {
                    **item,
                    "vector_score": 0.0,
                    "keyword_score": item["score"],
                }

        # 计算加权得分
        fused = []
        for item in score_map.values():
            final_score = (
                self.vector_weight * item["vector_score"]
                + self.keyword_weight * item["keyword_score"]
            )
            if final_score >= self.score_threshold:
                item["score"] = round(final_score, 4)
                fused.append(item)

        # 按得分排序
        fused.sort(key=lambda x: x["score"], reverse=True)
        return fused[:k]
