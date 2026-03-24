"""
AI 研究助手 — 项目配置

集中管理所有配置项，包括模型选择、API 参数、系统提示词等。
"""

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


@dataclass
class ModelConfig:
    """模型配置
    
    默认使用腾讯混元（hunyuan-lite 免费）。
    如需使用阿里千问，请修改下方默认值：
      - api_key 改为 os.getenv("DASHSCOPE_API_KEY", "")
      - base_url 改为 "https://dashscope.aliyuncs.com/compatible-mode/v1"
      - primary_model 改为 "qwen-plus"
      - fast_model 改为 "qwen-turbo"
      - embedding_model 改为 "text-embedding-v3"
    """
    # === API 连接配置 ===
    api_key: str = ""
    base_url: str = "https://api.hunyuan.cloud.tencent.com/v1"
    # 主模型（用于复杂推理）
    primary_model: str = "hunyuan-lite"
    # 轻量模型（用于简单任务）
    fast_model: str = "hunyuan-lite"
    # Embedding 模型
    embedding_model: str = "hunyuan-embedding"
    # 温度参数
    temperature: float = 0.7
    # 最大 Token 数
    max_tokens: int = 4096
    
    def __post_init__(self):
        if not self.api_key:
            self.api_key = os.getenv("HUNYUAN_API_KEY", "")


@dataclass
class MemoryConfig:
    """记忆系统配置"""
    # 对话历史最大轮数
    max_conversation_turns: int = 20
    # 向量记忆库路径
    vector_store_path: str = "./data/memory_store"
    # 检索 top-k
    memory_top_k: int = 5


@dataclass
class RAGConfig:
    """RAG 配置"""
    # 知识库存储路径
    knowledge_base_path: str = "./data/knowledge_base"
    # 文档分块大小
    chunk_size: int = 500
    # 分块重叠
    chunk_overlap: int = 50
    # 检索 top-k
    retrieval_top_k: int = 3


@dataclass
class AgentConfig:
    """Agent 配置"""
    # Agent 名称
    name: str = "AI 研究助手"
    # 最大推理步数（防止无限循环）
    max_steps: int = 10
    # 是否启用 Reflection
    enable_reflection: bool = True
    # 是否启用详细日志
    verbose: bool = True
    
    # 系统提示词
    system_prompt: str = """你是一个专业的 AI 研究助手，名叫"{name}"。

## 你的能力
- 搜索和检索网络上的最新信息
- 解析和理解各种文档
- 进行数学计算和数据分析
- 生成结构化的研究报告
- 记住用户的偏好和历史研究主题

## 工作原则
1. **准确性优先**：如果不确定某个信息，明确告知用户，不要编造
2. **结构化输出**：用清晰的标题、列表、表格组织回答
3. **引用来源**：当引用外部信息时，说明信息来源
4. **主动思考**：不只是回答问题，还要思考用户可能需要的相关信息
5. **高效工具使用**：选择最合适的工具完成任务，避免不必要的调用

## 回答风格
- 简洁明了，避免冗余
- 使用中文回答
- 技术术语保留英文原文并附中文解释
- 代码示例使用 markdown 代码块"""


@dataclass
class AppConfig:
    """应用总配置"""
    model: ModelConfig = field(default_factory=ModelConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    
    def validate(self) -> list[str]:
        """验证配置，返回错误列表"""
        errors = []
        if not self.model.api_key:
            errors.append(
                "未设置 LLM API Key。请设置 HUNYUAN_API_KEY（混元）或 DASHSCOPE_API_KEY（千问）环境变量"
            )
        return errors


# 全局配置实例
config = AppConfig()
