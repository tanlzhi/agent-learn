"""
核心 Agent 类

实现基于 ReAct 模式的 AI 研究助手，整合工具调用、记忆系统和 RAG。
"""

import json
import time
from typing import Any
from dataclasses import dataclass, field

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

from .tools import ToolRegistry
from .memory import MemoryManager
from .rag import RAGEngine


@dataclass
class AgentStep:
    """Agent 的一个推理步骤"""
    step_num: int
    thought: str = ""
    action: str = ""
    action_input: dict = field(default_factory=dict)
    observation: str = ""
    timestamp: float = field(default_factory=time.time)


class ResearchAgent:
    """AI 研究助手
    
    基于 ReAct (Reasoning + Acting) 模式的 Agent，具备：
    - 多工具调用能力
    - 对话记忆与长期记忆
    - RAG 知识检索
    - 自省与纠错机制
    """
    
    def __init__(self, config=None):
        """
        Args:
            config: AppConfig 实例，为 None 时使用默认配置
        """
        if config is None:
            from config import AppConfig
            config = AppConfig()
        
        self.config = config
        
        # 初始化组件
        self.tools = ToolRegistry()
        self.memory = MemoryManager(
            max_conversation_turns=config.memory.max_conversation_turns,
            memory_top_k=config.memory.memory_top_k
        )
        self.rag = RAGEngine(
            chunk_size=config.rag.chunk_size,
            chunk_overlap=config.rag.chunk_overlap,
            retrieval_top_k=config.rag.retrieval_top_k
        )
        
        # 初始化 LLM 客户端
        if OpenAI and config.model.api_key:
            self.client = OpenAI(
                api_key=config.model.api_key,
                base_url=config.model.base_url
            )
        else:
            self.client = None
        
        # 推理历史
        self.steps: list[AgentStep] = []
        self.total_tokens = 0
        self.total_cost = 0.0
    
    def chat(self, user_input: str) -> str:
        """处理用户输入并返回回答
        
        这是 Agent 的主入口函数，实现完整的 ReAct 推理循环。
        """
        if not self.client:
            return "❌ 未安装 openai 库，请运行: pip install openai"
        
        # 记录用户消息
        self.memory.add_message("user", user_input)
        
        # 构建上下文
        context = self._build_context(user_input)
        
        # ReAct 循环
        max_steps = self.config.agent.max_steps
        final_response = ""
        
        for step_num in range(1, max_steps + 1):
            if self.config.agent.verbose:
                print(f"\n🔄 Step {step_num}/{max_steps}")
            
            # 调用 LLM
            messages = self._build_messages(context, user_input)
            response = self._call_llm(messages)
            
            if response is None:
                final_response = "抱歉，调用 AI 模型时出现错误。请检查 API Key 配置。"
                break
            
            # 检查是否有工具调用
            if response.tool_calls:
                # 执行工具调用
                for tool_call in response.tool_calls:
                    step = AgentStep(step_num=step_num)
                    
                    func_name = tool_call.function.name
                    func_args = json.loads(tool_call.function.arguments)
                    
                    step.action = func_name
                    step.action_input = func_args
                    
                    if self.config.agent.verbose:
                        print(f"  🔧 调用工具: {func_name}({json.dumps(func_args, ensure_ascii=False)[:100]})")
                    
                    # 执行工具
                    result = self.tools.call(func_name, **func_args)
                    step.observation = result
                    
                    if self.config.agent.verbose:
                        print(f"  📋 结果: {result[:200]}")
                    
                    self.steps.append(step)
                    
                    # 将工具结果加入消息
                    self.memory.add_message("assistant", "", tool_calls=[{
                        "id": tool_call.id,
                        "function": {"name": func_name, "arguments": tool_call.function.arguments}
                    }])
                    self.memory.add_message("tool", result, tool_call_id=tool_call.id, name=func_name)
            else:
                # 没有工具调用，说明 Agent 直接给出了回答
                final_response = response.content or ""
                break
        
        if not final_response:
            final_response = "抱歉，我在处理你的请求时遇到了困难，请尝试重新描述你的问题。"
        
        # Reflection：自省检查
        if self.config.agent.enable_reflection and final_response:
            final_response = self._reflect(user_input, final_response)
        
        # 记录助手回答
        self.memory.add_message("assistant", final_response)
        
        # 提取关键信息存入长期记忆
        self._extract_and_remember(user_input, final_response)
        
        return final_response
    
    def _build_context(self, query: str) -> str:
        """构建查询上下文"""
        parts = []
        
        # RAG 检索
        rag_context = self.rag.build_context(query)
        if rag_context:
            parts.append(rag_context)
        
        # 长期记忆检索
        memory_context = self.memory.get_context_for_query(query)
        if memory_context:
            parts.append(memory_context)
        
        return "\n\n".join(parts)
    
    def _build_messages(self, context: str, user_input: str) -> list[dict]:
        """构建 LLM 消息列表"""
        system_prompt = self.config.agent.system_prompt.format(
            name=self.config.agent.name
        )
        
        # 注入上下文
        if context:
            system_prompt += f"\n\n## 上下文信息\n{context}"
        
        messages = [{"role": "system", "content": system_prompt}]
        
        # 添加对话历史
        conversation = self.memory.get_conversation()
        messages.extend(conversation)
        
        return messages
    
    def _call_llm(self, messages: list[dict]):
        """调用 LLM"""
        try:
            response = self.client.chat.completions.create(
                model=self.config.model.primary_model,
                messages=messages,
                tools=self.tools.get_openai_tools_schema(),
                tool_choice="auto",
                temperature=self.config.model.temperature,
                max_tokens=self.config.model.max_tokens
            )
            
            # 追踪 Token 使用
            if response.usage:
                self.total_tokens += response.usage.total_tokens
            
            return response.choices[0].message
        
        except Exception as e:
            print(f"❌ LLM 调用失败: {e}")
            return None
    
    def _reflect(self, question: str, answer: str) -> str:
        """自省：检查回答质量，必要时修正"""
        reflection_prompt = f"""请检查以下回答是否存在问题：

**用户问题**: {question}
**当前回答**: {answer}

检查要点：
1. 是否有事实错误？
2. 是否回答了用户的问题？
3. 是否有遗漏的重要信息？

如果回答没有问题，直接返回原文。
如果有问题，返回修正后的版本。"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.config.model.fast_model,  # 用轻量模型做自省
                messages=[{"role": "user", "content": reflection_prompt}],
                temperature=0.0,
                max_tokens=self.config.model.max_tokens
            )
            
            reflected = response.choices[0].message.content
            
            # 如果自省结果与原回答差异较大，使用自省版本
            if reflected and len(reflected) > len(answer) * 0.5:
                return reflected
            
            return answer
        
        except Exception:
            # 自省失败不影响主流程
            return answer
    
    def _extract_and_remember(self, question: str, answer: str):
        """从对话中提取关键信息存入长期记忆"""
        # 简单启发式：如果用户表达了偏好，记录下来
        preference_keywords = ["喜欢", "偏好", "请用", "我要", "我是", "我在"]
        for kw in preference_keywords:
            if kw in question:
                self.memory.remember(
                    f"用户说: {question}",
                    metadata={"type": "user_preference"}
                )
                break
    
    def add_knowledge(self, content: str, source: str = "") -> str:
        """添加知识到 RAG 知识库"""
        doc_id = self.rag.add_document(content, source)
        return f"已添加文档到知识库 (ID: {doc_id})"
    
    def add_knowledge_file(self, file_path: str) -> str:
        """从文件添加知识"""
        doc_id = self.rag.add_file(file_path)
        if doc_id:
            return f"已添加文件 {file_path} 到知识库 (ID: {doc_id})"
        return f"添加文件失败: {file_path}"
    
    def status(self) -> dict:
        """获取 Agent 状态"""
        return {
            "name": self.config.agent.name,
            "model": self.config.model.primary_model,
            "tools": self.tools.list_tools(),
            "memory": self.memory.stats(),
            "knowledge_base": self.rag.stats(),
            "total_tokens": self.total_tokens,
            "total_steps": len(self.steps)
        }
    
    def print_status(self):
        """打印 Agent 状态"""
        s = self.status()
        print(f"\n🤖 {s['name']} 状态")
        print("=" * 40)
        print(f"  模型: {s['model']}")
        print(f"  工具: {', '.join(s['tools'])}")
        print(f"  对话轮数: {s['memory']['conversation_turns']}")
        print(f"  长期记忆: {s['memory']['long_term_memories']} 条")
        print(f"  知识库文档: {s['knowledge_base']['documents']} 个")
        print(f"  知识库分块: {s['knowledge_base']['chunks']} 个")
        print(f"  总 Token: {s['total_tokens']}")
        print(f"  总步骤: {s['total_steps']}")
        print("=" * 40)
