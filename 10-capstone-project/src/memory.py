"""
记忆系统模块

实现两层记忆：
1. 短期记忆：对话历史（滑动窗口 + 摘要）
2. 长期记忆：基于向量数据库的语义检索记忆
"""

import json
import time
from typing import Any
from dataclasses import dataclass, field


@dataclass
class Message:
    """单条消息"""
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)


class ConversationMemory:
    """对话记忆（短期记忆）
    
    维护当前会话的对话历史，使用滑动窗口控制长度。
    """
    
    def __init__(self, max_turns: int = 20, max_tokens_estimate: int = 8000):
        self.messages: list[Message] = []
        self.max_turns = max_turns
        self.max_tokens_estimate = max_tokens_estimate
        self.summary: str = ""  # 被压缩掉的历史的摘要
    
    def add(self, role: str, content: str, **metadata):
        """添加一条消息"""
        self.messages.append(Message(
            role=role,
            content=content,
            metadata=metadata
        ))
        self._trim()
    
    def get_messages(self, include_system: bool = True) -> list[dict]:
        """获取用于 API 调用的消息列表"""
        result = []
        
        # 如果有历史摘要，作为上下文注入
        if self.summary:
            result.append({
                "role": "system",
                "content": f"[对话历史摘要]\n{self.summary}"
            })
        
        for msg in self.messages:
            if not include_system and msg.role == "system":
                continue
            result.append({
                "role": msg.role,
                "content": msg.content
            })
        
        return result
    
    def _trim(self):
        """裁剪对话历史，保持在限制内"""
        # 按轮数裁剪（保留最近 N 轮）
        while len(self.messages) > self.max_turns * 2:
            # 移除最老的用户-助手对
            removed = self.messages[:2]
            self.messages = self.messages[2:]
            
            # 将移除的消息摘要保存
            for msg in removed:
                if msg.role in ("user", "assistant"):
                    self.summary += f"\n[{msg.role}]: {msg.content[:100]}..."
            
            # 限制摘要长度
            if len(self.summary) > 2000:
                self.summary = self.summary[-1500:]
    
    def clear(self):
        """清空对话历史"""
        self.messages.clear()
        self.summary = ""
    
    @property
    def turn_count(self) -> int:
        """当前对话轮数"""
        return sum(1 for m in self.messages if m.role == "user")


class VectorMemory:
    """向量记忆（长期记忆）
    
    使用简单的内存存储实现语义检索。
    生产环境应替换为 ChromaDB、Pinecone 等向量数据库。
    """
    
    def __init__(self):
        self.memories: list[dict] = []
        self._embeddings: list[list[float]] = []
    
    def add(self, content: str, metadata: dict = None):
        """存储一条记忆"""
        memory = {
            "id": len(self.memories),
            "content": content,
            "metadata": metadata or {},
            "timestamp": time.time()
        }
        self.memories.append(memory)
        
        # 在实际应用中，这里应该调用 Embedding API 生成向量
        # self._embeddings.append(get_embedding(content))
    
    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """检索相关记忆
        
        简化版：使用关键词匹配代替向量检索。
        实际应用应使用 Embedding 相似度搜索。
        """
        if not self.memories:
            return []
        
        # 简单的关键词相关性评分
        scored = []
        query_words = set(query.lower().split())
        
        for memory in self.memories:
            content_words = set(memory["content"].lower().split())
            # 计算 Jaccard 相似度
            intersection = query_words & content_words
            union = query_words | content_words
            score = len(intersection) / len(union) if union else 0
            scored.append((score, memory))
        
        # 按分数排序
        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored[:top_k] if _ > 0]
    
    def get_all(self) -> list[dict]:
        """获取所有记忆"""
        return self.memories.copy()


class MemoryManager:
    """记忆管理器
    
    统一管理短期和长期记忆，提供统一的存取接口。
    """
    
    def __init__(self, max_conversation_turns: int = 20, 
                 memory_top_k: int = 5):
        self.conversation = ConversationMemory(max_turns=max_conversation_turns)
        self.long_term = VectorMemory()
        self.memory_top_k = memory_top_k
        
        # 用户偏好记忆
        self.user_preferences: dict[str, Any] = {}
    
    def add_message(self, role: str, content: str, **metadata):
        """添加对话消息"""
        self.conversation.add(role, content, **metadata)
    
    def get_conversation(self) -> list[dict]:
        """获取对话历史"""
        return self.conversation.get_messages()
    
    def remember(self, content: str, metadata: dict = None):
        """保存一条长期记忆"""
        self.long_term.add(content, metadata)
    
    def recall(self, query: str) -> list[dict]:
        """检索相关记忆"""
        return self.long_term.search(query, top_k=self.memory_top_k)
    
    def set_preference(self, key: str, value: Any):
        """设置用户偏好"""
        self.user_preferences[key] = value
        # 同时存入长期记忆
        self.remember(
            f"用户偏好: {key} = {value}",
            metadata={"type": "preference", "key": key}
        )
    
    def get_preference(self, key: str, default: Any = None) -> Any:
        """获取用户偏好"""
        return self.user_preferences.get(key, default)
    
    def get_context_for_query(self, query: str) -> str:
        """为查询构建上下文（结合对话历史和长期记忆）"""
        context_parts = []
        
        # 检索相关长期记忆
        relevant_memories = self.recall(query)
        if relevant_memories:
            context_parts.append("## 相关记忆")
            for mem in relevant_memories:
                context_parts.append(f"- {mem['content']}")
        
        # 用户偏好
        if self.user_preferences:
            context_parts.append("\n## 用户偏好")
            for k, v in self.user_preferences.items():
                context_parts.append(f"- {k}: {v}")
        
        return "\n".join(context_parts) if context_parts else ""
    
    def stats(self) -> dict:
        """记忆系统统计信息"""
        return {
            "conversation_turns": self.conversation.turn_count,
            "conversation_messages": len(self.conversation.messages),
            "long_term_memories": len(self.long_term.memories),
            "user_preferences": len(self.user_preferences),
            "has_summary": bool(self.conversation.summary)
        }
