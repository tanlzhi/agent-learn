# 模块 5：记忆系统

> 预估学习时长：5 小时 | 难度：⭐⭐⭐ | 前置知识：模块 1-4

## 学习目标

- 理解 Agent 记忆系统的分类和设计
- 实现对话记忆管理（滑动窗口、摘要压缩）
- 使用向量数据库实现语义记忆
- 构建一个具备长期记忆的 Agent

## 核心概念

### 为什么需要记忆？

LLM 本质是**无状态**的 — 每次调用都是独立的。要让 Agent 在多轮对话中保持连贯，或记住用户的偏好，必须人为构建记忆系统。

### 记忆类型

| 类型 | 说明 | 实现方式 |
|------|------|---------|
| **短期记忆** | 当前对话的上下文 | messages 列表 |
| **长期记忆** | 跨对话持久化的知识 | 向量数据库 / 文件存储 |
| **工作记忆** | 当前任务的中间状态 | Agent 内部变量 |
| **语义记忆** | 基于含义检索的知识 | Embedding + 向量检索 |

### 记忆管理的核心挑战

1. **Context Window 有限** — 不能无限塞入历史消息
2. **信息检索** — 从大量记忆中找到当前最相关的
3. **记忆更新** — 新信息可能修正旧记忆
4. **遗忘策略** — 什么信息该保留，什么该丢弃

## 动手实践

### Notebook 练习

1. **[01_conversation_memory.ipynb](./notebooks/01_conversation_memory.ipynb)** — 对话记忆管理
2. **[02_vector_memory.ipynb](./notebooks/02_vector_memory.ipynb)** — 向量数据库记忆

### 代码示例

- **[memory_agent.py](./examples/memory_agent.py)** — 具备长期记忆的对话 Agent

## 参考资料

- [ChromaDB 文档](https://docs.trychroma.com/)
- [OpenAI Embedding 指南](https://platform.openai.com/docs/guides/embeddings)
