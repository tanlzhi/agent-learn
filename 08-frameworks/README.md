# 模块 8：主流框架实战

> 预估学习时长：8 小时 | 难度：⭐⭐⭐ | 前置知识：模块 1-7

## 学习目标

- 掌握 LangChain 的核心概念和组件
- 使用 LangGraph 构建基于状态图的 Agent
- 使用 CrewAI 快速搭建多 Agent 系统
- 理解各框架的适用场景和选型依据

## 核心概念

### 为什么使用框架？

前面几个模块我们从零实现了 Agent 的各个组件。在实际项目中，框架帮你：
- **减少重复工作** — 常见组件开箱即用
- **最佳实践** — 经过社区验证的设计模式
- **生态整合** — 与各种 LLM、向量数据库、工具的无缝对接
- **可观测性** — 内置日志、追踪和调试能力

### 框架对比

| 框架 | 核心理念 | 优势 | 适用场景 |
|------|---------|------|---------|
| **LangChain** | 链式组合 | 生态丰富、社区大 | 快速原型、RAG |
| **LangGraph** | 状态图 | 精确控制流程、可视化 | 复杂多步 Agent |
| **CrewAI** | 角色协作 | 多 Agent 开箱即用 | 团队协作任务 |

## 动手实践

### Notebook 练习

1. **[01_langchain.ipynb](./notebooks/01_langchain.ipynb)** — LangChain 核心概念
2. **[02_langgraph.ipynb](./notebooks/02_langgraph.ipynb)** — LangGraph 状态图 Agent
3. **[03_crewai.ipynb](./notebooks/03_crewai.ipynb)** — CrewAI 多 Agent 框架

### 代码示例

- **[langgraph_agent.py](./examples/langgraph_agent.py)** — LangGraph 完整 Agent

## 参考资料

- [LangChain 文档](https://python.langchain.com/)
- [LangGraph 文档](https://langchain-ai.github.io/langgraph/)
- [CrewAI 文档](https://docs.crewai.com/)
