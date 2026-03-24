# 模块 7：多 Agent 协作

> 预估学习时长：6 小时 | 难度：⭐⭐⭐⭐ | 前置知识：模块 1-6

## 学习目标

- 理解多 Agent 系统的设计思想
- 实现 Agent 间的消息传递和共享状态
- 掌握监督者、辩论、流水线等协作模式
- 构建一个多 Agent 研究团队

## 核心概念

### 为什么需要多 Agent？

单个 Agent 处理复杂任务时容易"走偏"。多 Agent 系统通过分工协作，让每个 Agent 专注于自己擅长的事情。

类比：一个人写论文 vs 一个团队分工 — 有人调研、有人写作、有人审稿。

### 协作模式

| 模式 | 说明 | 适用场景 |
|------|------|---------|
| **Supervisor** | 主 Agent 分配任务给子 Agent | 任务可清晰分解 |
| **Debate** | 多个 Agent 辩论取共识 | 需要多角度分析 |
| **Pipeline** | Agent 串行处理 | 流程化任务 |
| **Swarm** | Agent 自主协作无中心 | 探索性任务 |

## 动手实践

### Notebook 练习

1. **[01_agent_communication.ipynb](./notebooks/01_agent_communication.ipynb)** — Agent 间通信机制
2. **[02_collaboration_patterns.ipynb](./notebooks/02_collaboration_patterns.ipynb)** — 协作模式实战

### 代码示例

- **[research_team.py](./examples/research_team.py)** — 多 Agent 研究团队

## 参考资料

- [Multi-Agent Survey (2024)](https://arxiv.org/abs/2402.01680)
- [CrewAI 文档](https://docs.crewai.com/)
