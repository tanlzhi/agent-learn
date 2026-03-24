# 模块 3：Agent 核心架构

> 预估学习时长：6 小时 | 难度：⭐⭐⭐ | 前置知识：模块 1-2

## 学习目标

- 理解 Agent 的核心运行机制（感知-思考-行动 循环）
- 从零实现 ReAct（Reasoning + Acting）模式
- 实现 Plan-and-Execute 模式
- 实现 Reflection（自省）机制
- 理解不同架构的适用场景和优劣

## 核心概念

### 什么是 AI Agent？

AI Agent = LLM + 感知 + 推理 + 行动 + 记忆

与普通 ChatBot 的核心区别：Agent **自主决策、循环迭代**，而不是一问一答。

```
ChatBot:  用户提问 → LLM 回答 → 结束
Agent:    用户提问 → LLM 思考 → 选择行动 → 执行 → 观察结果 → 继续思考... → 最终回答
```

### 三大经典架构

| 架构 | 核心思想 | 优点 | 缺点 |
|------|---------|------|------|
| **ReAct** | 交替进行推理(Reason)和行动(Act) | 灵活、逐步调整 | 可能陷入循环 |
| **Plan-and-Execute** | 先制定完整计划，再逐步执行 | 结构清晰、全局视角 | 计划可能需要动态调整 |
| **Reflection** | 执行后自我审查和纠错 | 提升输出质量 | 增加延迟和成本 |

### Agent Loop 核心流程

```
while not done:
    1. 观察(Observe)  → 获取当前状态/上下文
    2. 思考(Think)    → LLM 推理，决定下一步
    3. 行动(Act)      → 执行决定的动作
    4. 更新(Update)   → 把结果加入上下文
```

## 动手实践

### Notebook 练习

1. **[01_react_pattern.ipynb](./notebooks/01_react_pattern.ipynb)** — ReAct 模式从零实现
2. **[02_plan_execute.ipynb](./notebooks/02_plan_execute.ipynb)** — Plan-and-Execute 模式
3. **[03_reflection.ipynb](./notebooks/03_reflection.ipynb)** — Reflection 自省模式

### 代码示例

- **[simple_react_agent.py](./examples/simple_react_agent.py)** — 完整的 ReAct Agent

## 参考资料

- [ReAct 论文](https://arxiv.org/abs/2210.03629)
- [Plan-and-Solve 论文](https://arxiv.org/abs/2305.04091)
- [Reflexion 论文](https://arxiv.org/abs/2303.11366)
