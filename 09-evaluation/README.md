# 模块 9：Agent 评估与优化

## 📋 学习目标

- 建立系统化的 Agent 评估体系
- 掌握定量和定性评估方法
- 学会使用 LLM-as-Judge 进行自动评估
- 理解成本优化与性能调优策略
- 能够设计并执行 A/B 测试

## ⏱ 预估学习时长

4 小时

## 📚 前置知识

- 完成模块 1-8 的学习
- 了解基本的统计概念（均值、方差、置信区间）

## 🧠 核心概念

### 1. 为什么需要评估？

Agent 系统具有高度不确定性——即使相同输入，LLM 的输出也可能不同。没有评估体系，就无法：
- 判断 Agent 是否在改善
- 比较不同架构方案的优劣
- 发现回归问题
- 量化优化收益

### 2. 评估维度

| 维度 | 指标 | 说明 |
|------|------|------|
| **准确性** | 任务完成率、答案正确率 | Agent 是否正确完成了目标任务 |
| **效率** | 延迟、Token 消耗、工具调用次数 | 完成任务的资源消耗 |
| **成本** | API 费用、总运行成本 | 单次任务的经济成本 |
| **可靠性** | 成功率、错误恢复率 | Agent 在异常情况下的表现 |
| **用户体验** | 响应速度、输出质量、交互自然度 | 终端用户的主观体验 |

### 3. 评估方法

#### 自动评估
- **规则匹配**：检查输出是否包含特定关键词或格式
- **语义相似度**：用 Embedding 计算输出与参考答案的距离
- **LLM-as-Judge**：用另一个 LLM 对输出质量打分
- **代码执行验证**：对代码生成任务，直接运行并检查结果

#### 人工评估
- **单盲评估**：评估者不知道输出来自哪个模型/版本
- **对比评估**：A/B 两组输出并排比较
- **Likert 量表**：用 1-5 分量表对多个维度打分

### 4. 优化策略

- **Prompt 优化**：迭代改进系统提示词
- **模型选择**：根据任务复杂度选择合适的模型（GPT-4o-mini vs GPT-4o）
- **缓存机制**：对重复查询使用缓存减少 API 调用
- **并行化**：对独立的工具调用并行执行
- **流式输出**：提升用户感知速度
- **Fallback 策略**：主模型失败时切换到备选模型

## 📁 本模块结构

```
09-evaluation/
├── README.md                          # 本文件
├── notebooks/
│   ├── 01_eval_metrics.ipynb          # 评估指标与方法实战
│   └── 02_optimization.ipynb          # 优化策略实战
└── examples/
    └── eval_framework.py              # 轻量评估框架
```

## 🔗 参考资料

- [OpenAI Evals](https://github.com/openai/evals) — OpenAI 官方评估框架
- [RAGAS](https://docs.ragas.io/) — RAG 系统评估框架
- [LangSmith](https://docs.smith.langchain.com/) — LangChain 的追踪与评估平台
- [Braintrust](https://www.braintrust.dev/) — AI 应用评估平台
- [Anthropic 评估指南](https://docs.anthropic.com/en/docs/build-with-claude/develop-tests) — Claude 评估最佳实践

## ✅ 课后练习

1. 为模块 3 的 ReAct Agent 设计一组测试用例（至少 10 个），覆盖正常和异常场景
2. 使用 LLM-as-Judge 方法评估不同 Prompt 版本的输出质量
3. 对比 GPT-4o-mini 和 GPT-4o 在你的 Agent 任务上的性价比
4. 实现一个简单的缓存机制，测量其对延迟和成本的优化效果
