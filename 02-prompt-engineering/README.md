# 模块 2：Prompt Engineering

> 预估学习时长：4 小时 | 难度：⭐⭐ | 前置知识：模块 1

## 学习目标

- 掌握 Zero-shot 和 Few-shot 提示技巧
- 理解并应用 Chain-of-Thought（思维链）推理
- 学会设计结构化输出的 Prompt
- 掌握 Prompt 模板化和版本管理
- 了解高级技术：Tree-of-Thought、Meta Prompting

## 核心概念

### Prompt 工程为什么重要？

在 Agent 开发中，Prompt 是你与 LLM 沟通的唯一接口。好的 Prompt 是 Agent 智能表现的基石。一个优秀的 Prompt 工程师能让同一个模型的输出质量提升几个数量级。

### 核心技巧概览

| 技巧 | 说明 | 适用场景 |
|------|------|---------|
| **Zero-shot** | 不给示例，直接提问 | 简单任务 |
| **Few-shot** | 给几个示例，引导 AI 理解模式 | 特定格式/风格 |
| **Chain-of-Thought (CoT)** | 要求"一步步思考" | 推理、数学、逻辑 |
| **Role Playing** | 赋予 AI 特定角色身份 | 专业领域问答 |
| **Structured Output** | 要求输出 JSON/XML 等格式 | 数据提取、API 对接 |
| **Prompt Chaining** | 多个 Prompt 串联，分步完成 | 复杂任务 |

### Prompt 设计原则

1. **明确具体** — 说清楚你想要什么，不要模糊
2. **提供上下文** — 背景信息帮助 AI 理解意图
3. **给出示例** — Few-shot 比口头描述更有效
4. **指定格式** — 明确输出格式减少后处理工作
5. **分步拆解** — 复杂任务拆成多步，每步一个 Prompt

## 动手实践

### Notebook 练习

1. **[01_prompt_techniques.ipynb](./notebooks/01_prompt_techniques.ipynb)** — Prompt 技巧实战
   - Few-shot Learning
   - Chain-of-Thought
   - 角色扮演
   - 输出格式控制

2. **[02_advanced_prompts.ipynb](./notebooks/02_advanced_prompts.ipynb)** — 高级 Prompt 技术
   - Prompt Chaining
   - Tree-of-Thought
   - Meta Prompting
   - Prompt 模板化

### 代码示例

- **[structured_output.py](./examples/structured_output.py)** — 结构化输出生成器

## 参考资料

- [Prompt Engineering Guide (社区)](https://www.promptingguide.ai/zh)
- [腾讯混元 OpenAI 兼容接口文档](https://cloud.tencent.com/document/product/1729/111007)
- [阿里百炼 OpenAI 兼容接口文档](https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope)
