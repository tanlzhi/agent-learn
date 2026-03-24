# 模块 4：工具调用（Tool Use / Function Calling）

> 预估学习时长：5 小时 | 难度：⭐⭐⭐ | 前置知识：模块 1-3

## 学习目标

- 掌握 OpenAI Function Calling 的原生 API
- 理解 Tool Schema (JSON Schema) 的定义方式
- 实现自定义工具（文件操作、HTTP 请求等）
- 学会工具编排和错误处理
- 构建一个具备多工具能力的 Agent

## 核心概念

### 为什么需要工具调用？

LLM 有三个根本局限：
1. **知识截断** — 训练数据有截止日期，不知道最新信息
2. **无法行动** — 只能生成文本，不能执行代码、发请求、操作文件
3. **计算不准** — 复杂数学计算容易出错

工具调用让 Agent 突破这些限制，获得与外部世界交互的能力。

### Function Calling vs 手动解析

| 方式 | 说明 | 优点 | 缺点 |
|------|------|------|------|
| **Function Calling** | LLM API 原生支持 | 结构化、可靠 | 依赖特定 API |
| **手动解析** | 通过 Prompt 让 LLM 输出特定格式 | 灵活、通用 | 解析不稳定 |

在模块 3 中我们用的是手动解析方式，本模块将学习 API 原生的 Function Calling。

### Tool Schema 基础

```json
{
  "type": "function",
  "function": {
    "name": "get_weather",
    "description": "获取指定城市的天气信息",
    "parameters": {
      "type": "object",
      "properties": {
        "city": {"type": "string", "description": "城市名称"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
      },
      "required": ["city"]
    }
  }
}
```

## 动手实践

### Notebook 练习

1. **[01_function_calling.ipynb](./notebooks/01_function_calling.ipynb)** — OpenAI Function Calling 详解
2. **[02_custom_tools.ipynb](./notebooks/02_custom_tools.ipynb)** — 自定义工具开发

### 代码示例

- **[tool_agent.py](./examples/tool_agent.py)** — 具备多工具能力的 Agent

## 参考资料

- [OpenAI Function Calling Guide](https://platform.openai.com/docs/guides/function-calling)
- [Anthropic Tool Use](https://docs.anthropic.com/en/docs/build-with-claude/tool-use)
