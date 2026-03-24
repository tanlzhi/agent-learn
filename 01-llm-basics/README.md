# 模块 1：LLM 基础与 API 调用

> 预估学习时长：4 小时 | 难度：⭐ | 前置知识：Python 基础

## 学习目标

- 理解大语言模型（LLM）的基本工作原理
- 掌握通过 OpenAI 兼容接口调用国产大模型（混元、千问）
- 理解关键参数的作用：temperature、top_p、max_tokens 等
- 实现流式输出（Streaming）
- 构建一个简易的命令行聊天机器人

## 核心概念

### 什么是 LLM？

大语言模型（Large Language Model）是基于 Transformer 架构训练的生成式 AI 模型。它通过预测下一个 Token 来生成文本。理解这一点很重要 — Agent 的所有"智能"都建立在 LLM 的文本生成能力之上。

### 关键术语

| 术语 | 含义 |
|------|------|
| **Token** | LLM 处理文本的最小单位，大约相当于 0.75 个英文单词或 0.5 个中文字 |
| **System Prompt** | 系统提示词，定义 AI 的行为准则和角色 |
| **Temperature** | 控制输出的随机性，0 = 确定性输出，1 = 更多创造性 |
| **Top-p** | 核采样参数，与 Temperature 类似，控制生成的多样性 |
| **Max Tokens** | 限制生成的最大 Token 数量 |
| **Context Window** | 模型能处理的最大 Token 总量（输入 + 输出）|
| **Streaming** | 流式返回，逐 Token 输出而非等待全部生成完毕 |

### 混元 vs 千问 对比

| 特性 | 腾讯混元 | 阿里千问 (Qwen) |
|------|----------|-----------------|
| 旗舰模型 | hunyuan-turbos-latest | qwen-max |
| 快速模型 | hunyuan-lite (免费) | qwen-turbo |
| base_url | `https://api.hunyuan.cloud.tencent.com/v1` | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| 获取 API Key | [腾讯混元控制台](https://console.cloud.tencent.com/hunyuan/start) | [阿里百炼控制台](https://bailian.console.aliyun.com/) |
| 兼容性 | OpenAI SDK 兼容 | OpenAI SDK 兼容 |
| 工具调用 | Function Calling (hunyuan-functioncall) | Function Calling |
| 视觉能力 | hunyuan-vision | qwen-vl-max |

> 💡 因为都兼容 OpenAI 接口，所以只需 `pip install openai`，通过切换 `base_url` 即可调用不同厂商的模型。

## 动手实践

### Notebook 练习

1. **[01_hunyuan_api.ipynb](./notebooks/01_hunyuan_api.ipynb)** — 腾讯混元 API 入门
   - Chat Completions API 调用
   - 参数调优实验
   - 流式输出
   - 错误处理

2. **[02_qwen_api.ipynb](./notebooks/02_qwen_api.ipynb)** — 阿里千问 API 入门
   - 千问模型调用
   - 两种模型的对比实验
   - 统一封装：一套代码切换多个模型

### 代码示例

- **[chat_bot.py](./examples/chat_bot.py)** — 简易命令行聊天机器人（支持混元/千问一键切换）

## 参考资料

- [腾讯混元 OpenAI 兼容接口文档](https://cloud.tencent.com/document/product/1729/111007)
- [阿里百炼 OpenAI 兼容接口文档](https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope)
- [OpenAI Python SDK 文档](https://github.com/openai/openai-python)
