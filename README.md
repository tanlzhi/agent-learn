# Agent 开发学习计划

> 从零到一，系统掌握 AI Agent 的设计、开发与优化。

## 学习路线图

```
阶段一：基础夯实（约 13 小时）
├── 模块 1：LLM 基础与 API 调用        (4h)  ← 你在这里
├── 模块 2：Prompt Engineering          (4h)
├── 模块 3：Agent 核心架构              (6h)  ← 里程碑：手写第一个 Agent
└── 模块 4：工具调用 (Tool Use)         (5h)

阶段二：能力进阶（约 17 小时）
├── 模块 5：记忆系统                    (5h)
├── 模块 6：RAG 检索增强生成            (6h)
└── 模块 7：多 Agent 协作               (6h)  ← 里程碑：多 Agent 系统

阶段三：实战冲刺（约 12+ 小时）
├── 模块 8：主流框架实战                (8h)
├── 模块 9：Agent 评估与优化            (4h)
└── 模块 10：综合实战项目               (∞)   ← 里程碑：完整 Agent 应用
```

## 环境配置

### 1. Python 环境

```bash
# 建议使用 Python 3.11+
python --version

# 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置 API Key

在项目根目录创建 `.env` 文件：

```bash
# 腾讯混元 — 在 https://console.cloud.tencent.com/hunyuan/start 创建
HUNYUAN_API_KEY=你的混元key

# 阿里千问 — 在 https://bailian.console.aliyun.com/ 创建
DASHSCOPE_API_KEY=sk-你的千问key
```

> 💡 有一个 Key 就能开始学习，不需要全部配齐。混元的 `hunyuan-lite` 模型是免费的。

### 4. 启动 Jupyter

```bash
jupyter notebook
```

## 模块导航

| 模块 | 主题 | 学习时长 | 难度 |
|------|------|---------|------|
| [01-llm-basics](./01-llm-basics/) | LLM 基础与 API 调用 | 4 小时 | ⭐ |
| [02-prompt-engineering](./02-prompt-engineering/) | Prompt Engineering | 4 小时 | ⭐⭐ |
| [03-agent-architectures](./03-agent-architectures/) | Agent 核心架构 | 6 小时 | ⭐⭐⭐ |
| [04-tool-use](./04-tool-use/) | 工具调用 | 5 小时 | ⭐⭐⭐ |
| [05-memory-systems](./05-memory-systems/) | 记忆系统 | 5 小时 | ⭐⭐⭐ |
| [06-rag](./06-rag/) | RAG 检索增强生成 | 6 小时 | ⭐⭐⭐ |
| [07-multi-agent](./07-multi-agent/) | 多 Agent 协作 | 6 小时 | ⭐⭐⭐⭐ |
| [08-frameworks](./08-frameworks/) | 主流框架实战 | 8 小时 | ⭐⭐⭐ |
| [09-evaluation](./09-evaluation/) | Agent 评估与优化 | 4 小时 | ⭐⭐⭐ |
| [10-capstone-project](./10-capstone-project/) | 综合实战项目 | 不限 | ⭐⭐⭐⭐⭐ |

## 技术栈

- **语言**: Python 3.11+
- **LLM API**: 腾讯混元 / 阿里千问 (Qwen)（均兼容 OpenAI SDK）
- **Agent 框架**: LangChain, LangGraph, CrewAI
- **向量数据库**: ChromaDB, FAISS
- **文档格式**: Markdown + Jupyter Notebook + Python 脚本

## 学习建议

1. **按顺序学习** — 每个模块都建立在前一个模块的基础上
2. **动手实践** — 不要只看代码，一定要自己跑起来、改一改
3. **做笔记** — 在每个模块的 README 中记录自己的理解
4. **构建项目** — 每学完一个模块，尝试用新知识改进之前的项目
