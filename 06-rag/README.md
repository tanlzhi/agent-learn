# 模块 6：RAG 检索增强生成

> 预估学习时长：6 小时 | 难度：⭐⭐⭐ | 前置知识：模块 1-5

## 学习目标

- 理解 RAG 的核心流程：加载 → 分块 → 嵌入 → 检索 → 生成
- 掌握文档加载和文本分块策略
- 构建完整的 RAG 系统
- 了解高级 RAG 技术（混合检索、重排序、查询改写）

## 核心概念

### RAG 是什么？

RAG (Retrieval-Augmented Generation) = 检索 + 生成

让 LLM 基于**你的私有数据**回答问题，而不仅靠训练时学到的知识。

```
用户提问 → 检索相关文档 → 将文档作为上下文 → LLM 基于文档生成回答
```

### RAG vs Fine-tuning

| 维度 | RAG | Fine-tuning |
|------|-----|-------------|
| 知识更新 | 更新文档即可，实时 | 需要重新训练 |
| 成本 | 低（只需向量数据库） | 高（GPU 训练） |
| 幻觉控制 | 好（有文档支撑） | 一般 |
| 适用场景 | 知识库问答、文档助手 | 风格/行为调整 |

### RAG 完整流程

```
1. 文档加载   → PDF/TXT/MD/网页 → 原始文本
2. 文本分块   → 按语义/固定长度/段落 → 文本块
3. 向量化     → Embedding 模型 → 向量
4. 索引存储   → 向量数据库 → 索引
5. 查询检索   → 用户问题 → Embedding → 相似度搜索 → Top-K 文档块
6. 生成回答   → 问题 + 文档块 → LLM → 回答
```

## 动手实践

### Notebook 练习

1. **[01_basic_rag.ipynb](./notebooks/01_basic_rag.ipynb)** — RAG 基础流程
2. **[02_advanced_rag.ipynb](./notebooks/02_advanced_rag.ipynb)** — 高级 RAG 技术

### 代码示例

- **[knowledge_qa.py](./examples/knowledge_qa.py)** — 知识库问答系统

## 参考资料

- [RAG 论文 (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401)
- [ChromaDB 使用指南](https://docs.trychroma.com/getting-started)
