"""
知识库问答系统
==============
支持导入本地文档，构建知识库，实现基于文档内容的精准问答。

用法:
    python knowledge_qa.py --docs ./my_docs/     # 导入文档目录
    python knowledge_qa.py                       # 使用已有知识库交互
"""

import os
import json
import argparse
import glob
from dotenv import load_dotenv
from openai import OpenAI
import chromadb

load_dotenv()

# === 选择你的模型提供商（取消注释其中一个）===

# 腾讯混元（hunyuan-lite 免费）
client = OpenAI(
    api_key=os.getenv("HUNYUAN_API_KEY"),
    base_url="https://api.hunyuan.cloud.tencent.com/v1"
)
MODEL = "hunyuan-lite"
EMBEDDING_MODEL = "hunyuan-embedding"

# # 阿里千问
# client = OpenAI(
#     api_key=os.getenv("DASHSCOPE_API_KEY"),
#     base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
# )
# MODEL = "qwen-turbo"
# EMBEDDING_MODEL = "text-embedding-v3"

DB_PATH = "./knowledge_db"


def get_embedding(text: str) -> list:
    response = client.embeddings.create(input=text, model=EMBEDDING_MODEL)
    return response.data[0].embedding


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """带重叠的文本分块"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if len(chunk) > 30:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def load_documents(docs_path: str) -> list[dict]:
    """加载目录中的文档"""
    docs = []
    patterns = ["*.txt", "*.md", "*.py"]

    for pattern in patterns:
        for filepath in glob.glob(os.path.join(docs_path, "**", pattern), recursive=True):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
                docs.append({
                    "path": filepath,
                    "content": content,
                    "filename": os.path.basename(filepath)
                })
            except Exception as e:
                print(f"  跳过 {filepath}: {e}")

    return docs


def build_index(docs_path: str):
    """构建向量索引"""
    print(f"加载文档: {docs_path}")
    docs = load_documents(docs_path)
    print(f"  找到 {len(docs)} 个文档")

    if not docs:
        print("没有找到文档!")
        return

    # 分块
    all_chunks = []
    for doc in docs:
        chunks = chunk_text(doc["content"])
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "id": f"{doc['filename']}_{i}",
                "text": chunk,
                "source": doc["filename"]
            })

    print(f"  总共 {len(all_chunks)} 个文本块")

    # 生成 Embedding
    print("  生成 Embedding...")
    embeddings = [get_embedding(c["text"]) for c in all_chunks]

    # 存入 ChromaDB
    chroma = chromadb.PersistentClient(path=DB_PATH)
    # 删除旧集合
    try:
        chroma.delete_collection("knowledge")
    except:
        pass

    collection = chroma.create_collection("knowledge", metadata={"hnsw:space": "cosine"})
    collection.add(
        ids=[c["id"] for c in all_chunks],
        embeddings=embeddings,
        documents=[c["text"] for c in all_chunks],
        metadatas=[{"source": c["source"]} for c in all_chunks]
    )

    print(f"  索引构建完成! ({collection.count()} 个向量)")


def query(question: str, n_results: int = 5) -> str:
    """RAG 查询"""
    chroma = chromadb.PersistentClient(path=DB_PATH)
    collection = chroma.get_collection("knowledge")

    # 检索
    results = collection.query(
        query_embeddings=[get_embedding(question)],
        n_results=min(n_results, collection.count())
    )

    if not results["documents"][0]:
        return "知识库中没有找到相关信息。"

    # 构建上下文
    context_parts = []
    sources = set()
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        context_parts.append(f"[{meta['source']}]: {doc}")
        sources.add(meta["source"])

    context = "\n\n".join(context_parts)

    # 生成回答
    prompt = f"""基于以下参考文档回答问题。请准确引用文档内容，如果文档中没有相关信息请说明。

参考文档:
{context}

问题: {question}"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    answer = response.choices[0].message.content
    return f"{answer}\n\n[参考来源: {', '.join(sources)}]"


def main():
    parser = argparse.ArgumentParser(description="知识库问答系统")
    parser.add_argument("--docs", help="文档目录路径（用于构建索引）")
    args = parser.parse_args()

    if args.docs:
        build_index(args.docs)

    # 交互式问答
    print(f"\n{'='*50}")
    print("  知识库问答系统")
    print(f"  /quit 退出")
    print(f"{'='*50}\n")

    while True:
        try:
            q = input("问题: ").strip()
            if not q:
                continue
            if q.lower() in ("/quit", "/exit"):
                break
            answer = query(q)
            print(f"\n回答: {answer}\n")
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"错误: {e}")


if __name__ == "__main__":
    main()
