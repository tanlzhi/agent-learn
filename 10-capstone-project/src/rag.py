"""
RAG（检索增强生成）模块

实现文档加载、分块、索引和检索功能，
为 Agent 提供基于知识库的精准回答能力。
"""

import os
import json
import hashlib
from typing import Any
from dataclasses import dataclass, field


@dataclass
class Document:
    """文档"""
    id: str
    content: str
    metadata: dict = field(default_factory=dict)
    source: str = ""


@dataclass
class Chunk:
    """文档分块"""
    id: str
    content: str
    document_id: str
    chunk_index: int
    metadata: dict = field(default_factory=dict)


class TextSplitter:
    """文本分块器"""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def split(self, text: str) -> list[str]:
        """将文本分割成重叠的块"""
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # 尝试在句号、换行符处断开
            if end < len(text):
                # 在 chunk_size 范围内寻找最后一个自然断点
                for sep in ["\n\n", "\n", "。", ".", "！", "？", "；"]:
                    last_sep = text[start:end].rfind(sep)
                    if last_sep > self.chunk_size * 0.5:
                        end = start + last_sep + len(sep)
                        break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # 下一块从 overlap 位置开始
            start = end - self.chunk_overlap
            if start >= len(text):
                break
        
        return chunks


class SimpleVectorStore:
    """简易向量存储
    
    使用内存字典存储，基于关键词匹配的检索。
    生产环境应替换为 ChromaDB、FAISS、Pinecone 等。
    """
    
    def __init__(self):
        self.chunks: dict[str, Chunk] = {}
    
    def add(self, chunk: Chunk):
        """添加分块"""
        self.chunks[chunk.id] = chunk
    
    def search(self, query: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        """检索最相关的分块
        
        简化版：基于词频的相关性评分。
        实际应用应使用 Embedding 向量相似度搜索。
        """
        query_words = set(query.lower().split())
        
        scored_chunks = []
        for chunk in self.chunks.values():
            chunk_words = set(chunk.content.lower().split())
            
            # 计算相关性分数（基于词重叠）
            if not query_words or not chunk_words:
                continue
            
            intersection = query_words & chunk_words
            # 使用 BM25 风格的评分
            score = len(intersection) / (len(query_words) + 0.5)
            
            if score > 0:
                scored_chunks.append((chunk, score))
        
        # 按分数排序
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        return scored_chunks[:top_k]
    
    @property
    def size(self) -> int:
        return len(self.chunks)


class RAGEngine:
    """RAG 引擎
    
    整合文档加载、分块、索引和检索的完整流程。
    """
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50,
                 retrieval_top_k: int = 3):
        self.splitter = TextSplitter(chunk_size, chunk_overlap)
        self.store = SimpleVectorStore()
        self.documents: dict[str, Document] = {}
        self.retrieval_top_k = retrieval_top_k
    
    def add_document(self, content: str, source: str = "", 
                     metadata: dict = None) -> str:
        """添加文档到知识库"""
        # 生成文档 ID
        doc_id = hashlib.md5(content.encode()).hexdigest()[:12]
        
        doc = Document(
            id=doc_id,
            content=content,
            metadata=metadata or {},
            source=source
        )
        self.documents[doc_id] = doc
        
        # 分块并索引
        chunks_text = self.splitter.split(content)
        for i, chunk_text in enumerate(chunks_text):
            chunk = Chunk(
                id=f"{doc_id}_chunk_{i}",
                content=chunk_text,
                document_id=doc_id,
                chunk_index=i,
                metadata={
                    **doc.metadata,
                    "source": source,
                    "chunk_index": i,
                    "total_chunks": len(chunks_text)
                }
            )
            self.store.add(chunk)
        
        return doc_id
    
    def add_file(self, file_path: str) -> str | None:
        """从文件添加文档"""
        if not os.path.exists(file_path):
            print(f"⚠️ 文件不存在: {file_path}")
            return None
        
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            
            return self.add_document(
                content=content,
                source=file_path,
                metadata={"filename": os.path.basename(file_path)}
            )
        except Exception as e:
            print(f"⚠️ 读取文件失败: {e}")
            return None
    
    def add_directory(self, dir_path: str, extensions: list[str] = None) -> int:
        """从目录批量添加文档"""
        if extensions is None:
            extensions = [".txt", ".md", ".py", ".json"]
        
        count = 0
        for root, _, files in os.walk(dir_path):
            for filename in files:
                if any(filename.endswith(ext) for ext in extensions):
                    filepath = os.path.join(root, filename)
                    doc_id = self.add_file(filepath)
                    if doc_id:
                        count += 1
        
        return count
    
    def retrieve(self, query: str, top_k: int = None) -> list[dict]:
        """检索相关文档片段"""
        k = top_k or self.retrieval_top_k
        results = self.store.search(query, top_k=k)
        
        return [
            {
                "content": chunk.content,
                "score": score,
                "source": chunk.metadata.get("source", ""),
                "chunk_index": chunk.chunk_index,
                "document_id": chunk.document_id
            }
            for chunk, score in results
        ]
    
    def build_context(self, query: str, top_k: int = None) -> str:
        """为查询构建 RAG 上下文"""
        results = self.retrieve(query, top_k)
        
        if not results:
            return ""
        
        context_parts = ["以下是从知识库中检索到的相关信息：\n"]
        for i, r in enumerate(results, 1):
            source = r["source"] or "未知来源"
            context_parts.append(f"--- 来源 {i}: {source} ---")
            context_parts.append(r["content"])
            context_parts.append("")
        
        return "\n".join(context_parts)
    
    def stats(self) -> dict:
        """知识库统计"""
        return {
            "documents": len(self.documents),
            "chunks": self.store.size,
            "sources": [doc.source for doc in self.documents.values()]
        }
