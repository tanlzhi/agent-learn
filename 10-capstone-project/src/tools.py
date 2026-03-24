"""
工具集定义

为 AI 研究助手提供各种外部工具能力：
- 网络搜索
- 数学计算
- 文档解析
- 当前时间查询
"""

import json
import math
import urllib.request
import urllib.parse
from datetime import datetime
from typing import Any, Callable
from dataclasses import dataclass, field


@dataclass
class Tool:
    """工具定义"""
    name: str
    description: str
    parameters: dict  # JSON Schema 格式
    function: Callable[..., str]


class ToolRegistry:
    """工具注册中心
    
    管理所有可用工具的注册、查找和调用。
    """
    
    def __init__(self):
        self._tools: dict[str, Tool] = {}
        self._register_builtin_tools()
    
    def register(self, tool: Tool):
        """注册一个工具"""
        self._tools[tool.name] = tool
    
    def get(self, name: str) -> Tool | None:
        """获取工具"""
        return self._tools.get(name)
    
    def list_tools(self) -> list[str]:
        """列出所有工具名"""
        return list(self._tools.keys())
    
    def call(self, name: str, **kwargs) -> str:
        """调用工具"""
        tool = self._tools.get(name)
        if not tool:
            return json.dumps({"error": f"工具 '{name}' 不存在"}, ensure_ascii=False)
        
        try:
            result = tool.function(**kwargs)
            return result
        except Exception as e:
            return json.dumps({"error": f"工具执行失败: {str(e)}"}, ensure_ascii=False)
    
    def get_openai_tools_schema(self) -> list[dict]:
        """生成 OpenAI Function Calling 格式的工具定义"""
        tools = []
        for tool in self._tools.values():
            tools.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters
                }
            })
        return tools
    
    def _register_builtin_tools(self):
        """注册内置工具"""
        
        # === 数学计算工具 ===
        self.register(Tool(
            name="calculator",
            description="执行数学计算。支持基本运算（加减乘除）和常用数学函数（sqrt, sin, cos, log 等）。",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "要计算的数学表达式，例如 '(15 + 27) * 3' 或 'sqrt(144)'"
                    }
                },
                "required": ["expression"]
            },
            function=self._calculator
        ))
        
        # === 获取当前时间 ===
        self.register(Tool(
            name="get_current_time",
            description="获取当前日期和时间",
            parameters={
                "type": "object",
                "properties": {},
                "required": []
            },
            function=self._get_current_time
        ))
        
        # === 文本摘要工具 ===
        self.register(Tool(
            name="summarize_text",
            description="对一段长文本进行摘要提炼，提取关键信息",
            parameters={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "需要摘要的文本内容"
                    },
                    "max_length": {
                        "type": "integer",
                        "description": "摘要的最大字数，默认 200",
                        "default": 200
                    }
                },
                "required": ["text"]
            },
            function=self._summarize_text
        ))
        
        # === 网络搜索模拟 ===
        self.register(Tool(
            name="web_search",
            description="搜索互联网获取最新信息。返回搜索结果列表。",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索查询关键词"
                    },
                    "num_results": {
                        "type": "integer",
                        "description": "返回结果数量，默认 3",
                        "default": 3
                    }
                },
                "required": ["query"]
            },
            function=self._web_search
        ))
        
        # === 笔记工具 ===
        self.register(Tool(
            name="take_note",
            description="记录一条研究笔记，保存关键发现或信息",
            parameters={
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "笔记标题"
                    },
                    "content": {
                        "type": "string",
                        "description": "笔记内容"
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "标签列表"
                    }
                },
                "required": ["title", "content"]
            },
            function=self._take_note
        ))
    
    # ============================================================
    # 内置工具实现
    # ============================================================
    
    @staticmethod
    def _calculator(expression: str) -> str:
        """安全的数学计算器"""
        # 允许的函数和常量
        safe_dict = {
            "abs": abs, "round": round,
            "sqrt": math.sqrt, "pow": pow,
            "sin": math.sin, "cos": math.cos, "tan": math.tan,
            "log": math.log, "log10": math.log10, "log2": math.log2,
            "pi": math.pi, "e": math.e,
            "ceil": math.ceil, "floor": math.floor,
        }
        
        try:
            # 安全执行表达式
            result = eval(expression, {"__builtins__": {}}, safe_dict)
            return json.dumps({
                "expression": expression,
                "result": result
            }, ensure_ascii=False)
        except Exception as e:
            return json.dumps({
                "expression": expression,
                "error": f"计算错误: {str(e)}"
            }, ensure_ascii=False)
    
    @staticmethod
    def _get_current_time() -> str:
        """获取当前时间"""
        now = datetime.now()
        return json.dumps({
            "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "weekday": ["周一", "周二", "周三", "周四", "周五", "周六", "周日"][now.weekday()],
            "timestamp": int(now.timestamp())
        }, ensure_ascii=False)
    
    @staticmethod
    def _summarize_text(text: str, max_length: int = 200) -> str:
        """简单的文本摘要（截取+提示）"""
        # 这是一个简化版本，实际应用中应该用 LLM 来做摘要
        if len(text) <= max_length:
            return json.dumps({
                "summary": text,
                "original_length": len(text),
                "summary_length": len(text)
            }, ensure_ascii=False)
        
        # 简单截取（实际应用应使用 LLM）
        summary = text[:max_length].rsplit("。", 1)[0] + "。..."
        return json.dumps({
            "summary": summary,
            "original_length": len(text),
            "summary_length": len(summary),
            "note": "这是简单截取摘要，实际应用建议使用 LLM 生成摘要"
        }, ensure_ascii=False)
    
    @staticmethod
    def _web_search(query: str, num_results: int = 3) -> str:
        """模拟网络搜索
        
        实际应用中应接入真实搜索 API（如 Serper、Tavily、Bing API）。
        这里使用模拟数据用于演示。
        """
        # 模拟搜索结果
        mock_results = [
            {
                "title": f"关于「{query}」的权威解读",
                "url": f"https://example.com/article/{urllib.parse.quote(query)}",
                "snippet": f"这是一篇关于 {query} 的详细介绍文章，涵盖了基本概念、应用场景和最新进展...",
            },
            {
                "title": f"{query} - 完整指南 (2024)",
                "url": f"https://example.com/guide/{urllib.parse.quote(query)}",
                "snippet": f"本指南全面介绍了 {query} 的核心概念、最佳实践和常见问题...",
            },
            {
                "title": f"深入理解 {query}：从原理到实践",
                "url": f"https://example.com/deep-dive/{urllib.parse.quote(query)}",
                "snippet": f"本文从底层原理出发，深入剖析 {query} 的工作机制和设计思路...",
            }
        ]
        
        return json.dumps({
            "query": query,
            "results": mock_results[:num_results],
            "note": "这是模拟搜索结果，实际应用请接入真实搜索 API"
        }, ensure_ascii=False)
    
    _notes: list[dict] = []
    
    @classmethod
    def _take_note(cls, title: str, content: str, tags: list[str] = None) -> str:
        """记录研究笔记"""
        note = {
            "id": len(cls._notes) + 1,
            "title": title,
            "content": content,
            "tags": tags or [],
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        cls._notes.append(note)
        
        return json.dumps({
            "status": "success",
            "note": note,
            "total_notes": len(cls._notes)
        }, ensure_ascii=False)
