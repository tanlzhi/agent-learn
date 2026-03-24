"""
LangGraph 完整 Agent 应用
==========================
基于状态图实现一个具备工具调用、记忆能力的 Agent。

用法:
    python langgraph_agent.py
    python langgraph_agent.py -q "你的问题"
"""

import os
import json
import argparse
from datetime import datetime
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

load_dotenv()

# === 选择你的模型提供商（取消注释其中一个）===

# 腾讯混元
LLM_API_KEY = os.getenv("HUNYUAN_API_KEY")
LLM_BASE_URL = "https://api.hunyuan.cloud.tencent.com/v1"
LLM_MODEL = "hunyuan-lite"

# # 阿里千问
# LLM_API_KEY = os.getenv("DASHSCOPE_API_KEY")
# LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
# LLM_MODEL = "qwen-turbo"


# ========== 工具定义 ==========

@tool
def calculator(expression: str) -> str:
    """计算数学表达式"""
    try:
        return str(eval(expression))
    except Exception as e:
        return f"计算错误: {e}"


@tool
def get_time() -> str:
    """获取当前日期和时间"""
    now = datetime.now()
    return json.dumps({
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "weekday": ["一", "二", "三", "四", "五", "六", "日"][now.weekday()]
    }, ensure_ascii=False)


@tool
def search_knowledge(query: str) -> str:
    """搜索知识库"""
    kb = {
        "react": "ReAct 是交替推理和行动的 Agent 架构。",
        "langgraph": "LangGraph 是基于状态图的 Agent 框架。",
        "rag": "RAG 是检索增强生成，让 LLM 基于外部知识回答。",
        "agent": "AI Agent 是能自主推理和行动的智能系统。",
    }
    results = [v for k, v in kb.items() if k in query.lower()]
    return json.dumps({"results": results or ["未找到相关信息"]}, ensure_ascii=False)


tools = [calculator, get_time, search_knowledge]
tool_map = {t.name: t for t in tools}


# ========== 状态和节点 ==========

class State(TypedDict):
    messages: Annotated[list, add_messages]


llm = ChatOpenAI(
    model=LLM_MODEL,
    api_key=LLM_API_KEY,
    base_url=LLM_BASE_URL,
    temperature=0
).bind_tools(tools)

SYSTEM_MESSAGE = SystemMessage(content=(
    "你是一个专业的 AI 助手，具备多种工具能力。"
    "你善于使用工具来获取信息和进行计算。"
    "回答要简洁准确。"
))


def agent_node(state: State) -> State:
    messages = [SYSTEM_MESSAGE] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


def tool_node(state: State) -> State:
    last = state["messages"][-1]
    results = []
    for tc in last.tool_calls:
        fn = tool_map.get(tc["name"])
        if fn:
            result = fn.invoke(tc["args"])
        else:
            result = f"Unknown tool: {tc['name']}"
        results.append(ToolMessage(content=result, tool_call_id=tc["id"]))
    return {"messages": results}


def route(state: State) -> str:
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return "end"


# ========== 构建图 ==========

graph = StateGraph(State)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", route, {"tools": "tools", "end": END})
graph.add_edge("tools", "agent")

app = graph.compile()


# ========== 运行 ==========

def ask(question: str) -> str:
    result = app.invoke({"messages": [HumanMessage(content=question)]})
    return result["messages"][-1].content


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-q", "--question", help="直接提问")
    args = parser.parse_args()

    if args.question:
        print(ask(args.question))
        return

    print(f"\n{'='*50}")
    print(f"  LangGraph Agent")
    print(f"  /quit 退出")
    print(f"{'='*50}\n")

    while True:
        try:
            q = input("你: ").strip()
            if not q:
                continue
            if q.lower() in ("/quit", "/exit"):
                break
            print(f"\nAgent: {ask(q)}\n")
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    main()
