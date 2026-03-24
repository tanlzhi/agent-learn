"""
完整的 ReAct Agent
==================
纯 Python 实现，支持数学计算和知识查询两种工具。

这是模块 3 的综合练习 — 一个可以直接在命令行中运行的 Agent。

用法:
    python simple_react_agent.py
    python simple_react_agent.py --question "你的问题"
"""

import os
import re
import math
import argparse
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# === 选择你的模型提供商（取消注释其中一个）===

# 腾讯混元（hunyuan-lite 免费）
client = OpenAI(
    api_key=os.getenv("HUNYUAN_API_KEY"),
    base_url="https://api.hunyuan.cloud.tencent.com/v1"
)
MODEL = "hunyuan-lite"

# # 阿里千问
# client = OpenAI(
#     api_key=os.getenv("DASHSCOPE_API_KEY"),
#     base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
# )
# MODEL = "qwen-turbo"


# ========== 工具定义 ==========

def calculator(expression: str) -> str:
    """安全的数学计算器，支持基本运算和 math 模块函数"""
    try:
        safe_globals = {"__builtins__": {}, "math": math}
        safe_locals = {
            "sqrt": math.sqrt, "pow": pow, "abs": abs,
            "round": round, "min": min, "max": max,
            "pi": math.pi, "e": math.e,
        }
        result = eval(expression, safe_globals, safe_locals)
        return str(result)
    except Exception as e:
        return f"计算错误: {e}"


def search(query: str) -> str:
    """模拟搜索引擎（实际项目中可接入 DuckDuckGo 等）"""
    knowledge_base = {
        "python 版本": "Python 最新稳定版是 3.12，发布于 2023 年 10 月。",
        "react agent": "ReAct (Reasoning + Acting) 是由 Yao et al. 2022 年提出的 Agent 架构，让 LLM 交替进行推理和行动。",
        "langchain": "LangChain 是一个 LLM 应用框架，由 Harrison Chase 创建，支持构建 Chain 和 Agent。",
        "langgraph": "LangGraph 是基于状态图的 Agent 框架，是 LangChain 团队开发的，适合构建复杂的多步 Agent。",
        "transformer": "Transformer 是一种基于自注意力机制的神经网络架构，由 Google 在 2017 年提出。",
        "gpt": "GPT (Generative Pre-trained Transformer) 是 OpenAI 开发的大语言模型系列。GPT-4 于 2023 年发布。",
        "rag": "RAG (Retrieval-Augmented Generation) 是一种将检索和生成结合的技术，让 LLM 基于外部知识回答问题。",
    }

    query_lower = query.lower()
    results = []
    for key, value in knowledge_base.items():
        if any(word in query_lower for word in key.split()):
            results.append(value)

    if results:
        return " ".join(results)
    return f"未找到关于 '{query}' 的相关信息。"


# 工具注册表
TOOLS = {
    "calculator": {
        "fn": calculator,
        "description": "计算数学表达式。例: calculator(\"2 + 3 * 4\") 或 calculator(\"sqrt(144)\")"
    },
    "search": {
        "fn": search,
        "description": "搜索知识库获取信息。例: search(\"Python 最新版本\")"
    }
}


# ========== Agent 核心 ==========

def build_system_prompt() -> str:
    """动态生成 System Prompt，包含所有可用工具的描述"""
    tool_descriptions = "\n".join(
        f"- {name}: {info['description']}"
        for name, info in TOOLS.items()
    )

    return f"""你是一个具备工具调用能力的 AI 助手。你通过交替进行思考和行动来解决问题。

可用工具:
{tool_descriptions}

你必须严格按以下格式输出（每次只输出一个步骤）:

Thought: <你的思考过程>
Action: <工具名>("<参数>")

或者，当你有了足够信息:

Thought: <你的思考过程>
Final Answer: <最终回答>

规则:
- 每次只执行一个 Action
- Action 的格式必须是: tool_name("参数")
- 观察工具返回的结果后再决定下一步
- 如果不需要工具就能回答，直接给 Final Answer"""


def parse_action(text: str):
    """从 LLM 输出中解析 Action"""
    match = re.search(r'Action:\s*(\w+)\("(.+?)"\)', text)
    if match:
        return match.group(1), match.group(2)
    return None, None


def run_agent(question: str, max_steps: int = 8, verbose: bool = True) -> str:
    """运行 ReAct Agent"""
    messages = [
        {"role": "system", "content": build_system_prompt()},
        {"role": "user", "content": question}
    ]

    for step in range(1, max_steps + 1):
        if verbose:
            print(f"\n{'─'*40} Step {step} {'─'*40}")

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0
        )

        output = response.choices[0].message.content
        if verbose:
            print(output)

        # 检查 Final Answer
        if "Final Answer:" in output:
            return output.split("Final Answer:")[-1].strip()

        # 解析并执行 Action
        tool_name, tool_arg = parse_action(output)

        if tool_name and tool_name in TOOLS:
            observation = TOOLS[tool_name]["fn"](tool_arg)
            if verbose:
                print(f"\nObservation: {observation}")

            messages.append({"role": "assistant", "content": output})
            messages.append({"role": "user", "content": f"Observation: {observation}"})

        elif tool_name:
            error_msg = f"工具 '{tool_name}' 不存在。可用: {list(TOOLS.keys())}"
            if verbose:
                print(f"\nObservation: {error_msg}")
            messages.append({"role": "assistant", "content": output})
            messages.append({"role": "user", "content": f"Observation: {error_msg}"})

        else:
            messages.append({"role": "assistant", "content": output})
            messages.append({"role": "user", "content": "请按照指定格式输出 Action 或 Final Answer。"})

    return "达到最大步数，未能得出答案。"


# ========== 命令行界面 ==========

def interactive_mode():
    """交互式对话模式"""
    print(f"\n{'='*50}")
    print("  ReAct Agent - 交互模式")
    print(f"  输入问题开始对话，/quit 退出")
    print(f"{'='*50}\n")

    while True:
        try:
            question = input("你: ").strip()
            if not question:
                continue
            if question.lower() in ("/quit", "/exit"):
                print("再见!")
                break

            answer = run_agent(question)
            print(f"\n{'='*50}")
            print(f"最终答案: {answer}")
            print(f"{'='*50}\n")

        except KeyboardInterrupt:
            print("\n再见!")
            break


def main():
    parser = argparse.ArgumentParser(description="ReAct Agent")
    parser.add_argument("--question", "-q", type=str, help="直接提问（不进入交互模式）")
    args = parser.parse_args()

    if args.question:
        answer = run_agent(args.question)
        print(f"\n最终答案: {answer}")
    else:
        interactive_mode()


if __name__ == "__main__":
    main()
