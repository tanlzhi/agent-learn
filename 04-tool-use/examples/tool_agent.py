"""
多工具 Agent
=============
整合天气查询、计算器、网页摘要等工具，展示完整的 Function Calling Agent。

用法:
    python tool_agent.py
    python tool_agent.py -q "北京天气怎么样"
"""

import os
import json
import math
import argparse
from datetime import datetime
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

def get_weather(city: str, unit: str = "celsius") -> str:
    """模拟天气查询"""
    data = {
        "北京": {"temp": 22, "condition": "晴", "humidity": 45, "wind": "北风3级"},
        "上海": {"temp": 26, "condition": "多云", "humidity": 70, "wind": "东南风2级"},
        "深圳": {"temp": 30, "condition": "阵雨", "humidity": 85, "wind": "南风4级"},
        "广州": {"temp": 29, "condition": "雷阵雨", "humidity": 80, "wind": "东风3级"},
        "杭州": {"temp": 24, "condition": "阴", "humidity": 65, "wind": "西风2级"},
    }
    info = data.get(city, {"temp": 20, "condition": "晴", "humidity": 50, "wind": "微风"})
    temp = info["temp"] if unit == "celsius" else info["temp"] * 9 / 5 + 32
    return json.dumps({
        "city": city, "temperature": temp, "unit": unit,
        "condition": info["condition"], "humidity": info["humidity"], "wind": info["wind"]
    }, ensure_ascii=False)


def calculate(expression: str) -> str:
    """安全数学计算"""
    try:
        safe_env = {"__builtins__": {}, "math": math, "sqrt": math.sqrt,
                     "pow": pow, "abs": abs, "round": round, "pi": math.pi}
        result = eval(expression, safe_env)
        return json.dumps({"expression": expression, "result": result})
    except Exception as e:
        return json.dumps({"error": str(e)})


def get_time() -> str:
    """获取当前时间"""
    now = datetime.now()
    return json.dumps({
        "datetime": now.isoformat(),
        "date": now.strftime("%Y年%m月%d日"),
        "time": now.strftime("%H:%M:%S"),
        "weekday": ["一", "二", "三", "四", "五", "六", "日"][now.weekday()]
    }, ensure_ascii=False)


def web_search(query: str) -> str:
    """模拟网页搜索"""
    results = {
        "agent": "AI Agent 是能自主感知、推理和行动的智能系统，核心技术包括 LLM、工具调用、记忆系统和规划能力。",
        "langchain": "LangChain 是最流行的 LLM 应用框架，提供 Chain、Agent、Memory、RAG 等组件。",
        "python": "Python 3.12 是最新稳定版，新增了改进的错误消息和性能优化。",
    }
    for key, value in results.items():
        if key in query.lower():
            return json.dumps({"query": query, "results": [value]}, ensure_ascii=False)
    return json.dumps({"query": query, "results": ["未找到相关结果"]}, ensure_ascii=False)


# 工具配置
TOOLS_CONFIG = {
    "get_weather": {
        "fn": get_weather,
        "schema": {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "获取指定城市的天气信息",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "城市名"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "温度单位"}
                    },
                    "required": ["city"]
                }
            }
        }
    },
    "calculate": {
        "fn": calculate,
        "schema": {
            "type": "function",
            "function": {
                "name": "calculate",
                "description": "执行数学计算",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string", "description": "数学表达式"}
                    },
                    "required": ["expression"]
                }
            }
        }
    },
    "get_time": {
        "fn": get_time,
        "schema": {
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "获取当前日期和时间",
                "parameters": {"type": "object", "properties": {}}
            }
        }
    },
    "web_search": {
        "fn": web_search,
        "schema": {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "搜索网络获取信息",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "搜索关键词"}
                    },
                    "required": ["query"]
                }
            }
        }
    }
}

TOOL_SCHEMAS = [cfg["schema"] for cfg in TOOLS_CONFIG.values()]


# ========== Agent 核心 ==========

def run_agent(question: str, verbose: bool = True) -> str:
    """Function Calling Agent"""
    messages = [
        {"role": "system", "content": "你是一个有用的 AI 助手，能够使用各种工具来帮助用户。"},
        {"role": "user", "content": question}
    ]

    for round_num in range(8):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOL_SCHEMAS
        )

        msg = response.choices[0].message

        if not msg.tool_calls:
            return msg.content

        if verbose:
            print(f"\n--- Round {round_num + 1} ---")

        messages.append(msg)

        for tc in msg.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments) if tc.function.arguments else {}

            if verbose:
                print(f"  Tool: {name}({args})")

            if name in TOOLS_CONFIG:
                result = TOOLS_CONFIG[name]["fn"](**args)
            else:
                result = json.dumps({"error": f"Unknown tool: {name}"})

            if verbose:
                print(f"  Result: {result[:200]}")

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result
            })

    return "达到最大轮数，未完成回答。"


def main():
    parser = argparse.ArgumentParser(description="Multi-Tool Agent")
    parser.add_argument("-q", "--question", help="直接提问")
    args = parser.parse_args()

    if args.question:
        answer = run_agent(args.question)
        print(f"\n答案: {answer}")
    else:
        print(f"\n{'='*50}")
        print(f"  多工具 Agent")
        print(f"  可用工具: 天气查询 | 计算器 | 时间 | 网页搜索")
        print(f"  /quit 退出")
        print(f"{'='*50}\n")

        while True:
            try:
                q = input("你: ").strip()
                if not q:
                    continue
                if q.lower() in ("/quit", "/exit"):
                    break
                answer = run_agent(q)
                print(f"\nAgent: {answer}\n")
            except KeyboardInterrupt:
                print("\n再见!")
                break


if __name__ == "__main__":
    main()
