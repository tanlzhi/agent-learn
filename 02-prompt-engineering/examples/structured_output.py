"""
结构化输出生成器
================
演示如何通过 Prompt 稳定获取 JSON 格式输出，包含输出校验和重试逻辑。

这是 Agent 开发中的基本功 — Agent 的工具调用、决策输出都依赖结构化数据。

用法:
    python structured_output.py
"""

import os
import json
from typing import Any
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# === 选择你的模型提供商（取消注释其中一个）===

# 腾讯混元（hunyuan-lite 免费）
client = OpenAI(
    api_key=os.getenv("HUNYUAN_API_KEY"),
    base_url="https://api.hunyuan.cloud.tencent.com/v1"
)
MODEL = "hunyuan-lite"  # 免费模型，也可换 hunyuan-turbos-latest

# # 阿里千问
# client = OpenAI(
#     api_key=os.getenv("DASHSCOPE_API_KEY"),
#     base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
# )
# MODEL = "qwen-turbo"  # 也可换 qwen-plus / qwen-max


def extract_json(text: str) -> dict | list | None:
    """从 LLM 输出中提取 JSON，处理常见的包裹格式"""
    # 尝试直接解析
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # 尝试提取 ```json ... ``` 代码块
    if "```" in text:
        blocks = text.split("```")
        for block in blocks:
            clean = block.removeprefix("json").removeprefix("JSON").strip()
            try:
                return json.loads(clean)
            except json.JSONDecodeError:
                continue

    return None


def structured_generate(
    prompt: str,
    output_schema: dict,
    system: str = None,
    max_retries: int = 3,
    model: str = None
) -> dict | None:
    """
    生成结构化输出，带校验和重试。

    Args:
        prompt: 用户 Prompt
        output_schema: 期望的输出 JSON Schema（用于描述格式）
        system: System Prompt
        max_retries: 最大重试次数
        model: 模型名称

    Returns:
        解析后的 dict，或 None（如果全部失败）
    """
    schema_str = json.dumps(output_schema, indent=2, ensure_ascii=False)
    model = model or MODEL

    full_prompt = f"""{prompt}

请严格按照以下 JSON Schema 格式输出，不要有其他文字:
{schema_str}"""

    for attempt in range(max_retries):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": full_prompt})

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0  # 结构化输出用低 temperature
        )

        raw_output = response.choices[0].message.content
        result = extract_json(raw_output)

        if result is not None:
            # 校验必需字段
            if isinstance(output_schema, dict) and "properties" in output_schema:
                required = output_schema.get("required", [])
                missing = [k for k in required if k not in result]
                if missing:
                    print(f"  [重试 {attempt + 1}] 缺少必需字段: {missing}")
                    full_prompt += f"\n\n注意：你的上次输出缺少了这些字段: {missing}，请确保包含所有必需字段。"
                    continue
            return result

        print(f"  [重试 {attempt + 1}] JSON 解析失败，重新生成...")
        full_prompt += "\n\n注意：请只输出合法的 JSON，不要有任何其他文字、markdown 格式或代码块标记。"

    return None


def main():
    print("=" * 50)
    print("  结构化输出生成器 Demo")
    print("=" * 50)

    # 示例 1: 信息提取
    print("\n📋 示例 1: 从文本中提取人物信息\n")

    text = "李华是一位来自北京的资深前端工程师，在字节跳动工作了5年，精通 React、TypeScript 和 Node.js。"

    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "姓名"},
            "city": {"type": "string", "description": "所在城市"},
            "company": {"type": "string", "description": "公司"},
            "role": {"type": "string", "description": "职位"},
            "experience_years": {"type": "integer", "description": "工作年限"},
            "skills": {"type": "array", "items": {"type": "string"}, "description": "技能列表"}
        },
        "required": ["name", "city", "company", "role", "skills"]
    }

    result = structured_generate(
        prompt=f"从以下文本中提取人物信息:\n{text}",
        output_schema=schema
    )

    if result:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print("提取失败!")

    # 示例 2: 任务分解（Agent 中常用）
    print("\n\n📋 示例 2: 任务分解为子步骤\n")

    task_schema = {
        "type": "object",
        "properties": {
            "task": {"type": "string", "description": "原始任务"},
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "step_id": {"type": "integer"},
                        "description": {"type": "string"},
                        "tool_needed": {"type": "string", "description": "需要的工具，如无则填 none"},
                        "depends_on": {"type": "array", "items": {"type": "integer"}}
                    }
                },
                "description": "分解后的步骤列表"
            },
            "estimated_time": {"type": "string", "description": "预计总耗时"}
        },
        "required": ["task", "steps", "estimated_time"]
    }

    result = structured_generate(
        prompt="请将以下任务分解为可执行的步骤:\n任务: 调研并对比 LangChain 和 LangGraph 两个框架的优缺点，写一份技术选型报告",
        output_schema=task_schema,
        system="你是一个擅长任务规划的 AI 助手。"
    )

    if result:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print("分解失败!")

    print("\n✅ Demo 完成!")


if __name__ == "__main__":
    main()
