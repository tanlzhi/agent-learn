"""
简易命令行聊天机器人
====================
模块 1 综合练习：实现一个支持多轮对话和流式输出的命令行聊天机器人。

用法:
    python chat_bot.py                      # 默认使用混元 (免费)
    python chat_bot.py --provider qwen      # 使用千问
    python chat_bot.py --provider hunyuan --model hunyuan-turbos-latest  # 指定模型

功能:
    - 支持混元和千问，一键切换
    - 多轮对话（自动维护上下文）
    - 流式输出（打字机效果）
    - 优雅的错误处理
    - 输入 /clear 清除对话历史
    - 输入 /model 查看当前模型信息
    - 输入 /quit 或 Ctrl+C 退出
"""

import os
import sys
import argparse
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ======== 模型配置 ========
PROVIDER_CONFIGS = {
    "hunyuan": {
        "api_key_env": "HUNYUAN_API_KEY",
        "base_url": "https://api.hunyuan.cloud.tencent.com/v1",
        "default_model": "hunyuan-lite",
        "display_name": "腾讯混元",
    },
    "qwen": {
        "api_key_env": "DASHSCOPE_API_KEY",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "default_model": "qwen-turbo",
        "display_name": "阿里千问",
    },
}


def create_client(provider):
    """根据 provider 创建 OpenAI 兼容客户端"""
    config = PROVIDER_CONFIGS[provider]
    api_key = os.getenv(config["api_key_env"])
    if not api_key:
        print(f"[错误] 请在 .env 文件中设置 {config['api_key_env']}")
        print(f"  获取地址:")
        if provider == "hunyuan":
            print(f"  https://console.cloud.tencent.com/hunyuan/start")
        else:
            print(f"  https://bailian.console.aliyun.com/")
        sys.exit(1)

    return OpenAI(api_key=api_key, base_url=config["base_url"])


def stream_chat(client, messages, system_prompt, model):
    """流式对话 — 适用于所有 OpenAI 兼容接口"""
    full_messages = [{"role": "system", "content": system_prompt}] + messages

    stream = client.chat.completions.create(
        model=model,
        messages=full_messages,
        stream=True
    )

    collected = ""
    for chunk in stream:
        if chunk.choices[0].delta.content:
            text = chunk.choices[0].delta.content
            print(text, end="", flush=True)
            collected += text

    print()  # 换行
    return collected


def main():
    parser = argparse.ArgumentParser(description="简易命令行聊天机器人（支持混元/千问）")
    parser.add_argument(
        "--provider",
        choices=list(PROVIDER_CONFIGS.keys()),
        default="hunyuan",
        help="LLM 提供商 (默认: hunyuan)"
    )
    parser.add_argument(
        "--model",
        default=None,
        help="指定模型名称 (默认使用 provider 的默认模型)"
    )
    args = parser.parse_args()

    provider = args.provider
    config = PROVIDER_CONFIGS[provider]
    model = args.model or config["default_model"]
    display_name = config["display_name"]

    # 初始化客户端
    client = create_client(provider)

    system_prompt = (
        "你是一个友好且专业的 AI 助手。你的回答简洁有条理，"
        "善于用通俗易懂的方式解释复杂概念。"
    )

    messages = []

    print(f"\n{'='*50}")
    print(f"  命令行聊天机器人")
    print(f"  提供商: {display_name} | 模型: {model}")
    print(f"  /clear 清除历史 | /model 查看模型 | /quit 退出")
    print(f"{'='*50}\n")

    while True:
        try:
            user_input = input("你: ").strip()

            if not user_input:
                continue

            if user_input.lower() == "/quit":
                print("\n再见!")
                break

            if user_input.lower() == "/clear":
                messages.clear()
                print("[对话历史已清除]\n")
                continue

            if user_input.lower() == "/model":
                print(f"[提供商: {display_name} | 模型: {model} | 历史消息数: {len(messages)}]\n")
                continue

            messages.append({"role": "user", "content": user_input})

            print(f"\nAI: ", end="")

            try:
                response = stream_chat(client, messages, system_prompt, model)
                messages.append({"role": "assistant", "content": response})
            except Exception as e:
                print(f"\n[错误] API 调用失败: {e}")
                messages.pop()  # 移除失败的用户消息
                continue

            print()  # 额外空行

        except KeyboardInterrupt:
            print("\n\n再见!")
            break
        except EOFError:
            print("\n\n再见!")
            break


if __name__ == "__main__":
    main()
