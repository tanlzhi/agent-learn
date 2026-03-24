"""
AI 研究助手 — 入口文件

启动命令行交互界面，与 AI 研究助手进行对话。

用法:
    python main.py
"""

import os
import sys
import json

# 将项目目录加入路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import AppConfig, config
from src.agent import ResearchAgent


WELCOME_MESSAGE = """
╔══════════════════════════════════════════════════════════════╗
║                   🤖 AI 研究助手                              ║
║                                                              ║
║  我可以帮你搜索信息、分析文档、进行计算、生成报告。             ║
║                                                              ║
║  特殊命令:                                                    ║
║    /help     - 查看帮助                                       ║
║    /status   - 查看 Agent 状态                                ║
║    /add <路径> - 添加文件到知识库                               ║
║    /memory   - 查看记忆统计                                    ║
║    /clear    - 清空对话历史                                    ║
║    /quit     - 退出                                           ║
╚══════════════════════════════════════════════════════════════╝
"""

HELP_MESSAGE = """
📖 使用帮助

1. 直接输入问题即可与 AI 研究助手对话
2. 助手可以使用以下工具:
   - 🔍 web_search: 搜索互联网信息
   - 🔢 calculator: 数学计算
   - ⏰ get_current_time: 获取当前时间
   - 📝 take_note: 记录研究笔记
   - 📄 summarize_text: 文本摘要

3. 你可以添加文档到知识库，助手会基于文档内容回答问题:
   /add path/to/document.txt

4. 助手会记住你的偏好和历史对话

💡 示例问题:
   - "帮我搜索一下 2024 年 AI Agent 的最新进展"
   - "计算一下 (1024 * 768) / 1920 的结果"
   - "现在几点了？"
   - "帮我整理一下关于 RAG 的研究笔记"
"""


def main():
    """主函数"""
    # 验证配置
    errors = config.validate()
    if errors:
        print("⚠️  配置问题:")
        for err in errors:
            print(f"   - {err}")
        print("\n💡 请在 .env 文件中配置 API Key，或设置环境变量")
        print("   详见: ../../.env.example")
        
        # 允许在没有 API Key 的情况下浏览代码
        proceed = input("\n是否继续？（输入内容不会实际调用 API）[y/N]: ")
        if proceed.lower() != "y":
            return
    
    # 创建 Agent
    agent = ResearchAgent(config)
    
    print(WELCOME_MESSAGE)
    
    while True:
        try:
            user_input = input("\n🧑 你: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 再见！")
            break
        
        if not user_input:
            continue
        
        # 处理特殊命令
        if user_input.startswith("/"):
            handle_command(user_input, agent)
            continue
        
        # 与 Agent 对话
        print("\n🤖 助手: ", end="", flush=True)
        try:
            response = agent.chat(user_input)
            print(response)
        except Exception as e:
            print(f"\n❌ 出现错误: {e}")
            if config.agent.verbose:
                import traceback
                traceback.print_exc()


def handle_command(command: str, agent: ResearchAgent):
    """处理特殊命令"""
    parts = command.split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""
    
    if cmd == "/help":
        print(HELP_MESSAGE)
    
    elif cmd == "/status":
        agent.print_status()
    
    elif cmd == "/add":
        if not arg:
            print("❌ 请指定文件路径: /add <文件路径>")
            return
        result = agent.add_knowledge_file(arg)
        print(f"📄 {result}")
    
    elif cmd == "/memory":
        stats = agent.memory.stats()
        print("\n📊 记忆系统统计:")
        print(f"  对话轮数: {stats['conversation_turns']}")
        print(f"  消息数: {stats['conversation_messages']}")
        print(f"  长期记忆: {stats['long_term_memories']} 条")
        print(f"  用户偏好: {stats['user_preferences']} 项")
    
    elif cmd == "/clear":
        agent.memory.conversation.clear()
        print("🗑  对话历史已清空")
    
    elif cmd in ("/quit", "/exit", "/q"):
        print("👋 再见！")
        sys.exit(0)
    
    else:
        print(f"❓ 未知命令: {cmd}。输入 /help 查看帮助。")


if __name__ == "__main__":
    main()
