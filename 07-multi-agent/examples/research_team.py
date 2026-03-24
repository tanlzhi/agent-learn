"""
多 Agent 研究团队
==================
包含 Researcher、Writer、Reviewer 三个角色，协作完成一篇研究报告。

用法:
    python research_team.py "你的研究主题"
    python research_team.py  # 使用默认主题
"""

import os
import sys
import json
from dataclasses import dataclass, field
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


@dataclass
class TeamMessage:
    sender: str
    content: str
    msg_type: str = "text"


class TeamAgent:
    def __init__(self, name: str, role: str, system_prompt: str):
        self.name = name
        self.role = role
        self.system_prompt = system_prompt

    def run(self, task: str, context: str = "") -> str:
        user_content = f"任务: {task}"
        if context:
            user_content += f"\n\n参考信息:\n{context}"

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_content}
            ],
            temperature=0.7
        )
        return response.choices[0].message.content


class ResearchTeam:
    """研究团队：Researcher → Writer → Reviewer → Writer(修改)"""

    def __init__(self):
        self.researcher = TeamAgent(
            "Researcher", "研究员",
            "你是一个资深技术研究员。你的工作是深入调研给定主题，收集关键信息、数据和观点。"
            "输出要有条理，包含核心发现、关键数据和重要趋势。"
        )
        self.writer = TeamAgent(
            "Writer", "作家",
            "你是一个专业的技术作家。基于研究材料写出结构清晰、深入浅出的技术报告。"
            "报告应包含：摘要、背景、核心内容、分析、结论和展望。"
        )
        self.reviewer = TeamAgent(
            "Reviewer", "审稿人",
            "你是一个严格的技术审稿人。你会从准确性、完整性、逻辑性、可读性四个维度"
            "审查报告，指出具体问题并给出改进建议。如果质量达标，说 APPROVED。"
        )

    def run(self, topic: str) -> str:
        print(f"\n{'='*60}")
        print(f"  研究团队启动 — 主题: {topic}")
        print(f"{'='*60}\n")

        # Phase 1: 研究
        print("Phase 1: Researcher 调研中...")
        research = self.researcher.run(
            f"对以下主题进行深入调研: {topic}",
        )
        print(f"  完成 ({len(research)} 字)\n")

        # Phase 2: 写作
        print("Phase 2: Writer 撰写报告...")
        draft = self.writer.run(
            f"基于研究材料撰写一份技术报告，主题: {topic}",
            context=research
        )
        print(f"  完成 ({len(draft)} 字)\n")

        # Phase 3: 审稿
        print("Phase 3: Reviewer 审查报告...")
        review = self.reviewer.run(
            "审查以下技术报告",
            context=draft
        )
        print(f"  审查意见: {review[:200]}...\n")

        # Phase 4: 修改
        if "APPROVED" not in review:
            print("Phase 4: Writer 根据反馈修改...")
            final = self.writer.run(
                f"根据审稿意见修改报告。主题: {topic}",
                context=f"原稿:\n{draft}\n\n审稿意见:\n{review}"
            )
            print(f"  完成 ({len(final)} 字)\n")
        else:
            print("Phase 4: 审稿通过，无需修改!\n")
            final = draft

        return final


def main():
    topic = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "AI Agent 技术现状与未来发展趋势"

    team = ResearchTeam()
    report = team.run(topic)

    print("=" * 60)
    print("  最终报告")
    print("=" * 60)
    print(report)

    # 保存到文件
    output_path = f"research_report.md"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"# {topic}\n\n{report}")
    print(f"\n报告已保存至: {output_path}")


if __name__ == "__main__":
    main()
