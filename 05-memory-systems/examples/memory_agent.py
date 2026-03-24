"""
具备长期记忆的对话 Agent
========================
能记住用户偏好和历史交互的 Agent，展示记忆系统的实际价值。

用法:
    python memory_agent.py
"""

import os
import json
from datetime import datetime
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


class MemoryAgent:
    """具备短期+长期记忆的 Agent"""

    def __init__(self, db_path: str = "./memory_db"):
        self.llm_client = client
        self.chroma = chromadb.PersistentClient(path=db_path)
        self.collection = self.chroma.get_or_create_collection(
            name="long_term_memory",
            metadata={"hnsw:space": "cosine"}
        )
        self.conversation = []  # 短期记忆
        self.system_prompt = "你是用户的个人 AI 助手，善于记住用户的信息和偏好。"

    def _get_embedding(self, text: str) -> list:
        response = self.llm_client.embeddings.create(
            input=text, model=EMBEDDING_MODEL
        )
        return response.data[0].embedding

    def _recall(self, query: str, n: int = 3) -> list[str]:
        """从长期记忆中检索"""
        if self.collection.count() == 0:
            return []
        n = min(n, self.collection.count())
        results = self.collection.query(
            query_embeddings=[self._get_embedding(query)],
            n_results=n
        )
        return results['documents'][0] if results['documents'] else []

    def _memorize(self, content: str):
        """存入长期记忆"""
        self.collection.add(
            ids=[f"mem_{datetime.now().timestamp()}"],
            embeddings=[self._get_embedding(content)],
            documents=[content],
            metadatas=[{"timestamp": datetime.now().isoformat()}]
        )

    def _extract_facts(self, user_input: str, ai_response: str) -> list[str]:
        """从对话中提取值得记忆的事实"""
        prompt = f"""从以下对话中提取值得长期记住的用户信息（偏好、个人事实、重要请求等）。
如果没有值得记住的信息，返回空列表。

用户: {user_input}
AI: {ai_response}

以 JSON 数组格式输出，每条是一个字符串。例: ["用户喜欢Python", "用户住在北京"]
如果没有值得记忆的信息，输出: []"""

        response = self.llm_client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        try:
            text = response.choices[0].message.content.strip()
            text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            return json.loads(text)
        except:
            return []

    def chat(self, user_input: str) -> str:
        """主对话方法"""
        # 1. 检索相关长期记忆
        memories = self._recall(user_input)
        memory_context = ""
        if memories:
            memory_context = "\n你对用户的了解:\n" + "\n".join(f"- {m}" for m in memories)

        # 2. 构建 messages
        messages = [{"role": "system", "content": self.system_prompt + memory_context}]
        messages.extend(self.conversation[-10:])  # 最近5轮对话
        messages.append({"role": "user", "content": user_input})

        # 3. 获取回复
        response = self.llm_client.chat.completions.create(
            model=MODEL, messages=messages
        )
        ai_response = response.choices[0].message.content

        # 4. 更新短期记忆
        self.conversation.append({"role": "user", "content": user_input})
        self.conversation.append({"role": "assistant", "content": ai_response})

        # 5. 提取并存储长期记忆
        facts = self._extract_facts(user_input, ai_response)
        for fact in facts:
            self._memorize(fact)
            print(f"  [记忆] {fact}")

        return ai_response


def main():
    agent = MemoryAgent()

    print(f"\n{'='*50}")
    print(f"  记忆 Agent - 我能记住你说过的话")
    print(f"  /recall <关键词> 查看相关记忆")
    print(f"  /quit 退出")
    print(f"{'='*50}\n")

    while True:
        try:
            user_input = input("你: ").strip()
            if not user_input:
                continue
            if user_input.lower() == "/quit":
                print(f"再见! (共存储 {agent.collection.count()} 条记忆)")
                break
            if user_input.startswith("/recall "):
                query = user_input[8:]
                memories = agent._recall(query, n=5)
                print("相关记忆:")
                for m in memories:
                    print(f"  - {m}")
                continue

            response = agent.chat(user_input)
            print(f"\nAgent: {response}\n")

        except KeyboardInterrupt:
            print(f"\n再见! (共存储 {agent.collection.count()} 条记忆)")
            break


if __name__ == "__main__":
    main()
