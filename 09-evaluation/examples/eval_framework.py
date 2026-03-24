"""
轻量 Agent 评估框架

提供测试用例管理、多种评估方法、自动评估执行和结果报告生成。

用法:
    python eval_framework.py

示例输出:
    运行一组测试用例，使用规则匹配和 LLM-as-Judge 两种方法评估，
    生成评估报告。
"""

import os
import json
import time
import hashlib
from datetime import datetime
from typing import Any, Callable
from dataclasses import dataclass, field, asdict
from dotenv import load_dotenv

load_dotenv()

# === 选择你的模型提供商（取消注释其中一个）===

# 腾讯混元（hunyuan-lite 免费）
_EVAL_API_KEY = os.getenv("HUNYUAN_API_KEY")
_EVAL_BASE_URL = "https://api.hunyuan.cloud.tencent.com/v1"
_EVAL_MODEL = "hunyuan-lite"

# # 阿里千问
# _EVAL_API_KEY = os.getenv("DASHSCOPE_API_KEY")
# _EVAL_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
# _EVAL_MODEL = "qwen-turbo"

# ============================================================
# 数据模型
# ============================================================

@dataclass
class TestCase:
    """单个测试用例"""
    id: str
    input: str
    expected_output: str
    category: str = "general"
    difficulty: str = "medium"
    tags: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass
class EvalResult:
    """单个评估结果"""
    test_case_id: str
    actual_output: str
    scores: dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0
    tokens_used: int = 0
    cost_usd: float = 0.0
    error: str | None = None


@dataclass
class EvalSuite:
    """评估套件（一组测试用例 + 评估配置）"""
    name: str
    test_cases: list[TestCase] = field(default_factory=list)
    
    def add(self, test_case: TestCase):
        self.test_cases.append(test_case)
    
    def filter_by(self, category: str = None, difficulty: str = None, 
                  tags: list[str] = None) -> list[TestCase]:
        """按条件筛选测试用例"""
        result = self.test_cases
        if category:
            result = [tc for tc in result if tc.category == category]
        if difficulty:
            result = [tc for tc in result if tc.difficulty == difficulty]
        if tags:
            result = [tc for tc in result if any(t in tc.tags for t in tags)]
        return result


# ============================================================
# 评估器
# ============================================================

class Evaluator:
    """评估器基类"""
    name: str = "base"
    
    def evaluate(self, actual: str, expected: str, **kwargs) -> float:
        raise NotImplementedError


class KeywordEvaluator(Evaluator):
    """关键词匹配评估器"""
    name = "keyword"
    
    def evaluate(self, actual: str, expected: str, 
                 keywords: list[str] = None, **kwargs) -> float:
        if keywords is None:
            # 从期望输出中提取关键词（简单分词）
            keywords = [w for w in expected.split() if len(w) > 2]
        
        if not keywords:
            return 0.0
        
        actual_lower = actual.lower()
        matched = sum(1 for kw in keywords if kw.lower() in actual_lower)
        return matched / len(keywords)


class NumericEvaluator(Evaluator):
    """数值匹配评估器"""
    name = "numeric"
    
    def evaluate(self, actual: str, expected: str, 
                 tolerance: float = 0.01, **kwargs) -> float:
        import re
        try:
            expected_num = float(expected.strip())
            numbers = re.findall(r'-?\d+\.?\d*', actual)
            for num_str in numbers:
                if abs(float(num_str) - expected_num) <= tolerance:
                    return 1.0
            return 0.0
        except ValueError:
            return 0.0


class LLMJudgeEvaluator(Evaluator):
    """LLM-as-Judge 评估器"""
    name = "llm_judge"
    
    JUDGE_PROMPT = """你是一个 AI 输出质量评估专家。
    
请评估以下 Agent 回答的质量。

**问题**: {question}
**参考答案**: {reference}
**Agent 回答**: {answer}

请给出 0.0 到 1.0 的评分，并简要说明理由。

严格按以下 JSON 格式输出：
{{"score": <0.0-1.0>, "reasoning": "<简要说明>"}}"""
    
    def __init__(self, model: str = None):
        self.model = model or _EVAL_MODEL
    
    def evaluate(self, actual: str, expected: str, 
                 question: str = "", **kwargs) -> float:
        try:
            from openai import OpenAI
            client = OpenAI(
                api_key=_EVAL_API_KEY,
                base_url=_EVAL_BASE_URL
            )
            
            prompt = self.JUDGE_PROMPT.format(
                question=question or "(未提供)",
                reference=expected,
                answer=actual
            )
            
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0
            )
            
            result = json.loads(response.choices[0].message.content)
            return float(result.get("score", 0.0))
        
        except Exception as e:
            print(f"  ⚠️ LLM Judge 评估失败: {e}")
            return 0.0


# ============================================================
# 评估引擎
# ============================================================

class EvalEngine:
    """评估执行引擎
    
    协调 Agent 函数、评估器和报告生成。
    """
    
    def __init__(self, agent_fn: Callable[[str], str], 
                 evaluators: list[Evaluator] = None):
        """
        Args:
            agent_fn: Agent 函数，输入问题字符串，返回回答字符串
            evaluators: 评估器列表
        """
        self.agent_fn = agent_fn
        self.evaluators = evaluators or [KeywordEvaluator()]
    
    def run(self, suite: EvalSuite, verbose: bool = True) -> list[EvalResult]:
        """运行评估"""
        results = []
        
        if verbose:
            print(f"\n🚀 开始评估: {suite.name}")
            print(f"   测试用例: {len(suite.test_cases)} 个")
            print(f"   评估器: {[e.name for e in self.evaluators]}")
            print("-" * 60)
        
        for i, tc in enumerate(suite.test_cases, 1):
            if verbose:
                print(f"\n[{i}/{len(suite.test_cases)}] {tc.id}")
            
            # 调用 Agent
            start = time.time()
            try:
                actual_output = self.agent_fn(tc.input)
                latency = (time.time() - start) * 1000
                error = None
            except Exception as e:
                actual_output = ""
                latency = (time.time() - start) * 1000
                error = str(e)
                if verbose:
                    print(f"  ❌ Agent 执行出错: {error}")
            
            # 多评估器评分
            scores = {}
            for evaluator in self.evaluators:
                score = evaluator.evaluate(
                    actual=actual_output,
                    expected=tc.expected_output,
                    question=tc.input
                )
                scores[evaluator.name] = score
            
            result = EvalResult(
                test_case_id=tc.id,
                actual_output=actual_output,
                scores=scores,
                latency_ms=latency,
                error=error
            )
            results.append(result)
            
            if verbose:
                avg_score = sum(scores.values()) / len(scores) if scores else 0
                status = "✅" if avg_score >= 0.7 else "❌"
                scores_str = ", ".join(f"{k}={v:.2f}" for k, v in scores.items())
                print(f"  {status} [{scores_str}] ({latency:.0f}ms)")
        
        return results
    
    @staticmethod
    def generate_report(suite_name: str, results: list[EvalResult]) -> dict:
        """生成评估报告"""
        if not results:
            return {"error": "无评估结果"}
        
        # 收集所有评估器名称
        all_evaluators = set()
        for r in results:
            all_evaluators.update(r.scores.keys())
        
        # 按评估器统计
        evaluator_stats = {}
        for eval_name in all_evaluators:
            scores = [r.scores.get(eval_name, 0) for r in results]
            evaluator_stats[eval_name] = {
                "avg": sum(scores) / len(scores),
                "min": min(scores),
                "max": max(scores),
                "pass_rate": sum(1 for s in scores if s >= 0.7) / len(scores)
            }
        
        # 总体统计
        all_scores = []
        for r in results:
            if r.scores:
                all_scores.append(sum(r.scores.values()) / len(r.scores))
        
        latencies = [r.latency_ms for r in results]
        errors = [r for r in results if r.error]
        
        report = {
            "suite": suite_name,
            "timestamp": datetime.now().isoformat(),
            "total_cases": len(results),
            "error_count": len(errors),
            "overall": {
                "avg_score": sum(all_scores) / len(all_scores) if all_scores else 0,
                "pass_rate": sum(1 for s in all_scores if s >= 0.7) / len(all_scores) if all_scores else 0,
            },
            "by_evaluator": evaluator_stats,
            "latency": {
                "avg_ms": sum(latencies) / len(latencies),
                "p50_ms": sorted(latencies)[len(latencies) // 2],
                "p95_ms": sorted(latencies)[int(len(latencies) * 0.95)],
                "max_ms": max(latencies),
            }
        }
        
        return report
    
    @staticmethod
    def print_report(report: dict):
        """打印格式化的评估报告"""
        print("\n" + "=" * 60)
        print(f"📊 评估报告: {report['suite']}")
        print(f"📅 时间: {report['timestamp']}")
        print("=" * 60)
        
        overall = report["overall"]
        print(f"\n📈 总体结果:")
        print(f"   测试用例: {report['total_cases']} 个")
        print(f"   错误数:   {report['error_count']} 个")
        print(f"   平均得分: {overall['avg_score']:.3f}")
        print(f"   通过率:   {overall['pass_rate']:.1%}")
        
        print(f"\n📐 各评估器详情:")
        for name, stats in report["by_evaluator"].items():
            print(f"   {name}:")
            print(f"     平均={stats['avg']:.3f}, "
                  f"范围=[{stats['min']:.2f}, {stats['max']:.2f}], "
                  f"通过率={stats['pass_rate']:.1%}")
        
        lat = report["latency"]
        print(f"\n⏱ 延迟统计:")
        print(f"   平均: {lat['avg_ms']:.0f}ms")
        print(f"   P50:  {lat['p50_ms']:.0f}ms")
        print(f"   P95:  {lat['p95_ms']:.0f}ms")
        print(f"   最大: {lat['max_ms']:.0f}ms")
        
        print("=" * 60)


# ============================================================
# 演示
# ============================================================

def demo():
    """运行评估演示"""
    
    # 1. 创建测试套件
    suite = EvalSuite(name="Agent 基础能力评估")
    
    suite.add(TestCase(
        id="qa_001",
        input="Python 中 list 和 tuple 的区别？",
        expected_output="list 可变 mutable，tuple 不可变 immutable",
        category="knowledge",
        difficulty="easy"
    ))
    suite.add(TestCase(
        id="qa_002",
        input="什么是 RAG？",
        expected_output="RAG 检索增强生成，通过检索外部知识来增强 LLM 的回答",
        category="knowledge",
        difficulty="medium"
    ))
    suite.add(TestCase(
        id="calc_001",
        input="计算 (15 + 27) * 3 的结果",
        expected_output="126",
        category="calculation",
        difficulty="easy"
    ))
    suite.add(TestCase(
        id="qa_003",
        input="解释 Agent 中的 ReAct 模式",
        expected_output="ReAct 是 Reasoning + Acting 的结合，Agent 交替进行推理思考和执行动作",
        category="knowledge",
        difficulty="hard"
    ))
    
    # 2. 模拟 Agent 函数
    mock_responses = {
        "qa_001": "list 是可变序列，可以增删改；tuple 是不可变序列，创建后不能修改。",
        "qa_002": "RAG（Retrieval-Augmented Generation）是一种通过检索相关文档来增强大语言模型生成能力的技术。",
        "calc_001": "结果是 (15 + 27) * 3 = 42 * 3 = 126",
        "qa_003": "ReAct 模式让 Agent 在推理和行动之间交替执行。Agent 先思考下一步该做什么（Thought），然后执行一个动作（Action），观察结果（Observation），再进行下一轮思考。"
    }
    
    def mock_agent(question: str) -> str:
        """模拟 Agent 响应"""
        for key, response in mock_responses.items():
            if any(kw in question for kw in key.split("_")):
                time.sleep(0.1)  # 模拟延迟
                return response
        return "我不确定如何回答这个问题。"
    
    # 3. 配置评估器
    evaluators = [
        KeywordEvaluator(),
        NumericEvaluator(),
    ]
    
    # 4. 运行评估
    engine = EvalEngine(agent_fn=mock_agent, evaluators=evaluators)
    results = engine.run(suite, verbose=True)
    
    # 5. 生成报告
    report = engine.generate_report(suite.name, results)
    engine.print_report(report)
    
    # 6. 保存报告
    report_path = os.path.join(os.path.dirname(__file__), "eval_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n📁 报告已保存到: {report_path}")


if __name__ == "__main__":
    demo()
