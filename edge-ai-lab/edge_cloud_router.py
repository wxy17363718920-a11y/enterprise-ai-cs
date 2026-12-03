import os
import re
import time
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# 端侧本地 llama.cpp 服务地址（OpenAI 兼容接口）
EDGE_CLIENT = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key="local-llama-cpp")
# 云端大模型地址（可选，填了 Key 就能走云端）
CLOUD_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
CLOUD_CLIENT = OpenAI(base_url="https://api.deepseek.com", api_key=CLOUD_KEY or "placeholder")


def should_route_to_edge(query: str) -> tuple[bool, str]:
    """端边云协同路由策略：含敏感隐私或短平快日常问答走端侧，复杂深度推理走云端"""
    # 1. 隐私保护：检测手机号/身份证等敏感字段，数据不出端
    if re.search(r"1[3-9]\d{9}", query) or any(k in query for k in ["密码", "身份证", "隐私", "本地"]):
        return True, "命中隐私保护策略（数据不出本地）"
    # 2. 低延迟/降本：短问题直接端侧本地秒回，零 API 成本
    if len(query) <= 20 and not any(k in query for k in ["架构", "对比", "详细分析", "方案"]):
        return True, "命中轻量级短问答策略（低延迟、零成本）"
    return False, "复杂推理任务（调度云端大模型）"


def chat(query: str):
    use_edge, reason = should_route_to_edge(query)
    print(f"\n用户提问: {query}")
    print(f"路由决策: {'[端侧 llama.cpp]' if use_edge else '[云端 DeepSeek]'} -> 原因: {reason}")

    t0 = time.perf_counter()
    if use_edge:
        try:
            resp = EDGE_CLIENT.chat.completions.create(
                model="local-qwen",
                messages=[{"role": "user", "content": query}],
                max_tokens=150,
                temperature=0.3,
            )
            ms = (time.perf_counter() - t0) * 1000
            print(f"端侧回复 ({ms:.0f} ms): {resp.choices[0].message.content.strip()}")
        except Exception as e:
            print(f"❌ 端侧连接失败（请确认已启动 llama-server 8088 端口）: {e}")
    else:
        if not CLOUD_KEY:
            print("ℹ️ 未配置 DEEPSEEK_API_KEY，此处演示路由到云端分支（可在 .env 中配置后实测）")
            return
        resp = CLOUD_CLIENT.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": query}],
            max_tokens=300,
        )
        ms = (time.perf_counter() - t0) * 1000
        print(f"云端回复 ({ms:.0f} ms): {resp.choices[0].message.content.strip()}")


if __name__ == "__main__":
    print("=== 端边云协同 AI 路由演示 ===")
    chat("你好，介绍一下你自己")
    chat("我的手机号是13800138000，帮我查下隐私保护说明")
    chat("请详细分析并对比端侧大模型量化部署和云端推理架构的优缺点")
