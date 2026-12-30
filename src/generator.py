import os
from dotenv import load_dotenv
from openai import OpenAI
from src.upload_utils import retrieve_with_upload

load_dotenv()
import streamlit as st

try:
    if "DEEPSEEK_API_KEY" in st.secrets:
        os.environ["DEEPSEEK_API_KEY"] = st.secrets["DEEPSEEK_API_KEY"]
except Exception:
    pass

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise RuntimeError("未找到 DEEPSEEK_API_KEY，请检查项目根目录 .env 文件")

client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com/v1",
)


def _build_prompt(question: str, chunks: list[dict]) -> str:
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("source", "未知来源")
        text = chunk.get("text", "")
        context_parts.append(f"[片段{i}] 来源：{source}\n{text}")

    context = "\n\n".join(context_parts)

    return f"""你是一个校园教务问答助手。请严格根据下面提供的知识片段回答用户问题。

规则：
1. 只使用知识片段中的信息回答，不要编造片段中没有的内容。
2. 如果知识片段不足以回答问题，请直接说明“根据现有资料无法回答该问题”，不要猜测。
3. 回答要简洁、准确，面向校园教务场景。

知识片段：
{context}

用户问题：{question}

请回答："""


def generate_answer(question: str, top_k: int = 5) -> str:
    chunks = retrieve_with_upload(question, top_k=top_k)

    if len(chunks) == 1 and chunks[0].get("source") == "fallback":
        return chunks[0].get("text", "未检索到相关资料，请尝试换个问法。")

    prompt = _build_prompt(question, chunks)

    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=1024,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"生成回答时出错：{e}"


if __name__ == "__main__":
    test_q = "选课什么时候开始？"
    print("问题：", test_q)
    print("回答：", generate_answer(test_q))