import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from src.generator import generate_answer

st.set_page_config(
    page_title="Campus Genie 校园教务助手",
    page_icon="🎓",
    layout="centered",
)

st.title("🎓 Campus Genie")
st.caption("基于 RAG 的校园教务智能问答助手")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("输入你的教务问题，例如：选课时间、考试安排、学分要求……"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("正在检索资料并生成回答……"):
            answer = generate_answer(prompt)
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})