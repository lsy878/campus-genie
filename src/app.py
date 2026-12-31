import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from src.generator import generate_answer
from src.upload_utils import build_temp_index

st.set_page_config(
    page_title="Campus Genie 校园教务助手",
    page_icon="🎓",
    layout="centered",
)

st.title("🎓 Campus Genie")
st.caption("基于 RAG 的校园教务智能问答助手")


def clean_answer(text: str) -> str:
    """去掉回答中的 Markdown 加粗符号，避免在 HTML 气泡里直接显示星号。"""
    return text.replace("**", "")


# ===== 初始化会话数据 =====
if "conversations" not in st.session_state:
    st.session_state.conversations = []

if "active_index" not in st.session_state:
    st.session_state.active_index = None

# ===== 左侧边栏：上传 + 提问指南 =====
with st.sidebar:
    st.header("上传补充资料")
    st.caption("仅支持 .txt / .md 文件，用于临时扩充知识库。")
    uploaded_file = st.file_uploader(
        "选择文件",
        type=["txt", "md"],
        accept_multiple_files=False,
    )
    if uploaded_file is not None:
        if not uploaded_file.name.lower().endswith((".txt", ".md")):
            st.error("文件格式不支持，仅允许上传 .txt 或 .md 文件。")
        elif st.session_state.get("uploaded_name") != uploaded_file.name:
            with st.spinner("正在处理上传文件..."):
                n_chunks = build_temp_index(uploaded_file)
            st.session_state["uploaded_name"] = uploaded_file.name
            st.success(f"已上传并处理：{uploaded_file.name}，切分为 {n_chunks} 个片段。")
            st.info("现在可以直接针对该文件内容提问。")

    st.divider()
    st.header("提问指南")
    st.markdown(
        """
        **能回答：** 培养方案与学分、辅修/微专业/第二学士学位、学生手册与学籍管理、选课与重修、综合测评、公选课。

        **提问小贴士：**
        - 尽量带上专业名称或简称（计创 / 计科 / 软件 / 网络 / 大数据 / 网安）
        - 问学分、条款时直接说“多少学分 / 有哪些条件”
        - 公选课建议带课程名或教师名
        - 选课时间等动态信息请以教务处最新通知为准
        - 一次问一个主题

        **可以这样问：**
        - 创新班毕业需要多少学分？
        - 软件工程专业总学分是多少？
        - 重修怎么申请？
        - 书法鉴赏怎么样？
        """
    )

# ===== 右侧边栏：历史问题列表 =====
with st.sidebar:
    st.divider()
    st.header("历史提问")
    if not st.session_state.conversations:
        st.caption("暂无历史记录")
    else:
        for i, conv in enumerate(st.session_state.conversations):
            label = conv["question"][:24] + ("…" if len(conv["question"]) > 24 else "")
            if st.button(label, key=f"history_{i}", use_container_width=True):
                st.session_state.active_index = i
                st.rerun()

    if st.button("清空历史", use_container_width=True):
        st.session_state.conversations = []
        st.session_state.active_index = None
        st.session_state.pop("uploaded_name", None)
        st.rerun()

# ===== 主区域：展示当前选中问题的完整对话 =====
if st.session_state.active_index is not None and 0 <= st.session_state.active_index < len(st.session_state.conversations):
    conv = st.session_state.conversations[st.session_state.active_index]

    st.markdown(
        f"""
        <div style="display:flex; justify-content:flex-end; margin:8px 0;">
            <div style="background:#DCF8C6; color:#111; padding:10px 14px; border-radius:14px; max-width:75%; text-align:left;">
                {conv["question"]}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div style="display:flex; justify-content:flex-start; margin:8px 0;">
            <div style="background:#F1F3F5; color:#111; padding:10px 14px; border-radius:14px; max-width:75%; text-align:left;">
                {clean_answer(conv["answer"])}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ===== 提问栏 =====
placeholder = (
    "输入你的教务问题，例如：创新班毕业需要多少学分？ / 软件工程专业总学分是多少？ / 重修怎么申请？"
)

if prompt := st.chat_input(placeholder):
    st.markdown(
        f"""
        <div style="display:flex; justify-content:flex-end; margin:8px 0;">
            <div style="background:#DCF8C6; color:#111; padding:10px 14px; border-radius:14px; max-width:75%; text-align:left;">
                {prompt}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.spinner("正在检索资料并生成回答……"):
        answer = generate_answer(prompt)

    st.markdown(
        f"""
        <div style="display:flex; justify-content:flex-start; margin:8px 0;">
            <div style="background:#F1F3F5; color:#111; padding:10px 14px; border-radius:14px; max-width:75%; text-align:left;">
                {clean_answer(answer)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.session_state.conversations.append({"question": prompt, "answer": answer})
    st.session_state.active_index = len(st.session_state.conversations) - 1