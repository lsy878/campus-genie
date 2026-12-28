# Campus Genie - 基于 RAG 的校园教务智能问答助手

## 项目结构

- `src/ingest.py`：知识库构建与向量化
- `src/retriever.py`：向量检索接口 `retrieve(question, top_k)`
- `src/generator.py`：Prompt 组装 + DeepSeek 生成回答
- `src/app.py`：Streamlit 问答界面
- `data/`：原始教务文档
- `vector_store/`：向量库（本地运行 `ingest` 后生成，不提交）

## 环境配置

1. 安装依赖：
   ```bash
   pip install -r requirements.txt