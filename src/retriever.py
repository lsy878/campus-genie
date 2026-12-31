import os
import re
import chromadb
from sentence_transformers import SentenceTransformer

VECTOR_DIR = "vector_store"
COLLECTION_NAME = "campus_genie"

LOCAL_MODEL = r"D:\缓存\modelscope\models\models\BAAI--bge-small-zh-v1.5\snapshots\master"
MODEL_NAME = LOCAL_MODEL if os.path.exists(LOCAL_MODEL) else "BAAI/bge-small-zh-v1.5"

_model = None
_collection = None
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："
DEFAULT_SCORE_THRESHOLD = 0.25

MAJOR_ALIAS = {
    "计创": "计算机科学与技术（创新班） 创新班",
    "计科": "计算机科学与技术",
    "软件": "软件工程",
    "网络": "网络工程",
    "大数据": "数据科学与大数据技术",
    "网安": "网络空间安全",
}

SYNONYM_MAP = {
    "公选课": "通识选修课 公选课",
    "公选": "通识选修课",
    "艺术类": "艺术类 通识选修课",
    "选修课": "通识选修课 专业选修课",
}


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=VECTOR_DIR)
        _collection = client.get_or_create_collection(name=COLLECTION_NAME)
    return _collection


def expand_query(query: str) -> str:
    expanded = query

    # 公选课 / 通识选修课 要求类问题，补学分要求关键词
    if any(k in query for k in ["公选", "通识选修"]):
        if any(k in query for k in ["要求", "学分", "修满", "多少", "艺术类"]):
            expanded += " 通识选修课 学分要求 4学分 64学时 艺术类 2学分 前三学年"

    for short, full in MAJOR_ALIAS.items():
        if short in query:
            expanded += " " + full
    for short, full in SYNONYM_MAP.items():
        if short in query:
            expanded += " " + full
    return expanded


def fallback_message(query: str) -> str:
    if any(k in query for k in ["选课时间", "什么时候开始", "几号", "第几周", "什么时候选"]):
        return "具体选课时间每年由教务处通知确定，知识库中无固定日期。建议查看最新选课文件或咨询教务处。"
    if "公选" in query or "选修" in query:
        return "用户所说的公选课在培养方案中对应“通识选修课”。通识选修课须修满4学分（64学时），其中艺术类课程至少2学分，建议前三学年完成；具体开课、考核以当学期选课系统及教务处通知为准。"
    if any(k in query for k in ["综评", "综合测评"]):
        return "知识库中未找到该问题的直接说明，建议查阅学生手册综评细则或咨询辅导员/教务处。"
    if any(k in query for k in ["重修", "补考", "绩点"]):
        return "知识库中未找到该问题的直接说明，建议查阅学生手册学籍管理章节或咨询教务处。"
    return "知识库中未找到直接说明，建议查阅学生手册、教务处通知或咨询教务处。"


def retrieve(query: str, top_k: int = 5, score_threshold: float = DEFAULT_SCORE_THRESHOLD):
    model = get_model()
    collection = get_collection()

    expanded_query = expand_query(query)
    query_text = QUERY_INSTRUCTION + expanded_query
    query_embedding = model.encode([query_text], normalize_embeddings=True).tolist()

    candidate_k = min(max(top_k * 4, 12), 25)
    results = collection.query(query_embeddings=query_embedding, n_results=candidate_k)

    docs = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    query_terms = re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fa5]{2,}", query)

    candidates = []
    for d, m, dist in zip(docs, metadatas, distances):
        score = 1 - dist

        for term in query_terms:
            if term and term in d:
                score += 0.03

        if any(k in expanded_query for k in ["附加", "条件"]):
            if any(k in d for k in ["附加条件", "发明专利", "CCF", "EI", "SCI"]):
                score += 0.25

        if any(k in expanded_query for k in ["辅修", "微专业", "双学士", "第二学士"]):
            if any(k in d for k in ["【辅修微专业】", "辅修专业", "辅修学位", "微专业", "双学士"]):
                score += 0.25

        for major in ["创新班", "软件工程", "网络工程", "数据科学", "网络空间安全", "计算机科学与技术"]:
            if major in expanded_query and major in d:
                score += 0.1

        if any(k in query for k in ["公选", "艺术类", "通识选修"]):
            if "通识选修课" in d or "艺术类" in d or "公选课" in d:
                score += 0.15

        if any(k in query for k in ["公选", "选修课", "水课", "推荐", "怎么样", "评价"]):
            if "【公选课" in d or "公选课" in d:
                score += 0.15

        if "学分" in query and "【学分结构】" in d:
            score += 0.12

        # 公选课/通识选修课 要求类，强加权到学分要求片段
        if any(k in query for k in ["公选", "通识选修"]):
            if any(k in query for k in ["要求", "学分", "修满", "多少", "艺术类"]):
                if "通识选修课" in d and ("4学分" in d or "64学时" in d or "艺术类" in d):
                    score += 0.5

        candidates.append({
            "text": d,
            "source": m.get("source", "unknown"),
            "score": round(score, 4),
        })

    candidates.sort(key=lambda x: x["score"], reverse=True)

    # 公选课/通识选修课 要求类：优先返回含学分要求或艺术类的片段
    if any(k in query for k in ["公选", "通识选修", "艺术类"]):
        priority = [
            c for c in candidates
            if ("通识选修课" in c["text"] and ("4学分" in c["text"] or "64学时" in c["text"] or "艺术类" in c["text"]))
            or ("艺术类" in c["text"] and "学分" in c["text"])
        ]
        if priority:
            return priority[:top_k]

    top = candidates[:top_k]

    if not top or top[0]["score"] < score_threshold:
        return [{
            "text": fallback_message(query),
            "source": "fallback",
            "score": 0.0,
        }]

    return top


if __name__ == "__main__":
    test_queries = [
        "公选课有什么要求",
        "公选课艺术类要修多少学分",
        "通识选修课有什么要求",
        "创新班毕业需要多少学分",
        "计创附加条件有哪些",
        "书法鉴赏怎么样",
        "选课什么时候开始",
    ]
    for q in test_queries:
        print(f"\n==== 问题：{q} ====")
        res = retrieve(q, top_k=5)
        for i, r in enumerate(res, 1):
            print(f"[{i}] 来源={r['source']} 分数={r['score']}")
            print(r["text"][:220].replace("\n", " "))