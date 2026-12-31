import os
import re
import chromadb
from collections import Counter
from sentence_transformers import SentenceTransformer

DATA_DIR = "data"
VECTOR_DIR = "vector_store"
COLLECTION_NAME = "campus_genie"

LOCAL_MODEL = r"D:\缓存\modelscope\models\BAAI--bge-small-zh-v1.5\snapshots\master"
MODEL_NAME = LOCAL_MODEL if os.path.exists(LOCAL_MODEL) else "BAAI/bge-small-zh-v1.5"


def load_txt_files(data_dir):
    docs = []
    for name in os.listdir(data_dir):
        if name.endswith((".txt", ".md")):
            path = os.path.join(data_dir, name)
            with open(path, "r", encoding="utf-8") as f:
                docs.append({"source": name, "text": f.read()})
    return docs


def split_credit_table(text):
    chunks = []
    pattern = re.compile(
        r"^(计算机科学与技术（创新班）|计算机科学与技术|软件工程|网络工程|数据科学与大数据技术|网络空间安全)\s+"
        r"(\d+)\s+(\d+\.?\d*)\s+(\d+\.?\d*)\s+(\d+\.?\d*)\s+(\d+\.?\d*)\s+(\d+\.?\d*)\s+(\d+)",
        re.M,
    )
    for m in pattern.finditer(text):
        major, total, gen, prof, req, elec, prac, ext = m.groups()
        chunks.append(
            f"【学分结构】{major}：专业总学分{total}，通识{gen}，专业{prof}，"
            f"必修{req}，选修{elec}，集中实践{prac}，素质拓展{ext}。"
        )
    return chunks


def split_minor_table(text):
    chunks = []
    minor_data = [
        ("计科（创新班）", "方案未设置", "方案未设置", "方案未设置", "方案未设置"),
        ("计算机科学与技术", "24.5（18.5/6）", "56（46.5/9.5）", "人工智能微专业 16（3/13）", "第二学士 68.5（47/21.5）"),
        ("软件工程", "25（21/4）", "45（33/12）", "软件工程微专业 10（7/3）", "双学士 50（41.5/8.5）"),
        ("网络工程", "25（18/7）", "55（45.5/9.5）", "微专业 16（14/2）", "第二学士 68（56/12）"),
        ("数据科学与大数据技术", "无", "无", "微专业 18（13.5/4.5）", "无"),
        ("网络空间安全", "23.5（19/4.5）", "66.5（56.5/10）", "微专业 17.5（17.5/0）", "第二学士 69（56.5/12.5）"),
    ]
    for major, minor, degree, micro, second in minor_data:
        chunks.append(
            f"【辅修微专业】{major}：辅修专业 {minor}；辅修学位 {degree}；"
            f"微专业 {micro}；第二学士/双学士 {second}。"
        )
    return chunks


def split_gongxuan(text):
    """公选课文档专用切分：一门课一条 + 速查汇总"""
    chunks = []

    pattern = re.compile(r"^\d+\.\s+(.+?)（(.+?)）\s*\n(.*?)(?=^\d+\.\s+|\Z)", re.M | re.S)
    for m in pattern.finditer(text):
        course, category, body = m.groups()
        teachers = re.findall(r"教师[一二三]?：([^\n]+)", body)
        summaries = re.findall(r"总结：([^\n]+)", body)

        if len(teachers) > 1:
            teacher_blocks = re.split(r"\n(?=教师[一二三]?：|\d+\.\d+\s*教师)", body)
            for tb in teacher_blocks:
                tm = re.search(r"教师[一二三]?：([^\n]+)", tb)
                sm = re.search(r"总结：([^\n]+)", tb)
                t = tm.group(1).strip() if tm else ""
                s = sm.group(1).strip() if sm else "原文未写总结"
                if t:
                    chunks.append(f"【公选课】{course}（{category}）教师：{t}；总结：{s}")
        else:
            t = teachers[0].strip() if teachers else "见原文"
            s = summaries[0].strip() if summaries else "原文未写总结"
            chunks.append(f"【公选课】{course}（{category}）教师：{t}；总结：{s}")

    quick = re.search(r"附：按首字母速查.*?\n(.*?)(?=\n合计|\Z)", text, re.S)
    if quick:
        chunks.append("【公选课速查】" + re.sub(r"\s+", " ", quick.group(1)).strip())

    return chunks


def split_by_structure(text, source=""):
    if source == "gongxuan.txt":
        return split_gongxuan(text)

    chunks = []
    chunks.extend(split_minor_table(text))
    chunks.extend(split_credit_table(text))

    sixth_match = re.search(r"六、计算机科学与技术（创新班）专项规则(.*?)七、课程体系", text, re.S)
    if sixth_match:
        sixth = sixth_match.group(1).strip()
        sub_items = re.split(r"\n(?=\s*\d+\.\s)", sixth)
        for item in sub_items:
            item = item.strip()
            if item:
                chunks.append(item)

    text_without_special = text
    if sixth_match:
        text_without_special = text_without_special.replace(sixth_match.group(0), "")

    table_match = re.search(r"二、各专业毕业学分结构一览表(.*?)三、各专业选修课", text_without_special, re.S)
    if table_match:
        text_without_special = text_without_special.replace(table_match.group(0), "")

    minor_match = re.search(r"四、各专业辅修.*?五、各专业集中性实践教学环节要点", text_without_special, re.S)
    if minor_match:
        text_without_special = text_without_special.replace(minor_match.group(0), "")

    sections = re.split(r"\n(?=[一二三四五六七八九十]+、)", text_without_special)
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        items = re.split(r"\n(?=\s*\d+\.\s)", sec)
        for item in items:
            item = item.strip()
            if len(item) < 10:
                continue
            if len(item) > 600:
                sub = re.split(r"\n\s*\n", item)
                chunks.extend([s.strip() for s in sub if s.strip()])
            else:
                chunks.append(item)

    return chunks


def build_vector_store():
    docs = load_txt_files(DATA_DIR)
    all_chunks = []
    for doc in docs:
        for chunk in split_by_structure(doc["text"], doc["source"]):
            all_chunks.append({"source": doc["source"], "text": chunk})

    seen = set()
    deduped = []
    for c in all_chunks:
        key = re.sub(r"\s+", "", c["text"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(c)
    all_chunks = deduped

    print(f"文档数: {len(docs)}，去重后切分片段数: {len(all_chunks)}")
    print("各文件片段数:", Counter(c["source"] for c in all_chunks))

    model = SentenceTransformer(MODEL_NAME)
    texts = [c["text"] for c in all_chunks]
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True).tolist()

    client = chromadb.PersistentClient(path=VECTOR_DIR)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    existing = collection.get()
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    ids = [f"chunk_{i}" for i in range(len(all_chunks))]
    metadatas = [{"source": c["source"]} for c in all_chunks]

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    print(f"向量库构建完成，共 {len(all_chunks)} 条")


if __name__ == "__main__":
    build_vector_store()