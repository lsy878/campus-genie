import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.retriever import retrieve

TEST_CASES = [
    ("创新班毕业需要多少学分？", "148"),
    ("微专业能置换多少学分？", "8 学分"),
    ("通识选修课有什么要求？", "4 学分"),
    ("创新班毕业附加条件有哪些？", "发明专利"),
    ("软件工程专业总学分是多少？", "156"),
    ("网络工程集中实践多少学分？", "39"),
    ("数据科学专业实习第几学期？", "第 6 学期"),
    ("辅修计科要多少学分？", "24.5"),
    ("CCF CSP 多少分可以满足创新班条件？", "150"),
    ("专业选修课跨专业至少多少学分？", "6 学分"),
    ("计创附加条件有哪些？", "发明专利"),
    ("软件总学分多少？", "156"),
    ("网安辅修要多少学分？", "23.5"),
    ("书法鉴赏怎么样？", "书法鉴赏"),
    ("公选课有什么推荐？", "公选课"),
    ("选课什么时候开始？", "教务处"),
    ("重修怎么申请？", "重修"),
    ("综合测评包括哪些？", "德育"),
]


def main():
    hit = 0
    for q, expected in TEST_CASES:
        chunks = retrieve(q, top_k=5)
        joined = "\n".join(c["text"] for c in chunks)
        ok = expected in joined
        if ok:
            hit += 1
        print(f"{'✅' if ok else '❌'} {q} -> 期望包含: {expected}")
        if not ok:
            print("   实际 top5:")
            for c in chunks:
                print("   -", c["text"][:120].replace("\n", " "))
    print(f"\nTop-5 命中率: {hit}/{len(TEST_CASES)} = {hit/len(TEST_CASES)*100:.1f}%")


if __name__ == "__main__":
    main()