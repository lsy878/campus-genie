import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.upload_utils import build_temp_index, retrieve_with_upload

class FakeUpload:
    def __init__(self, name, content):
        self.name = name
        self._content = content.encode("utf-8")
    def read(self):
        return self._content

f = FakeUpload("test_upload.txt", "测试规则：本课程实践学分要求为3学分，必须完成实验报告。")
n = build_temp_index(f)
print("切分片段数:", n)

res = retrieve_with_upload("实践学分要求是多少？", top_k=3)
for i, r in enumerate(res, 1):
    print(f"[{i}] source={r['source']} score={r['score']}")
    print(r["text"][:150])