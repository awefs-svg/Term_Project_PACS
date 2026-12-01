from pathlib import Path
from collections import Counter
import pydicom

# DICOM 파일 탐색
folder = Path("data/samples/brain_ct")
files = sorted(folder.rglob("*.dcm"))

# 압축 형식별 개수 저장
syntax_counts = Counter()
compressed_count = 0
uncompressed_count = 0
failed_count = 0

# DICOM 압축 형식 조사
for file in files:
    try:
        ds = pydicom.dcmread(file, stop_before_pixels=True)
        syntax = ds.file_meta.get("TransferSyntaxUID")

        if syntax is None:
            raise ValueError("Transfer Syntax UID가 없습니다.")

        syntax_counts[syntax.name] += 1

        if syntax.is_compressed:
            compressed_count += 1
        else:
            uncompressed_count += 1
    except Exception as e:
        failed_count += 1
        print("파일 읽기 실패:", file.name, e)

# 조사 결과 출력
for name, count in syntax_counts.items():
    print(name, ":", count, "개")
print("\n전체 파일 개수:", len(files))
print("비압축 파일 개수:", uncompressed_count)
print("압축 파일 개수:", compressed_count)
print("확인 실패 파일 개수:", failed_count)
