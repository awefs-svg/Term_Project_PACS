from pathlib import Path
import numpy as np
from imaging.dicom_reader import read_dicom
import json
import pydicom

# 전체 DICOM 파일 탐색
folder = Path("data/samples/brain_ct")
files = sorted(folder.rglob("*.dcm"))
print("전체 탐색 파일 개수:", len(files))

if not files:
    raise FileNotFoundError("DICOM 파일을 찾을 수 없습니다.")

# 압축 형식별 테스트 대상
target_syntaxes = {
    "1.2.840.10008.1.2.1":"Explicit VR Little Endian",
    "1.2.840.10008.1.2.4.70" : "JPEG Lossless",
    "1.2.840.10008.1.2.4.90" : "JPEG 2000 Lossless"
}

# 압축 형식별 대표 영상 저장
samples = {}

for file in files:
    ds = pydicom.dcmread(file, stop_before_pixels=True)
    syntax = str(ds.file_meta.get("TransferSyntaxUID"))
    # 대표 영상 선택
    if syntax in target_syntaxes and syntax not in samples:
        samples[syntax] = file
    # 모든 압축 형식의 대표 영상을 찾으면 탐색 종료
    if len(samples) == len(target_syntaxes):
        break

#DICOM Reader 검증 함수
def test_dicom(file):
    print("테스트 파일:", file)
    # DICOM 파일을 바이트 형태로 읽기
    raw = file.read_bytes()
    # DICOM 읽기 함수 실행
    result = read_dicom(raw)

    # 반환 데이터 추출
    pixels = result["pixels"]
    hu = result["hu"]
    display_image = result["display_image"]
    valid_mask = result["valid_mask"]

    # 원본 픽셀 확인
    print("배열 크기:", pixels.shape)
    print("데이터 타입:", pixels.dtype)
    print("최소값:", pixels.min())
    print("최대값:", pixels.max())

    # HU 데이터 확인
    print("배열 크기:", hu.shape)
    print("데이터 타입:", hu.dtype)
    print("최소 HU:", hu.min())
    print("최대 HU:", hu.max())
    print("유효 영역 평균 HU:", hu[valid_mask].mean())

    # 화면 출력용 영상 확인
    print("배열 크기:", display_image.shape)
    print("데이터 타입:", display_image.dtype)
    print("최소값:", display_image.min())
    print("최대값:", display_image.max())

    # 패딩 영역 확인
    print("마스크 타입:", valid_mask.dtype)
    print("전체 픽셀 개수:", pixels.size)
    print("유효 픽셀 개수:", np.count_nonzero(valid_mask))
    print("패딩 픽셀 개수:", np.count_nonzero(~valid_mask))
    print("패딩 영역 검은색 유지:",
        np.all(display_image[~valid_mask] == 0))

    # 데이터 독립성 확인
    print("원본과 HU 메모리 공유:", np.shares_memory(pixels,hu))
    print("원본과 출력 영상 메모리 공유:", np.shares_memory(pixels, display_image))
    print("HU와 출력 영상 메모리 공유:", np.shares_memory(hu, display_image))

    # 메타데이터 확인
    metadata = result["metadata"]

    # 실제 파일의 압축 형식과 처리 결과 비교
    ds = pydicom.dcmread(file, stop_before_pixels=True)
    expected_syntax = str(ds.file_meta.TransferSyntaxUID)

    if metadata["transfer_syntax_uid"] != expected_syntax:
        raise ValueError("테스트 대상과 실제 처리 영상의 압축 형식이 다릅니다.")

    print("압축 형식 일치 여부: True")

    for key, value in metadata.items():
        print(f"{key}: {value} ({type(value).__name__})")

    # JSON 변환 테스트
    json_metadata = json.dumps(metadata, ensure_ascii=False, indent=4, allow_nan=False)
    print(json_metadata)

# 압축 형식별 테스트 실행
for syntax, name in target_syntaxes.items():
    print("\n" + "=" * 60)
    print("테스트 형식:", name)
    print("=" * 60)

    if syntax not in samples:
        print("해당 형식의 파일을 찾을 수 없습니다.")
        continue
    try:
        test_dicom(samples[syntax])
        print("\n처리 결과: 실행 성공")
    except Exception as e:
        print("\n처리 결과: 실행 실패")
        print("오류:",e)