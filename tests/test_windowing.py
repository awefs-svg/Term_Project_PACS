import numpy as np
from imaging.dicom_reader import apply_windowing

# 테스트용 HU 배열
hu = np.array([
    [-50, 0, 20],
    [40, 60, 80],
    [130, 200, -100]])

# 모든 픽셀을 유효 영역으로 설정
valid_mask = np.ones(hu.shape, dtype=bool)
metadata = {"photometric_interpretation": "MONOCHROME2"}

# Brain Window 적용
image = apply_windowing(hu, valid_mask, 80, 40, metadata)

print("원본 HU:")
print(hu)

print("\nWindowing 결과:")
print(image)

# 예상 결과와 비교
expected = np.array([
    [0, 0, 63],
    [127, 191, 255],
    [255, 255, 0]
], dtype=np.uint8)

assert np.array_equal(image, expected)
print("\nWindowing 테스트 성공")

# Pixel Padding 제외 테스트
padding_mask = valid_mask.copy()
padding_mask[1, 1] = False

padding_image = apply_windowing(hu, padding_mask, 80, 40, metadata)
assert padding_image[1, 1] == 0
print("Pixel Padding 테스트 성공")

# MONOCHROME1 밝기 반전 테스트
mono_metadata = {"photometric_interpretation": "MONOCHROME1"}

mono_image = apply_windowing(hu, padding_mask, 80, 40, mono_metadata)

assert np.array_equal(mono_image[padding_mask], 255 - padding_image[padding_mask])
assert mono_image[1, 1] == 0
print("MONOCHROME1 테스트 성공")

# 원본 HU 유지 확인
assert np.array_equal(hu, np.array([
    [-50, 0, 20],
    [40, 60, 80],
    [130, 200, -100]]))

print("원본 HU 유지 테스트 성공")

# 잘못된 WW 입력 테스트
try:
    apply_windowing(hu, valid_mask, 0, 40, metadata)
except ValueError:
    print("잘못된 WW 입력 테스트 성공")
else:
    raise AssertionError("WW 입력 검증 실패")