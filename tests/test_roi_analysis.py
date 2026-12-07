import numpy as np

from imaging.roi_analysis import(extract_roi, calculate_roi_status,
                                 analyze_hu_roi, calculate_roi_area,)

hu = np.array([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90],
])
valid_mask = np.ones(hu.shape, dtype = bool)

# ROI 추출 테스트
roi = extract_roi(hu, 0, 0, 2, 2)

assert np.array_equal(roi, np.array([
    [10, 20],
    [40, 50],
]))

# ROI 통계 테스트
stats = calculate_roi_status(roi)

assert stats["mean"] == 30
assert stats["var"] == 250
assert stats["std"] == 15.81
assert stats["min"] == 10
assert stats["max"] == 50

# Pixel Padding 제외 테스트
valid_mask[0, 0] = False

result = analyze_hu_roi(hu, valid_mask, 0, 0, 2, 2)
assert result["total_pixels"] == 4
assert result["valid_pixels"] == 3
assert result["stats"]["mean"] == 36.67

# 면적 계산 테스트
area = calculate_roi_area(4, [0.5, 0.5])
assert area == 1.0

# Pixel Spacing 예외 처리
assert calculate_roi_area(4, None) is None
assert calculate_roi_area(4, [0, 0.5]) is None

# 유효 픽셀이 없는 ROI
empty_mask = np.zeros(hu.shape, dtype = bool)
assert analyze_hu_roi(hu, empty_mask, 0, 0, 2, 2)["stats"] is None

# 잘못된 ROI 영역
try:
    extract_roi(hu, 0, 0, 10, 10)
except ValueError:
    pass
else:
    raise AssertionError("ROI 범위 검증 실패")

print("ROI:", roi)
print("ROI 통계:", stats)
print("HU 분석:", result["stats"])
print("ROI 면적:", area)
print("ROI Analysis 테스트 완료")
