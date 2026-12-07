import numpy as np

# ROI 영역 추출
def extract_roi(image, x, y, width, height):
    h, w = image.shape[:2]
    if (x < 0 or y < 0 or width <= 0 or height <= 0 
        or x + width > w or y + height > h):
        raise ValueError("ROI 영역이 영상 범위를 벗어났습니다.")
    return image[y: y+height, x:x + width]

# ROI 통계 계산
def calculate_roi_status(values):
    if values.size == 0:
        return None
    return {
        "mean": round(float(np.mean(values)), 2),
        "var": round(float(np.var(values)), 2),
        "std": round(float(np.std(values)),2),
        "min": round(float(np.min(values)), 2),
        "max": round(float(np.max(values)),2),
    }

# 원본 HU 기반 ROI 분석
def analyze_hu_roi(hu, valid_mask, x, y, width, height):
    roi_hu = extract_roi(hu, x, y, width, height)
    roi_mask = extract_roi(valid_mask, x, y, width, height)

    # Pixel Padding 제외
    valid_hu = roi_hu[roi_mask]
    return {
        "stats": calculate_roi_status(valid_hu),
        "values": valid_hu,
        "total_pixels": int(roi_hu.size),
        "valid_pixels": int(valid_hu.size),
    }

# Pixel Spacing 기반 ROI 면적 계산
def calculate_roi_area(pixel_count, pixel_spacing):
    try:
        row_spacing, col_spacing = map(float, pixel_spacing)
        if not np.isfinite([row_spacing, col_spacing]).all():
            return None
        if row_spacing <= 0 or col_spacing <= 0:
            return None
        return round(pixel_count * row_spacing * col_spacing, 2)
    except(TypeError, ValueError):
        return None