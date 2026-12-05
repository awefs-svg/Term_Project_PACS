import pydicom
import io
import numpy as np
from pydicom.pixels import apply_modality_lut
from pydicom.multival import MultiValue
from pydicom.errors import InvalidDicomError
from pydicom.pixels import get_decoder

def convert_metadata_value(value):
    if value is None:
        return None
    if isinstance(value, (MultiValue, list, tuple)):
        return [convert_metadata_value(v) for v in value]
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)

    return str(value)

# 메타데이터 추출 코드
def extract_metadata(ds):
    metadata = {
        "patient_id" : ds.get("PatientID"),
        "study_uid" : ds.get("StudyInstanceUID"),
        "series_uid" : ds.get("SeriesInstanceUID"),
        "image_uid" : ds.get("SOPInstanceUID"),
        "instance_number": ds.get("InstanceNumber"),
        "modality": ds.get("Modality"),
        "rows": ds.get("Rows"),
        "columns": ds.get("Columns"),
        "rescale_slope": ds.get("RescaleSlope"),
        "rescale_intercept": ds.get("RescaleIntercept"),
        "window_center": ds.get("WindowCenter"),
        "window_width": ds.get("WindowWidth"),
        "pixel_spacing": ds.get("PixelSpacing"),
        "slice_thickness": ds.get("SliceThickness"),
        "image_position": ds.get("ImagePositionPatient"),
        "image_orientation": ds.get("ImageOrientationPatient"),
        "photometric_interpretation": ds.get("PhotometricInterpretation"),
        "pixel_padding_value": ds.get("PixelPaddingValue"),
        "pixel_padding_range_limit": ds.get("PixelPaddingRangeLimit"),
        "transfer_syntax_uid": ds.file_meta.get("TransferSyntaxUID")
    }
    return {
        key: convert_metadata_value(value)
        for key, value in metadata.items()
    }

# HU 기반 Windowing
def apply_windowing(hu, valid_mask, ww, wl, meatadata):
    if ww <= 0:
        raise ValueError("window width는 0보다 커야합니다.")
    #windowing 범위 계산
    window_min = wl - (ww / 2)
    window_max = wl + (ww / 2)

    # 화면 출력용 영상 생성
    display_image = np.zeros(hu.shape, dtype=np.uint8)
    # 유효한 HU 추출
    valid_hu = hu[valid_mask]
    # wndowing 범위를 벗어나는 값 제한
    clipped = np.clip(valid_hu, window_min, window_max)
    # 0~255 밝기 변환
    normalized = 255 * ((clipped - window_min) / ww)
    display_image[valid_mask] = normalized.astype(np.uint8)

    # MONOCHROME1 영상의 밝기 반전
    if meatadata.get("photometric_interpretation") == "MONOCHROME1":
        display_image[valid_mask] = 255 - display_image[valid_mask]
    return display_image

# DICOM 처리 코드
def read_dicom(raw):
    # 입력 데이터 확인
    if not raw:
        raise ValueError("DICOM 파일 데이터가 비어있습니다.")

    # DICOM 파일 읽기
    try:
        ds=pydicom.dcmread(io.BytesIO(raw))
    except InvalidDicomError as e:
        raise ValueError("올바른 DICOM 파일이 아닙니다.") from e

    # Transfer Syntax UID 확인
    syntax = ds.file_meta.get("TransferSyntaxUID")
    if syntax is None:
        raise ValueError("Transfer Syntax UID가 존재하지 않습니다.")
    
    # 지원 가능한 디코더 확인
    try:
        decoder = get_decoder(syntax)
    except NotImplementedError as e:
        raise ValueError(f"지원하지 않는 DICOM 인코딩 형식입니다.:{syntax}") from e

    # 디코딩 라이브러리 사용 가능 여부 확인
    if not decoder.is_available:
        raise ValueError(f"DICOM 디코딩에 필요한 라이브러리가 없습니다:{syntax}")

    # 단일 프레임 흑백 CT 영상 확인
    if (ds.get("Modality")!="CT" or int(ds.get("NumberOfFrames", 1)) !=1 or ds.get("SamplesPerPixel") != 1
        or ds.get("PhotometricInterpretation") not in ("MONOCHROME1","MONOCHROME2")):
        raise ValueError("현재는 단일 프레임 흑백 DICOM만 지원")

    # 픽셀 데이터 존재 여부 확인
    if "PixelData" not in ds or not ds.PixelData:
        raise ValueError("DICOM 픽셀 데이터가 존재하지 않습니다.")

    # 원본 픽셀 추출 및 디코딩
    try:
        pixels = ds.pixel_array
    except Exception as e:
        raise ValueError(f"DICOM 픽셀 데이터를 처리할 수 없습니다: {e}") from e

    # 픽셀 배열 차원 확인
    if pixels.ndim != 2:
        raise ValueError("2차원 흑백 CT 영상만 지원합니다.")
    
    # HU 변환 정보 확인
    if "ModalityLUTSequence" not in ds:
        if "RescaleSlope" not in ds or "RescaleIntercept" not in ds:
            raise ValueError("HU 변환 정보가 존재하지 않습니다.")

    # HU 변환
    hu = apply_modality_lut(pixels, ds)

    # 패딩 영역 확인
    padding_value = ds.get("PixelPaddingValue")
    padding_limit = ds.get("PixelPaddingRangeLimit")

    if padding_value is None:
        valid_mask = np.ones(pixels.shape, dtype = bool)
    elif padding_limit is not None:
        lower = min(padding_value, padding_limit)
        upper = max(padding_value, padding_limit)
        valid_mask = (pixels < lower) | (pixels > upper)
    else:
        valid_mask = pixels != padding_value

    # 유효 픽셀 존재 여부 확인
    if not np.any(valid_mask):
        raise ValueError("유효한 픽셀 데이터가 존재하지 않습니다.")

    # 화면 출력용 영상 생성
    valid_hu = hu[valid_mask]

    # 화면 출력용으로 0~255 변환
    min_value = valid_hu.min()
    max_value = valid_hu.max()

    display_image = np.zeros(pixels.shape, dtype=np.uint8)

    if max_value > min_value:
        normalized = (valid_hu - min_value) / (max_value - min_value) * 255
        display_image[valid_mask] = normalized.astype(np.uint8)

    # MONOCHROME1 영상의 밝기 반전
    if ds.get("PhotometricInterpretation") == "MONOCHROME1":
        display_image[valid_mask] = 255 - display_image[valid_mask]

    # DICOM 메타데이터 추출
    metadata = extract_metadata(ds)

    # 결과 반환
    return {
        "pixels": pixels, "hu": hu , "display_image":display_image, "valid_mask": valid_mask, "metadata": metadata
    }
