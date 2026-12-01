from pathlib import Path
import pydicom
import numpy as np
from pydicom.pixels import apply_modality_lut

folder = Path("data/samples/brain_ct/CQ500-CT-1")
files = sorted(folder.rglob("*.dcm"))

print("DICOM 파일 개수:", len(files))

if files:
    ds = pydicom.dcmread(files[0])

    print("파일명:", files[0].name)
    print("검사 종류:", ds.get("Modality"))
    print("영상 높이:", ds.get("Rows"))
    print("영상 너비:", ds.get("Columns"))
    print("Rescale Slope:", ds.get("RescaleSlope"))
    print("Rescale Intercept", ds.get("RescaleIntercept"))
    print("Window Center:", ds.get("WindowCenter"))
    print("Window Width:", ds.get("WindowWidth"))
    print("Pixel Spacing:", ds.get("PixelSpacing"))
    print("Slice Thickness:", ds.get("SliceThickness"))
    print("Image Position:", ds.get("ImagePositionPatient"))
    print("Image Orientation:", ds.get("ImageOrientationPatient"))

    # 픽셀 데이터 추출
    pixels = ds.pixel_array
    print("픽셀 배열 크기:" ,pixels.shape)
    print("픽셀 데이터 타입:", pixels.dtype)
    print("최소 픽셀값:", pixels.min())
    print("최대 픽셀값:", pixels.max())
    print("평균 픽셀값:", pixels.mean()) 

    # DICOM 식별 정보
    print("환자 ID:", ds.get("PatientID"))
    print("검사 ID:", ds.get("StudyInstanceUID"))
    print("시리즈 UID:", ds.get("SeriesInstanceUID"))
    print("영상 UID:", ds.get("SOPInstanceUID"))
    print("영상 번호:", ds.get("InstanceNumber"))
    print("광도 해석:", ds.get("PhotometricInterpretation"))
    print("픽셀 패딩값:", ds.get("PixelPaddingValue"))
    print("전송 구문 UID:", ds.file_meta.get("TransferSyntaxUID"))

    # HU 변환
    slope = ds.get("RescaleSlope", 1)
    intercept = ds.get("RescaleIntercept", 0)
    hu = pixels.astype("float32") * slope + intercept

    print("HU 배열 크기:", hu.shape)
    print("HU 데이터 타입:.", hu.dtype)
    print("최소 HU:", hu.min())
    print("최대 HU:", hu.max())
    print("평균 HU:", hu.mean())

    # Modality LUT 적용
    hu_lut = apply_modality_lut(pixels, ds)
    print("HU 배열 크기:", hu_lut.shape)
    print("HU 데이터 타입:", hu_lut.dtype)
    print("최소 HU (LUT):", hu_lut.min())
    print("최대 HU (LUT):", hu_lut.max())
    print("평균 HU (LUT):", hu_lut.mean())

    #직접 계산한 HU와 Modality LUT 적용한 결과 비교
    print("HU 변환 결과 일치:", np.allclose(hu, hu_lut))

    # 패딩 영역 제외
    padding_value = ds.get("PixelPaddingValue")
    valid_mask = pixels != padding_value
    valid_hu = hu_lut[valid_mask]

    print("전체 픽셀 개수:", pixels.size)
    print("유효 픽셀 개수:", valid_hu.size)
    print("패딩 픽셀 개수:", pixels.size - valid_hu.size)

    print("최소 HU:", valid_hu.min())
    print("최대 HU:", valid_hu.max())
    print("평균 HU:", valid_hu.mean())
    print("HU 표준편차:", valid_hu.std())

else:
    print("DICOM 파일을 찾을 수 없습니다.")
    