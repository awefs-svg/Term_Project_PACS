from pathlib import Path
import pydicom
from pydicom.errors import InvalidDicomError
import numpy as np

# DICOM 파일 경로 탐색
def dicom_paths(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError("유효한 폴더가 아닙니다")
    paths = sorted(path for path in folder.rglob("*")
                   if path.is_file() and path.suffix.lower() == ".dcm")

    if not paths:
        raise ValueError("DICOM 파일이 존재하지 않습니다.")
    return paths

# SeriesInstanceUID를 기준으로 CT 시리즈 분류
def group_series(paths):
    series = {}
    for path in paths:
        try:
            ds = pydicom.dcmread(path, stop_before_pixels = True)
        except InvalidDicomError:
            raise ValueError(f"올바른 DICOM 파일이 아닙니다 :{path}")

        # CT 영상인지 확인
        if getattr(ds, "Modality", None) != "CT":
            raise ValueError(f"CT 영상이 아닙니다: {path}")
        
        # 시리즈 UID 확인
        series_uid = str(getattr(ds, "SeriesInstanceUID",None) or "").strip()
        if not series_uid:
            raise ValueError(f"SeriesInstanceUID가 없습니다: {path}")

        # 동일한 UID를 가진 영상끼리 분류
        if series_uid not in series:
            series[series_uid] = []
        series[series_uid].append(Path(path))

    return series

# CT 시리즈 데이터 일관성 검증
def validate_series(paths):
    if not paths:
        raise ValueError("시리즈에 영상이 없습니다.")
    reference = None
    image_uids = set()

    for path in paths:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        # 필수 메타데이터 확인
        required_tags = ["StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID",
                         "Rows","Columns","PixelSpacing"]
        for tag in required_tags:
            if tag not in ds or ds.get(tag) is None:
                raise ValueError(f"{tag} 정보가 없습니다: {path}")

        # UID 추출
        study_uid = str(ds.StudyInstanceUID).strip()
        series_uid = str(ds.SeriesInstanceUID).strip()
        image_uid = str(ds.SOPInstanceUID).strip()
        frame_uid = str(getattr(ds, "FrameOfReferenceUID", None) or "").strip() or None

        if not study_uid or not series_uid or not image_uid:
            raise ValueError(f"비어 있는 UID입니다: {path}")

        # 중복 영상 확인
        if image_uid in image_uids:
            raise ValueError(f"중복된 DICOM 영상입니다: {path}")
        image_uids.add(image_uid)

        # 영상 크기 및 픽셀 간격 추출
        rows = int(ds.Rows)
        columns = int(ds.Columns)
        spacing = np.asarray(ds.PixelSpacing, dtype=float)

        if rows <= 0 or columns <= 0:
            raise ValueError(f"잘못된 영상 크기입니다: {path}")
        if (spacing.shape != (2,) or not np.all(np.isfinite(spacing)) or np.any(spacing<=0)):
            raise ValueError(f"잘못된 PixelSpacing입니다: {path}")

        # 첫번째 영상 비교 기준으로 설정
        if reference is None:
            reference = {"study_uid" : study_uid, "series_uid":series_uid,
                         "frame_uid": frame_uid ,"rows":rows, "columns":columns, "pixel_spacing":spacing}
        else:
            # 검사 UID 비교
            if study_uid != reference["study_uid"]:
                raise ValueError(f"검사 UID 불일치: {path}")
            # 시리즈 UID 비교
            if series_uid != reference["series_uid"]:
                raise ValueError(f"시리즈 UID 불일치: {path}")
            
            # 영상 크기 비교
            if(rows != reference["rows"] or columns != reference["columns"]):
                raise ValueError(f"영상 크기 불일치: {path}")

            if(frame_uid != reference["frame_uid"]):
                raise ValueError(f"공간 좌표계 UID 불일치: {path}")

            # 픽셀 간격 비교
            if not np.allclose(spacing, reference["pixel_spacing"], rtol=0, atol=1e-5):
                raise ValueError(f"PixelSpacing 불일치: {path}")

    reference["pixel_spacing"] = reference["pixel_spacing"].tolist()
    reference["slice_count"] = len(paths)

    return reference

# DICOM 위치 및 방향 기반 슬라이스 정렬
def sorted_series(paths):
    # 기존 시리즈 데이터 일관성 검증
    validate_series(paths)
    # DICOM 헤더 읽기
    pairs = [(Path(p), pydicom.dcmread(p, stop_before_pixels=True)) for p in paths]

    # 첫번째 영상의 방향 정보 확인
    first = pairs[0][1]
    if "ImageOrientationPatient" not in first:
        raise ValueError("영상 방향 정보가 없습니다.")
    orient = np.asarray(first.ImageOrientationPatient, dtype=float)
    
    # 방향 정보 유효성 검증
    if orient.shape != (6,) or not np.all(np.isfinite(orient)):
        raise ValueError("잘못된 영상 방향 정보입니다.")
    row = orient[:3]
    column = orient[3:]

    # 방향 벡터의 단위 길이 및 직교 여부 검증
    if (not np.isclose(np.linalg.norm(row), 1, rtol=0, atol=1e-4)
        or not np.isclose(np.linalg.norm(column), 1, rtol=0, atol=1e-4)
        or not np.isclose(np.dot(row, column), 0, rtol=0, atol=1e-4)):
        raise ValueError("잘못된 영상 방향 벡터입니다.")
    
    # 외적을 이용한 법선 벡터 계산
    normal = np.cross(orient[:3], orient[3:])
    normal = normal / np.linalg.norm(normal)

    # 각 슬라이스의 위치 및 방향 검증
    for path, ds in pairs:
        if("ImagePositionPatient" not in ds or "ImageOrientationPatient" not in ds):
            raise ValueError(f"영상 위치 또는 방향 정보가 없습니다: {path}")
        position = np.asarray(ds.ImagePositionPatient, dtype=float)
        orientation = np.asarray(ds.ImageOrientationPatient, dtype=float)
        if (position.shape != (3,) or orientation.shape != (6,) 
            or not np.all(np.isfinite(position)) or not np.all(np.isfinite(orientation))):
            raise ValueError(f"잘못된 위치 또는 방향 정보입니다: {path}")

        # 다중 프레임 영상 제외
        if int(getattr(ds, "NumberOfFrames", 1)) != 1:
            raise ValueError(f"다중 프레임 영상은 지원하지 않습니다: {path}")

        # 슬라이스 방향 일치 여부 확인
        if not np.allclose(orientation, orient, rtol=0, atol=1e-4):
            raise ValueError(f"서로 평행하지 않은 슬라이스입니다: {path}")

    # 공간 위치를 기준으로 슬라이스 정렬
    pairs.sort(key=lambda p:float(np.dot(np.asarray(p[1].ImagePositionPatient, dtype=float), normal)))

    # 정렬된 슬라이스의 공간 위치 계산
    positions = np.array([np.dot(np.asarray(ds.ImagePositionPatient, dtype=float), normal) for _, ds in pairs])

    # 중복된 슬라이스 위치 검증
    if len(positions) > 1 and np.any(np.diff(positions) <= 1e-4):
        raise ValueError("중복된 슬라이스 위치입니다.")
    return pairs















































