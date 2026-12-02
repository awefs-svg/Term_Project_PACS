from pathlib import Path
import re
import cv2
import numpy as np
import streamlit as st

from imaging.dicom_reader import read_dicom

# 영구 저장 디렉터리
IMAGE_DIR = Path("data/images")


def _safe_slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", (value or "").strip())
    return cleaned or "UNKNOWN"


def get_study_storage_dir(study_id: str) -> Path:
    """검사별 저장 디렉토리(data/images/<study_id>/) 반환 및 생성"""
    clean_id = (study_id or "").strip()
    if not clean_id or not re.fullmatch(r"[A-Za-z0-9_-]+", clean_id):
        raise ValueError("검사 ID는 영문, 숫자, 하이픈(-), 언더바(_)만 사용할 수 있습니다.")
    study_dir = IMAGE_DIR / clean_id
    study_dir.mkdir(parents=True, exist_ok=True)
    return study_dir


# 영상 파일 읽기 및 디코딩 결과 캐싱
@st.cache_data(max_entries=64, show_spinner=False)
def decode_image(raw, filename):
    # DICOM 영상 처리
    if filename.lower().endswith(".dcm"):
        result = read_dicom(raw)
        return result["display_image"], "GRAY", result["metadata"]

    # 일반 이미지 처리
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("유효하지 않은 이미지 파일입니다.")

    return image, "BGR", None


# DICOM 메타데이터 출력
def show_metadata(metadata):
    if metadata is None:
        return
    st.markdown("**DICOM 영상 정보**")
    st.caption(f"검사 유형:{metadata['modality']}")
    st.caption(f"영상 크기:{metadata['rows']} x {metadata['columns']}")
    st.caption(f"영상 번호:{metadata['instance_number']}")
    st.caption(f"Window Center / Width:{metadata['window_center']} / {metadata['window_width']}")
    st.caption(f"Pixel Spacing (mm):{metadata['pixel_spacing']}")
    st.caption(f"Slice Thickness (mm):{metadata['slice_thickness']}")