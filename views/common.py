from datetime import datetime
import os
from pathlib import Path
import re
import uuid
import cv2
import numpy as np
import streamlit as st

from imaging.dicom_reader import read_dicom, apply_windowing

# 기본 영구 저장 디렉터리 (상대 경로 기준)
DEFAULT_IMAGE_ROOT = Path("data/images")


def get_storage_root() -> Path:
    """실행 환경(로컬/JCloud)에 따른 영상 저장 루트 디렉터리 반환"""
    env_root = os.environ.get("PACS_STORAGE_ROOT", "").strip()
    if env_root:
        root = Path(env_root)
    else:
        secret_root = ""
        try:
            secret_root = str(st.secrets.get("PACS_STORAGE_ROOT", "")).strip()
        except Exception:
            secret_root = ""
        root = Path(secret_root) if secret_root else DEFAULT_IMAGE_ROOT

    root.mkdir(parents=True, exist_ok=True)
    return root


# 기존 import 호환용 상수
IMAGE_DIR = get_storage_root()


def _safe_slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", (value or "").strip())
    return cleaned or "UNKNOWN"


def validate_study_id(study_id: str) -> str:
    """검사 ID 허용 문자 검증"""
    clean_id = (study_id or "").strip()
    if not clean_id or not re.fullmatch(r"[A-Za-z0-9_-]+", clean_id):
        raise ValueError("검사 ID는 영문, 숫자, 하이픈(-), 언더바(_)만 사용할 수 있습니다.")
    return clean_id


def get_study_storage_dir(study_id: str, create: bool = True) -> Path:
    """검사별 저장 디렉터리(<storage_root>/<study_id>/) 반환"""
    clean_id = validate_study_id(study_id)
    study_dir = get_storage_root() / clean_id
    if create:
        study_dir.mkdir(parents=True, exist_ok=True)
    return study_dir


def to_storage_posix(path: Path) -> str:
    """Windows/Linux 경로 호환을 위해 POSIX 형식 문자열로 변환"""
    return path.as_posix()


def resolve_storage_path(stored_path: str | None) -> Path:
    """Firestore에 저장된 경로를 현재 실행 환경의 실제 파일 경로로 해석"""
    raw = (stored_path or "").strip().replace("\\", "/")
    if not raw:
        raise FileNotFoundError("저장된 영상 경로가 비어 있습니다.")

    direct = Path(raw)
    if direct.exists():
        return direct

    # 기존 'data/images/<study_id>/...' 형태를 현재 PACS_STORAGE_ROOT 기준으로 재매핑
    marker = "data/images/"
    if marker in raw:
        rel_part = raw.split(marker, 1)[1].lstrip("/")
        remapped = get_storage_root() / rel_part
        if remapped.exists():
            return remapped

    return direct


def cleanup_created_paths(created_files: list[Path], created_dirs: list[Path] | None = None) -> None:
    """이번 작업에서 새로 생성한 파일과 비어 있는 신규 폴더만 안전하게 정리"""
    for file_path in reversed(created_files):
        try:
            if file_path.exists() and file_path.is_file():
                file_path.unlink()
        except OSError:
            pass

    if created_dirs:
        # 깊은 경로(하위 폴더)부터 비어 있는 경우에만 삭제
        for dir_path in sorted(set(created_dirs), key=lambda p: len(p.parts), reverse=True):
            try:
                if dir_path.exists() and dir_path.is_dir() and not any(dir_path.iterdir()):
                    dir_path.rmdir()
            except OSError:
                pass


def save_ai_result_files(
    study_id: str,
    model_name: str,
    mask_image: np.ndarray,
    overlay_image: np.ndarray,
    series_id: str = "default",
) -> dict:
    """#13 AI 분석 분할 마스크 및 Overlay 이미지를 검사/시리즈별 ai 폴더에 고유 파일명으로 저장"""
    study_dir = get_study_storage_dir(study_id, create=True)
    series_slug = _safe_slug(series_id or "default")
    ai_dir = study_dir / "ai" / series_slug
    ai_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:6]
    model_slug = _safe_slug(model_name or "AI")

    mask_path = ai_dir / f"{model_slug}_mask_{ts}_{uid}.png"
    overlay_path = ai_dir / f"{model_slug}_overlay_{ts}_{uid}.png"
    created_files: list[Path] = []

    try:
        ok_mask, mask_buf = cv2.imencode(".png", mask_image)
        if not ok_mask:
            raise ValueError("AI 분할 마스크 PNG 인코딩에 실패했습니다.")
        mask_path.write_bytes(mask_buf.tobytes())
        created_files.append(mask_path)

        ok_overlay, overlay_buf = cv2.imencode(".png", overlay_image)
        if not ok_overlay:
            raise ValueError("AI Overlay 이미지 PNG 인코딩에 실패했습니다.")
        overlay_path.write_bytes(overlay_buf.tobytes())
        created_files.append(overlay_path)
    except Exception:
        cleanup_created_paths(created_files, [ai_dir])
        raise

    return {
        "mask_path": to_storage_posix(mask_path),
        "overlay_path": to_storage_posix(overlay_path),
        "created_files": created_files,
    }

# DICOM 원본 데이터 캐싱
@st.cache_data(max_entries=64, show_spinner=False)
def decode_dicom(raw):
    return read_dicom(raw)

# 영상 파일 읽기 및 디코딩 결과 캐싱
@st.cache_data(max_entries=64, show_spinner=False)
def decode_image(raw, filename, ww=None, wl=None):
    if not raw:
        raise ValueError("영상 파일 데이터가 비어 있거나 손상되었습니다.")

    # DICOM 영상 처리
    if filename.lower().endswith(".dcm"):
        result = decode_dicom(raw)
        image = result["display_image"]

        # Hu 기반 Windowing
        if ww is not None and wl is not None:
            image = apply_windowing(result["hu"],result["valid_mask"],
                                    ww, wl, result["metadata"])
        
        return image, "GRAY", result["metadata"]

    # 일반 이미지 처리
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("유효하지 않거나 손상된 이미지 파일입니다.")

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