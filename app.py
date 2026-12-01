from datetime import date, datetime
import hashlib
from pathlib import Path
import re
import uuid
import cv2
import numpy as np
import streamlit as st
from imaging.dicom_reader import read_dicom
from tempfile import TemporaryDirectory
from imaging.dicom_series import group_series, sorted_series
from imaging.interactive_viewer import show_interactive_viewer

from backend.auth import login_with_email
from backend.firestore_db import (
    assign_case_reviewer,
    create_case,
    get_db,
    get_case_reviews,
    get_cases,
    filter_cases,
    get_processing_history,
    record_processed_image,
    record_processing_history,
    update_case_review,
)

st.set_page_config(page_title="PACS", layout="wide")

def _safe_slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", (value or "").strip())
    return cleaned or "UNKNOWN"


def get_study_storage_dir(study_id: str) -> Path:
    """검사별 저장 디렉토리(data/images/<study_id>/) 반환 및 생성"""
    study_dir = IMAGE_DIR / _safe_slug(study_id)
    study_dir.mkdir(parents=True, exist_ok=True)
    return study_dir

# 다중 DICOM 영상 분류 및 저장 
def save_dicom_series(files, study_dir):
    series_info = []
    with TemporaryDirectory() as temp_dir:
        paths = []

        # 업로드한 영상을 임시 폴더에 저장
        for i, file in enumerate(files):
            path = Path(temp_dir) / f"{i:04d}.dcm"
            path.write_bytes(file.getvalue())
            paths.append(path)

        # CT 시리즈 분류 및 정렬
        grouped = group_series(paths)
        ordered_series = [(uid, sorted_series(series_paths)) for uid, series_paths in grouped.items()]

        # 동일한 검사에 속하는 영상인지 확인
        study_uids = {str(ds.StudyInstanceUID) for _, pairs in ordered_series for _, ds in pairs}

        if len(study_uids) != 1:
            raise ValueError("서로 다른 검사의 영상이 포함되어 있습니다.")

        # 시리즈별 영상 저장
        for series_number, (uid, pairs) in enumerate(ordered_series, start=1):
            series_dir = study_dir / "series" / str(series_number)
            series_dir.mkdir(parents=True, exist_ok=True)
            slice_paths = []
            for slice_number, (path, ds) in enumerate(pairs, start =1):
                save_path = series_dir / f"{slice_number:04d}.dcm"
                save_path.write_bytes(path.read_bytes())
                slice_paths.append(save_path.as_posix())
            series_info.append({"series_uid": uid, "slice_count":len(slice_paths), "slice_paths":slice_paths,})
        return series_info

def save_processed_image(study_id: str, algo: str, bgr: np.ndarray) -> str:
    """영상처리 결과를 검사별 processed 폴더에 PNG로 저장하고 경로 반환"""
    out_dir = get_study_storage_dir(study_id) / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"{_safe_slug(algo)}_{ts}_{uuid.uuid4().hex[:6]}.png"
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("처리 결과 PNG 인코딩에 실패했습니다.")
    out_path.write_bytes(buf.tobytes())
    return out_path.as_posix()


def extract_dicom_uid(metadata: dict | None, raw_bytes: bytes, filename: str) -> str:
    """DICOM 메타데이터에서 UID를 추출하거나 파일 기반 fallback UID 생성"""
    if isinstance(metadata, dict):
        for key in ("sop_instance_uid", "SOPInstanceUID", "study_instance_uid", "StudyInstanceUID"):
            val = metadata.get(key)
            if val:
                return str(val)
    digest = hashlib.sha1(raw_bytes).hexdigest()[:12]
    prefix = "DCM" if filename.lower().endswith(".dcm") else "IMG"
    return f"{prefix}-{digest}"


def extract_slice_number(metadata: dict | None) -> str:
    """DICOM instance_number 등 슬라이스 정보 반환"""
    if isinstance(metadata, dict):
        inst = metadata.get("instance_number")
        if inst is not None and str(inst).strip() != "":
            return str(inst)
    return "N/A"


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

# CT 시리즈 선택 및 슬라이스 탐색
def select_ct_slice(image_data, viewer_key):
    series = image_data.get("series") or []
    # 일반 이미지 및 기존 단일 영상
    if not series:
        return image_data
    # 검사별 위젯 구분
    case_id = image_data["case_id"]
    key = f"{viewer_key}_{case_id}"

    # CT 시리즈 선택
    series_index = st.selectbox("CT 시리즈 선택",range(len(series)),
                                format_func=lambda i: (f"series{i+1}" f"({series[i]['slice_count']}장)"),
                                key = f"{key}_series",)
    slice_paths = series[series_index]["slice_paths"]
    if not slice_paths:
        raise ValueError("선택한 시리즈에 영상이 없습니다.")

    # 슬라이스 선택
    if len(slice_paths) > 1:
        index = st.slider("슬라이스 선택", 1, len(slice_paths), 1, key=f"{key}_slice_{series_index}",) -1
    else:
        index = 0

    # 선택한 DICOM 영상 경로
    path = Path(slice_paths[index])
    selected_path = path.as_posix()

    # 동일한 영상이면 기존 데이터 재사용
    if image_data.get("selected_path") == selected_path:
        return image_data

    # 새로운 영상 파일 읽기
    raw = path.read_bytes()
    return {**image_data, "raw": raw, "filename": path.name, "selected_path":selected_path,}

# 활성 뷰어 변경
def select_viewer(viewer_key):
    st.session_state.active_viewer = viewer_key

# 영상처리 알고리즘 적용
def apply_image_algorithm(bgr: np.ndarray, algo: str, params: dict) -> np.ndarray:
    if algo == "CLAHE":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        grid = int(params["tile_grid"])

        clahe = cv2.createCLAHE(
            clipLimit=float(params["clip_limit"]),
            tileGridSize=(grid, grid),
        )
        enhanced = clahe.apply(gray)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    if algo == "Gaussian":
        k = int(params["ksize"])
        if k % 2 == 0:
            k += 1
        sigma = float(params["sigma"])
        return cv2.GaussianBlur(bgr, (k, k), sigmaX=sigma)
    if algo == "Canny":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(
            gray,
            threshold1=int(params["th1"]),
            threshold2=int(params["th2"]),
        )
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return bgr.copy()


# 영상처리를 위한 BGR 영상 변환
def to_bgr(image, channels):
    if channels == "GRAY":
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image.copy()


# 영구 저장 디렉토리 생성
IMAGE_DIR = Path("data/images")
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

# 세션 상태 초기화
if "user" not in st.session_state:
    st.session_state.user = None
if "current_image" not in st.session_state:
    st.session_state.current_image = None
if "previous_image" not in st.session_state:
    st.session_state.previous_image = None
if "selected_case" not in st.session_state:
    st.session_state.selected_case = None
if "replay_state" not in st.session_state:
    st.session_state.replay_state = None

# 활성 뷰어 및 영상 조작 상태
if "active_viewer" not in st.session_state:
    st.session_state.active_viewer = "current"
if "current_zoom" not in st.session_state:
    st.session_state.current_zoom = 1.0
if "previous_zoom" not in st.session_state:
    st.session_state.previous_zoom = 1.0
if "viewer_mode" not in st.session_state:
    st.session_state.viewer_mode = "none"

# ==========================================
# 0. 로그인 화면 (Firebase Authentication)
# ==========================================
if st.session_state.user is None:
    st.title("PACS 로그인")
    st.caption("교육용 의료영상 관리 및 영상처리 시스템 (모의 케이스 전용)")

    with st.form("login_form"):
        email = st.text_input("이메일", placeholder="uploader@test.com 또는 reviewer@test.com")
        password = st.text_input("비밀번호", type="password")
        submitted = st.form_submit_button("로그인")

        if submitted:
            try:
                st.session_state.user = login_with_email(email, password)
                st.success("로그인 성공!")
                st.rerun()
            except Exception as e:
                st.error(str(e))
    st.stop()

# ==========================================
# 로그인 이후 메인 PACS 화면
# ==========================================
user = st.session_state.user

header_col1, header_col2 = st.columns([4, 1])
with header_col1:
    st.title("PACS")
    st.caption("교육용 의료영상 관리 및 영상처리 시스템")
with header_col2:
    st.write(f"👤 **{user['email']}**")
    st.caption(f"역할: `{user['role']}`")
    if st.button("로그아웃"):
        st.session_state.user = None
        st.session_state.selected_case = None
        st.session_state.replay_state = None

        # 영상 및 조작 상태 초기화
        st.session_state.current_image = None
        st.session_state.previous_image = None
        st.session_state.current_zoom = 1.0
        st.session_state.previous_zoom = 1.0
        st.session_state.active_viewer = "current"
        st.session_state.viewer_mode = "none"
        st.rerun()

# 상단 : 영상 조회 도구
st.subheader("영상 조회")
toolbar1, toolbar2 = st.columns([3, 1])
with toolbar1:
    if st.session_state.selected_case:
        c = st.session_state.selected_case
        pat_id = c.get("patient_id", "PAT-UNKNOWN")
        st_id = c.get("study_id", c["case_id"])
        st_dir = c.get("storage_dir", f"data/images/{st_id}")
        st.caption(
            f"선택된 검사: **{pat_id}** / **{st_id}** ({c['exam_type']}) | "
            f"상태: **{c['status']}** | 저장 경로: `{st_dir}`"
        )
    else:
        st.caption("워크리스트에서 검사를 선택하거나 영상을 열어 비교하세요.")
with toolbar2:
    if st.button("전체 영상 닫기"):
        st.session_state.current_image = None
        st.session_state.previous_image = None
        st.session_state.selected_case = None
        st.session_state.replay_state = None

        # 영상 조작 상태 초기화
        st.session_state.current_zoom = 1.0
        st.session_state.previous_zoom = 1.0
        st.session_state.active_viewer = "current"
        st.session_state.viewer_mode = "none"
        st.rerun()

# 공통 영상 조작 도구
active = st.session_state.active_viewer
zoom_key = f"{active}_zoom"
has_image = st.session_state[f"{active}_image"] is not None

tool1, tool2, tool3, tool4, tool5, tool6 = st.columns(6)

with tool1:
    if st.button("확대", icon=":material/zoom_in:",  
                 use_container_width=True, disabled=not has_image):
        st.session_state[zoom_key] = min(3.0, round(st.session_state[zoom_key] + 0.1, 2))

with tool2:
    if st.button("축소", icon=":material/zoom_out:",
                 use_container_width=True, disabled=not has_image):
        st.session_state[zoom_key] = max(0.5, round(st.session_state[zoom_key] - 0.1, 2))

with tool3:
    if st.button("이동", icon=":material/pan_tool:", 
              use_container_width=True, disabled=not has_image,
              type="primary" if st.session_state.viewer_mode == "pan" else "secondary",):
        if st.session_state.viewer_mode == "pan":
            st.session_state.viewer_mode = "none"
        else:
            st.session_state.viewer_mode = "pan"
        st.rerun()

with tool4:
    st.button("W/L", icon=":material/brightness_6:", use_container_width=True, disabled=True)

with tool5:
    st.button("ROI", icon=":material/crop_free:", use_container_width=True, disabled=True)

with tool6:
    if st.button("초기화", icon=":material/restart_alt:", 
                 use_container_width=True, disabled= not has_image,):
        st.session_state[zoom_key] = 1.0
        st.session_state.viewer_mode = "none"
        st.rerun()

st.divider()

# 현재 영상 디코딩 결과 초기화
current_decoded = None

# 활성 뷰어 테두리 스타일
active = st.session_state.active_viewer
st.markdown(
    f"""
    <style>
    .st-key-current_viewer,.st-key-previous_viewer{{
        border: 1px solid #808080;
        border-radius: 8px;
        padding :8px;
    }}
    .st-key-{active}_viewer{{
        border: 2px solid #4A90E2;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# 왼쪽과 오른쪽 화면 구분
viewer, worklist = st.columns([1, 1])

# 왼쪽 : 영상 조회 화면
with viewer:
    st.subheader("영상 뷰어")
    current, previous = st.columns(2)

    # 현재 영상 뷰어
    with current:
        with st.container(key="current_viewer"):
            st.button("현재 영상", key = "select_current_viewer", on_click=select_viewer, args=("current",),
                      type="primary" if st.session_state.active_viewer == "current" else "secondary", use_container_width=True)

            if st.session_state.current_image is None:
                st.info("영상 없음")
            else:
                try:
                    st.session_state.current_image = select_ct_slice(
                        st.session_state.current_image, "current",)
                    current_decoded = decode_image(
                                        st.session_state.current_image["raw"],
                                        st.session_state.current_image["filename"],)

                    image, channels, metadata = current_decoded
                
                    # 현재 영상 확대 및 축소 및 이동
                    scale = st.session_state.current_zoom
                    st.caption(f"확대 배율: {scale:.2f}x")
                    
                    show_interactive_viewer(image=image, scale=scale,
                                            pan_enabled=(st.session_state.viewer_mode == "pan"
                                            and st.session_state.active_viewer =="current"),)

                    show_metadata(metadata)
                except Exception as e:
                    st.error(f"영상 표시 오류: {e}")
                if st.button("현재 영상 닫기"):
                    st.session_state.current_image = None
                    st.session_state.current_zoom = 1.0
                    st.session_state.selected_case = None
                    st.session_state.replay_state = None

                    if st.session_state.active_viewer == "current":
                        st.session_state.viewer_mode = "none"
                    st.rerun()
    # 과거 영상 뷰어
    with previous:
        with st.container(key="previous_viewer"):
            st.button("과거 영상", key = "select_previous_viewer", on_click=select_viewer, args=("previous",),
                      type="primary" if st.session_state.active_viewer == "previous" else "secondary", use_container_width=True)

            if st.session_state.previous_image is None:
                st.info("영상 없음")
            else:
                try:
                    st.session_state.previous_image = select_ct_slice(
                    st.session_state.previous_image, "previous",)
                    previous_decoded = decode_image(
                        st.session_state.previous_image["raw"],
                        st.session_state.previous_image["filename"],)
                    image, channels, metadata = previous_decoded

                    # 과거 영상 확대 및 축소
                    scale = st.session_state.previous_zoom
                    st.caption(f"확대 배율: {scale:.2f}x")
                    show_interactive_viewer(image=image, scale=scale,
                                            pan_enabled=(st.session_state.viewer_mode == "pan"
                                            and st.session_state.active_viewer =="previous"),)
                    show_metadata(metadata)
                except Exception as e:
                    st.error(f"영상 표시 오류: {e}")
                if st.button("과거 영상 닫기"):
                    st.session_state.previous_image = None
                    st.session_state.previous_zoom = 1.0

                    if st.session_state.active_viewer == "previous":
                        st.session_state.viewer_mode = "none" 
                    st.rerun()

# 오른쪽 : 환자 및 검사 워크리스트 (Firestore 연동)
with worklist:
    st.subheader("환자 및 검사 워크리스트")

    try:
        all_cases = get_cases(keyword="", status_filter="전체", patient_filter="전체")
    except Exception as e:
        st.error(f"Firestore 조회 오류: {e}")
        all_cases = []

    patient_ids = sorted(
        {c.get("patient_id", "PAT-UNKNOWN") for c in all_cases if c.get("patient_id")}
    )
    patient_options = ["전체"] + patient_ids

    # 1) 환자 선택, 키워드 검색 및 상태 필터
    f_col1, f_col2 = st.columns([1.2, 1])
    with f_col1:
        selected_patient = st.selectbox("환자 선택 (환자별 검사 조회)", patient_options)
    with f_col2:
        status_filter = st.selectbox("상태 필터", ["전체", "접수", "검토 중", "완료"])

    search = st.text_input(
        "환자 ID / 검사 ID / 검사 정보 검색",
        placeholder="예: PAT-001, STUDY-2026-001, Brain CT",
    )

    try:
        cases = filter_cases( all_cases, keyword=search, 
            status_filter=status_filter, patient_filter=selected_patient, )
    except Exception as e:
        st.error(f"Firestore 필터 조회 오류: {e}")
        cases = []

    if selected_patient != "전체":
        st.caption(f"선택한 환자 **{selected_patient}**의 검사 목록 ({len(cases)}건)")

    if not cases:
        st.info("조건에 맞는 환자/검사 데이터가 없습니다.")
    else:
        for idx, case in enumerate(cases):
            cid = case.get("case_id", f"CASE-{idx}")
            pid = case.get("patient_id", "PAT-UNKNOWN")
            sid = case.get("study_id", cid)
            reg_date = case.get("registered_date", str(case.get("created_at", ""))[:10])
            st_dir = case.get("storage_dir", f"data/images/{sid}")
            proc_list = case.get("processed_images") or []
            assigned_rev = case.get("assigned_reviewer") or "미배정"

            with st.container(border=True):
                c1, c2, c3 = st.columns([2.2, 1, 1])
                c1.write(
                    f"**환자 {pid}** · **검사 {sid}** | {case['exam_type']} (`{case['status']}`)\n"
                    f"등록일: `{reg_date}` · 담당자: `{assigned_rev}` · 저장폴더: `{st_dir}` · 처리결과: `{len(proc_list)}건`"
                )
                if c2.button("현재 영상 열기", key=f"cur_{cid}_{idx}"):
                    img_path = Path(case["image_path"])
                    if img_path.exists():
                        st.session_state.current_image = {
                            "raw": img_path.read_bytes(),
                            "filename": img_path.name,
                            "case_id": cid,
                            "series":case.get("series") or [],
                        }
                        st.session_state.selected_case = case
                        st.session_state.replay_state = None
                        st.session_state.current_zoom = 1.0
                        st.rerun()
                    else:
                        st.error("원본 이미지 파일을 찾을 수 없습니다.")
                if c3.button("과거 영상 열기", key=f"prev_{cid}_{idx}"):
                    img_path = Path(case["image_path"])
                    if img_path.exists():
                        st.session_state.previous_image = {
                            "raw": img_path.read_bytes(),
                            "filename": img_path.name,
                            "case_id": cid,
                            "series":case.get("series") or [],
                        }
                        st.session_state.previous_zoom = 1.0
                        st.rerun()
                    else:
                        st.error("원본 이미지 파일을 찾을 수 없습니다.")

                if proc_list:
                    with st.expander(f"저장된 처리 결과 보기 ({len(proc_list)}건)", expanded=False):
                        for p_idx, p_item in enumerate(reversed(proc_list)):
                            p_path = Path(p_item.get("path", ""))
                            p_algo = p_item.get("algo", "RESULT")
                            p_saved_at = p_item.get("saved_at", "")
                            pc1, pc2 = st.columns([2.5, 1])
                            pc1.caption(f"`{p_algo}` · `{p_saved_at}` · `{p_path.as_posix()}`")
                            if p_path.exists() and pc2.button(
                                "뷰어 열기", key=f"open_proc_{cid}_{idx}_{p_idx}"
                            ):
                                st.session_state.current_image = {
                                    "raw": p_path.read_bytes(),
                                    "filename": p_path.name,
                                }
                                st.session_state.selected_case = case
                                st.session_state.current_zoom = 1.0
                                st.rerun()

    st.divider()

    # 2) 신규 환자/검사 및 영상 등록 (등록 담당자 전용)
    with st.expander(
        "➕ 신규 환자 및 검사 등록 (등록 담당자 전용)",
        expanded=(user["role"] == "등록 담당자"),
    ):
        r_col1, r_col2 = st.columns(2)
        with r_col1:
            new_patient_id = st.text_input("모의 환자 ID", placeholder="예: PAT-001")
        with r_col2:
            new_study_id = st.text_input("검사 ID", placeholder="예: STUDY-2026-001")

        d_col1, d_col2 = st.columns(2)
        with d_col1:
            new_exam_type = st.text_input("검사 구분", placeholder="예: Brain CT (모의)")
        with d_col2:
            new_reg_date = st.date_input("등록일", value=date.today())

        files = st.file_uploader("영상 업로드", type=["png", "jpg", "jpeg", "dcm"], accept_multiple_files=True,)

        if files:
            # 업로드 파일 종류 확인
            is_dicom = all(file.name.lower().endswith(".dcm") for file in files)

            if not is_dicom and len(files) != 1:
                st.warning("일반 이미지는 한 장씩 등록하세요.")
            else:
                st.caption(f"선택한 영상: {len(files)}장")
                # 대표 영상 미리보기
                try:
                    image, channels, metadata = decode_image(files[0].getvalue(), files[0].name)
                    if channels == "GRAY":
                        st.image(image, width=160)
                    else:
                        st.image(image, channels="BGR", width=160)
                    if st.button("환자/검사 및 영상 DB 저장"):
                        clean_patient = new_patient_id.strip() or "PAT-UNKNOWN"
                        clean_study = new_study_id.strip()
                        clean_exam = new_exam_type.strip()
                        reg_date_str = new_reg_date.strftime("%Y-%m-%d")
                    
                        if not clean_study or not clean_exam:
                            raise ValueError("검사 ID와 검사 구분을 모두 입력하세요.")
                        
                        if user["role"] != "등록 담당자":
                            raise PermissionError("등록 권한이 없습니다.")
                        if get_db().collection("cases").document(clean_study).get().exists:
                            raise ValueError("이미 존재하는 검사 ID 입니다.")
                        study_dir = get_study_storage_dir(clean_study)
                        series_info = []

                        # DICOM 시리즈 저장
                        if is_dicom:
                            series_info = save_dicom_series(files, study_dir)
                            image_path = series_info[0]["slice_paths"][0]

                        # 일반 이미지 저장
                        else:
                            file = files[0]
                            save_path = study_dir / Path(file.name).name
                            save_path.write_bytes(file.getvalue())
                            image_path = save_path.as_posix()
                        # Firestore 검사 정보 저장
                        create_case( case_id=clean_study, exam_type=clean_exam, image_path=image_path, user=user,
                                    patient_id=clean_patient, registered_date=reg_date_str,
                                    storage_dir=study_dir.as_posix(), series=series_info)
                        st.success("환자 및 검사 영상 등록 완료")
                        st.rerun()

                except Exception as e:
                    st.error(str(e))

# 하단 : 영상처리 및 검토
st.divider()
processing, review = st.columns([1.3, 1])

with processing:
    st.subheader("영상처리 및 ROI 분석")

    if st.session_state.current_image is None:
        st.info("워크리스트에서 현재 영상을 불러오면 영상처리 및 ROI 분석을 사용할 수 있습니다.")
    else:
        try:
            cur_raw = st.session_state.current_image["raw"]
            cur_filename = st.session_state.current_image["filename"]
            # 현재 영상의 디코딩 결과 재사용
            if current_decoded is None:
                raise ValueError("현재 영상 디코딩 결과가 없습니다.")

            image, channels, metadata = current_decoded

            cur_bgr = to_bgr(image, channels)
            dicom_uid = extract_dicom_uid(metadata, cur_raw, cur_filename)
            slice_no = extract_slice_number(metadata)
        except Exception as e:
            cur_bgr = None
            dicom_uid = "N/A"
            slice_no = "N/A"
            st.error(f"현재 영상 읽기 오류: {e}")

        if cur_bgr is not None:
            h, w = cur_bgr.shape[:2]
            replay = st.session_state.replay_state

            algo_options = ["CLAHE", "Gaussian", "Canny"]
            default_algo_idx = (
                algo_options.index(replay["algo"])
                if replay and replay.get("algo") in algo_options
                else 0
            )
            algo = st.selectbox("영상처리 알고리즘", algo_options, index=default_algo_idx)
            params = {}
            r_params = replay.get("params", {}) if replay and replay.get("algo") == algo else {}

            if algo == "CLAHE":
                p1, p2 = st.columns(2)
                params["clip_limit"] = p1.slider(
                    "Clip Limit",
                    0.5,
                    8.0,
                    float(r_params.get("clip_limit", 2.0)),
                    0.1,
                )
                params["tile_grid"] = p2.slider(
                    "Tile Grid Size",
                    2,
                    16,
                    int(r_params.get("tile_grid", 8)),
                    2,
                )

            elif algo == "Gaussian":
                p1, p2 = st.columns(2)
                params["ksize"] = p1.slider(
                    "커널 크기(홀수)",
                    1,
                    21,
                    int(r_params.get("ksize", 5)),
                    2,
                )
                params["sigma"] = p2.slider(
                    "Sigma",
                    0.1,
                    10.0,
                    float(r_params.get("sigma", 1.0)),
                    0.1,
                )

            elif algo == "Canny":
                p1, p2 = st.columns(2)
                params["th1"] = p1.slider(
                    "임계값 1 (Low)",
                    0,
                    255,
                    int(r_params.get("th1", 50)),
                    5,
                )
                params["th2"] = p2.slider(
                    "임계값 2 (High)",
                    0,
                    255,
                    int(r_params.get("th2", 150)),
                    5,
                )
            processed_bgr = apply_image_algorithm(cur_bgr, algo, params)
            
            img_col1, img_col2 = st.columns(2)
            with img_col1:
                st.caption("원본 현재 영상")
                st.image(cur_bgr, channels="BGR")
            with img_col2:
                st.caption(f"처리 결과 ({algo})")
                st.image(processed_bgr, channels="BGR")

            st.markdown("**ROI(관심 영역) 설정 및 히스토그램**")
            roi_target_options = ["처리 결과", "원본 현재 영상"]
            default_roi_target_idx = (
                roi_target_options.index(replay["roi_target"])
                if replay and replay.get("roi_target") in roi_target_options
                else 0
            )
            roi_target = st.radio(
                "ROI 분석 기준 영상",
                roi_target_options,
                index=default_roi_target_idx,
                horizontal=True,
            )
            roi_base_bgr = processed_bgr if roi_target == "처리 결과" else cur_bgr

            r_roi = replay.get("roi", {}) if replay else {}
            def_rx = min(max(0, int(r_roi.get("x", w // 4))), w - 1)
            def_ry = min(max(0, int(r_roi.get("y", h // 4))), h - 1)
            def_rw = min(max(1, int(r_roi.get("width", max(1, w // 2)))), w - def_rx)
            def_rh = min(max(1, int(r_roi.get("height", max(1, h // 2)))), h - def_ry)

            roi_c1, roi_c2, roi_c3, roi_c4 = st.columns(4)
            rx = int(roi_c1.number_input("ROI X", min_value=0, max_value=w - 1, value=def_rx))
            ry = int(roi_c2.number_input("ROI Y", min_value=0, max_value=h - 1, value=def_ry))
            rw = int(
                roi_c3.number_input(
                    "ROI 너비",
                    min_value=1,
                    max_value=w - rx,
                    value=min(def_rw, w - rx),
                )
            )
            rh = int(
                roi_c4.number_input(
                    "ROI 높이",
                    min_value=1,
                    max_value=h - ry,
                    value=min(def_rh, h - ry),
                )
            )

            roi_vis = roi_base_bgr.copy()
            cv2.rectangle(roi_vis, (rx, ry), (rx + rw - 1, ry + rh - 1), (0, 255, 255), 2)
            roi_gray = cv2.cvtColor(roi_base_bgr[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2GRAY)

            roi_stats = {
                "mean": round(float(np.mean(roi_gray)), 2),
                "std": round(float(np.std(roi_gray)), 2),
                "min": int(np.min(roi_gray)),
                "max": int(np.max(roi_gray)),
            }

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("평균 밝기", f"{roi_stats['mean']:.1f}")
            m2.metric("표준 편차", f"{roi_stats['std']:.1f}")
            m3.metric("최솟값", f"{roi_stats['min']}")
            m4.metric("최댓값", f"{roi_stats['max']}")

            roi_view_col, hist_col = st.columns([1, 1.4])
            with roi_view_col:
                st.caption(f"ROI 영역 표시 ({rw}x{rh})")
                st.image(roi_vis, channels="BGR")
            with hist_col:
                st.caption("ROI 픽셀 밝기 히스토그램 (0~255, 32구간)")
                counts, _ = np.histogram(roi_gray, bins=32, range=(0, 256))
                st.bar_chart(counts)
            st.caption("현재 ROI 분석은 HU가 아닌 화면 표시용 픽셀 밝기를 기준으로 합니다.")

            # #15 & #17 영상처리 결과 저장 및 처리 이력 기록
            if st.session_state.selected_case is not None:
                sel_case = st.session_state.selected_case
                target_study_id = sel_case.get("study_id", sel_case["case_id"])
                if st.button("처리 결과 저장 (검사 폴더 & DB 기록)"):
                    try:
                        saved_path = save_processed_image(target_study_id, algo, processed_bgr)
                        saved_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        run_id = f"RUN-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"

                        updated_list = record_processed_image(
                            sel_case["case_id"],
                            {
                                "run_id": run_id,
                                "algo": algo,
                                "params": params,
                                "path": saved_path,
                                "saved_by": user["email"],
                                "saved_at": saved_at,
                            },
                        )
                        history_entry = {
                            "run_id": run_id,
                            "dicom_uid": dicom_uid,
                            "slice_number": slice_no,
                            "algo": algo,
                            "params": params,
                            "roi_target": roi_target,
                            "roi": {"x": rx, "y": ry, "width": rw, "height": rh},
                            "roi_stats": roi_stats,
                            "output_path": saved_path,
                            "actor": user["email"],
                            "executed_at": saved_at,
                        }
                        updated_history = record_processing_history(
                            sel_case["case_id"],
                            history_entry,
                        )
                        st.session_state.selected_case["processed_images"] = updated_list
                        st.session_state.selected_case["processing_history"] = updated_history
                        st.success(
                            f"처리 결과 및 이력(`{run_id}`)이 저장되었습니다: `{saved_path}`"
                        )
                        st.rerun()
                    except Exception as e:
                        st.error(f"처리 결과 저장 오류: {e}")

            # #17 영상처리 및 변경 이력 조회 / 재현
            if st.session_state.selected_case is not None:
                st.divider()
                st.markdown("**영상처리 및 변경 이력 (#17)**")
                sel_cid = st.session_state.selected_case["case_id"]
                history_items = get_processing_history(sel_cid)

                if not history_items:
                    st.caption("아직 기록된 영상처리 이력이 없습니다.")
                else:
                    for h_idx, h_item in enumerate(history_items):
                        r_id = h_item.get("run_id", f"RUN-{h_idx}")
                        h_algo = h_item.get("algo", "-")
                        h_params = h_item.get("params", {})
                        h_uid = h_item.get("dicom_uid", "N/A")
                        h_slice = h_item.get("slice_number", "N/A")
                        h_roi = h_item.get("roi", {})
                        h_stats = h_item.get("roi_stats", {})
                        h_out = h_item.get("output_path", "")
                        h_actor = h_item.get("actor", "-")
                        h_time = h_item.get("executed_at", "-")

                        with st.container(border=True):
                            st.write(
                                f"**`{r_id}`** | **{h_algo}** (`{h_params}`) · 실행자: `{h_actor}` · `{h_time}`\n"
                                f"UID: `{h_uid}` · 슬라이스: `{h_slice}` · "
                                f"ROI: `({h_roi.get('x')}, {h_roi.get('y')}, {h_roi.get('width')}x{h_roi.get('height')})` · "
                                f"평균/표준편차: `{h_stats.get('mean', '-')}` / `{h_stats.get('std', '-')}`"
                            )
                            b_col1, b_col2 = st.columns([1, 1])
                            out_file = Path(h_out) if h_out else None
                            if out_file and out_file.exists() and b_col1.button(
                                "처리 결과 보기", key=f"hist_view_{sel_cid}_{r_id}_{h_idx}"
                            ):
                                st.session_state.current_image = {
                                    "raw": out_file.read_bytes(),
                                    "filename": out_file.name,
                                }
                                st.session_state.current_zoom = 1.0
                                st.rerun()
                            if b_col2.button(
                                "설정 재현", key=f"hist_replay_{sel_cid}_{r_id}_{h_idx}"
                            ):
                                st.session_state.replay_state = {
                                    "algo": h_algo,
                                    "params": h_params,
                                    "roi_target": h_item.get("roi_target", "처리 결과"),
                                    "roi": h_roi,
                                }
                                st.rerun()

with review:
    st.subheader("검토 및 판독 관리 (#16)")
    if st.session_state.selected_case is None:
        st.info("워크리스트에서 '현재 영상 열기'로 검사를 선택하면 검토 및 판독 기록을 관리할 수 있습니다.")
    else:
        sel = st.session_state.selected_case
        cid = sel["case_id"]
        pid = sel.get("patient_id", "PAT-UNKNOWN")
        sid = sel.get("study_id", cid)
        cur_status = sel.get("status", "접수")
        assigned_rev = sel.get("assigned_reviewer") or "미배정"

        st.write(
            f"대상: **환자 {pid} · 검사 {sid}** | 현재 상태: **`{cur_status}`** | "
            f"배정 검토자: **`{assigned_rev}`**"
        )

        # 1) 검토 담당자 배정
        with st.container(border=True):
            st.markdown("**1. 검토 담당자 배정**")
            rev_input = st.text_input(
                "검토 담당자 지정",
                value="" if assigned_rev == "미배정" else assigned_rev,
                placeholder="예: reviewer@test.com",
                key=f"rev_assign_{cid}",
            )
            if st.button("검토 담당자 저장", key=f"btn_assign_{cid}"):
                try:
                    saved_rev = assign_case_reviewer(cid, rev_input, user)
                    st.session_state.selected_case["assigned_reviewer"] = saved_rev
                    st.success(f"검토 담당자가 `{saved_rev}`로 배정되었습니다.")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

        # 2) 상태 변경 및 검토 메모 작성
        with st.container(border=True):
            st.markdown("**2. 상태 변경 및 판독 메모**")
            status_options = ["접수", "검토 중", "완료"]
            default_idx = status_options.index(cur_status) if cur_status in status_options else 0
            next_status = st.selectbox(
                "변경할 상태",
                status_options,
                index=default_idx,
                key=f"status_sel_{cid}",
            )
            memo_input = st.text_area(
                "검토 메모 / 요약 소견",
                placeholder="영상 소견, 이상 유무, 영상처리/ROI 관찰 요약을 입력하세요.",
                key=f"memo_area_{cid}",
            )

            if st.button("검토 상태 및 메모 저장", key=f"btn_save_rev_{cid}"):
                try:
                    update_case_review(cid, next_status, memo_input, user)
                    st.session_state.selected_case["status"] = next_status
                    st.session_state.selected_case["reviewer"] = user.get("email")
                    st.success("검토 상태 및 판독 기록이 Firestore에 저장되었습니다.")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

        # 3) 검토 기록 조회 및 요약 리포트
        reviews = get_case_reviews(cid)
        st.markdown("**3. 검토 기록 및 요약 리포트**")
        latest_memo = reviews[0]["memo"] if reviews else "등록된 판독 메모가 없습니다."
        report_text = (
            f"[검토 요약 리포트]\n"
            f"- 환자 ID: {pid} / 검사 ID: {sid} ({sel.get('exam_type', '-')})\n"
            f"- 진행 상태: {st.session_state.selected_case.get('status', cur_status)}\n"
            f"- 배정 검토자: {st.session_state.selected_case.get('assigned_reviewer') or '미배정'}\n"
            f"- 최종 검토자: {st.session_state.selected_case.get('reviewer') or '-'}\n"
            f"- 최근 소견/메모: {latest_memo}"
        )
        with st.expander("판독 요약 리포트 보기", expanded=False):
            st.code(report_text, language="text")

        if not reviews:
            st.caption("아직 저장된 검토 이력이 없습니다.")
        else:
            for r in reviews:
                st.markdown(
                    f"- `[{r.get('created_at', '-')}]` **{r.get('author', '-')}** "
                    f"(`{r.get('status_at_time', '-')}`): {r.get('memo', '')}"
                )
