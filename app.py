from datetime import date, datetime
from pathlib import Path
import re
import uuid
import cv2
import numpy as np
import streamlit as st
from imaging.dicom_reader import read_dicom

from backend.auth import login_with_email
from backend.firestore_db import (
    create_case,
    get_cases,
    record_processed_image,
    update_case_review,
    get_case_reviews,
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


# 영상 파일 읽기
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
    if st.button("영상 초기화"):
        st.session_state.current_image = None
        st.session_state.previous_image = None
        st.rerun()

st.divider()

# 왼쪽과 오른쪽 화면 구분
viewer, worklist = st.columns([1, 1])

# 왼쪽 : 영상 조회 화면
with viewer:
    st.subheader("영상 뷰어")
    current, previous = st.columns(2)

    with current:
        st.write("현재 영상")
        if st.session_state.current_image is None:
            st.info("영상 없음")
        else:
            try:
                image, channels, metadata = decode_image(
                    st.session_state.current_image["raw"],
                    st.session_state.current_image["filename"],
                )
                if channels == "GRAY":
                    st.image(image)
                else:
                    st.image(image, channels="BGR")
                show_metadata(metadata)
            except Exception as e:
                st.error(f"영상 표시 오류: {e}")

            if st.button("현재 영상 닫기"):
                st.session_state.current_image = None
                st.rerun()

    with previous:
        st.write("과거 영상")
        if st.session_state.previous_image is None:
            st.info("영상 없음")
        else:
            try:
                image, channels, metadata = decode_image(
                    st.session_state.previous_image["raw"],
                    st.session_state.previous_image["filename"],
                )
                if channels == "GRAY":
                    st.image(image)
                else:
                    st.image(image, channels="BGR")
                show_metadata(metadata)
            except Exception as e:
                st.error(f"영상 표시 오류: {e}")
            if st.button("과거 영상 닫기"):
                st.session_state.previous_image = None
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
        cases = get_cases(
            keyword=search,
            status_filter=status_filter,
            patient_filter=selected_patient,
        )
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

            with st.container(border=True):
                c1, c2, c3 = st.columns([2.2, 1, 1])
                c1.write(
                    f"**환자 {pid}** · **검사 {sid}** | {case['exam_type']} (`{case['status']}`)\n"
                    f"등록일: `{reg_date}` · 저장폴더: `{st_dir}` · 처리결과: `{len(proc_list)}건`"
                )
                if c2.button("현재 영상 열기", key=f"cur_{cid}_{idx}"):
                    img_path = Path(case["image_path"])
                    if img_path.exists():
                        st.session_state.current_image = {
                            "raw": img_path.read_bytes(),
                            "filename": img_path.name,
                        }
                        st.session_state.selected_case = case
                        st.rerun()
                    else:
                        st.error("원본 이미지 파일을 찾을 수 없습니다.")
                if c3.button("과거 영상 열기", key=f"prev_{cid}_{idx}"):
                    img_path = Path(case["image_path"])
                    if img_path.exists():
                        st.session_state.previous_image = {
                            "raw": img_path.read_bytes(),
                            "filename": img_path.name,
                        }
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

        file = st.file_uploader("영상 업로드", type=["png", "jpg", "jpeg", "dcm"])

        if file is not None:
            raw = file.getvalue()
            try:
                image, channels, metadata = decode_image(raw, file.name)
            except Exception as e:
                image = None
                st.error(f"영상 읽기 오류: {e}")

            if image is not None:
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
                        st.warning("검사 ID와 검사 구분을 모두 입력하세요.")
                    else:
                        try:
                            study_dir = get_study_storage_dir(clean_study)
                            safe_name = Path(file.name).name
                            save_path = study_dir / safe_name
                            save_path.write_bytes(raw)

                            create_case(
                                case_id=clean_study,
                                exam_type=clean_exam,
                                image_path=save_path.as_posix(),
                                user=user,
                                patient_id=clean_patient,
                                study_id=clean_study,
                                registered_date=reg_date_str,
                                storage_dir=study_dir.as_posix(),
                            )
                            st.success(
                                f"환자({clean_patient}) · 검사({clean_study})가 `{study_dir.as_posix()}`에 저장되고 Firestore에 기록되었습니다."
                            )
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
            image, channels, metadata = decode_image(
                st.session_state.current_image["raw"],
                st.session_state.current_image["filename"],
            )
            cur_bgr = to_bgr(image, channels)
        except Exception as e:
            cur_bgr = None
            st.error(f"현재 영상 읽기 오류: {e}")

        if cur_bgr is not None:
            h, w = cur_bgr.shape[:2]

            algo = st.selectbox("영상처리 알고리즘", ["CLAHE", "Gaussian", "Canny"])
            params = {}

            if algo == "CLAHE":
                p1, p2 = st.columns(2)
                params["clip_limit"] = p1.slider("Clip Limit", 0.5, 8.0, 2.0, 0.1)
                params["tile_grid"] = p2.slider("Tile Grid Size", 2, 16, 8, 2)

            elif algo == "Gaussian":
                p1, p2 = st.columns(2)
                params["ksize"] = p1.slider("커널 크기(홀수)", 1, 21, 5, 2)
                params["sigma"] = p2.slider("Sigma", 0.1, 10.0, 1.0, 0.1)

            elif algo == "Canny":
                p1, p2 = st.columns(2)
                params["th1"] = p1.slider("임계값 1 (Low)", 0, 255, 50, 5)
                params["th2"] = p2.slider("임계값 2 (High)", 0, 255, 150, 5)

            processed_bgr = apply_image_algorithm(cur_bgr, algo, params)

            img_col1, img_col2 = st.columns(2)
            with img_col1:
                st.caption("원본 현재 영상")
                st.image(cur_bgr, channels="BGR")
            with img_col2:
                st.caption(f"처리 결과 ({algo})")
                st.image(processed_bgr, channels="BGR")

            # #15 영상처리 결과 저장 및 Firestore 메타데이터 연동
            if st.session_state.selected_case is not None:
                sel_case = st.session_state.selected_case
                target_study_id = sel_case.get("study_id", sel_case["case_id"])
                if st.button("처리 결과 저장 (검사 폴더 & DB 기록)"):
                    try:
                        saved_path = save_processed_image(target_study_id, algo, processed_bgr)
                        saved_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        updated_list = record_processed_image(
                            sel_case["case_id"],
                            {
                                "algo": algo,
                                "params": params,
                                "path": saved_path,
                                "saved_by": user["email"],
                                "saved_at": saved_at,
                            },
                        )
                        st.session_state.selected_case["processed_images"] = updated_list
                        st.success(f"처리 결과가 저장되었습니다: `{saved_path}`")
                        st.rerun()
                    except Exception as e:
                        st.error(f"처리 결과 저장 오류: {e}")

            st.markdown("**ROI(관심 영역) 설정 및 히스토그램**")
            roi_target = st.radio(
                "ROI 분석 기준 영상",
                ["처리 결과", "원본 현재 영상"],
                horizontal=True,
            )
            roi_base_bgr = processed_bgr if roi_target == "처리 결과" else cur_bgr

            roi_c1, roi_c2, roi_c3, roi_c4 = st.columns(4)
            rx = int(roi_c1.number_input("ROI X", min_value=0, max_value=w - 1, value=w // 4))
            ry = int(roi_c2.number_input("ROI Y", min_value=0, max_value=h - 1, value=h // 4))
            rw = int(
                roi_c3.number_input(
                    "ROI 너비",
                    min_value=1,
                    max_value=w - rx,
                    value=min(max(1, w // 2), w - rx),
                )
            )
            rh = int(
                roi_c4.number_input(
                    "ROI 높이",
                    min_value=1,
                    max_value=h - ry,
                    value=min(max(1, h // 2), h - ry),
                )
            )

            roi_vis = roi_base_bgr.copy()
            cv2.rectangle(roi_vis, (rx, ry), (rx + rw - 1, ry + rh - 1), (0, 255, 255), 2)
            roi_gray = cv2.cvtColor(roi_base_bgr[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2GRAY)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("평균 밝기", f"{np.mean(roi_gray):.1f}")
            m2.metric("표준 편차", f"{np.std(roi_gray):.1f}")
            m3.metric("최솟값", f"{int(np.min(roi_gray))}")
            m4.metric("최댓값", f"{int(np.max(roi_gray))}")

            roi_view_col, hist_col = st.columns([1, 1.4])
            with roi_view_col:
                st.caption(f"ROI 영역 표시 ({rw}x{rh})")
                st.image(roi_vis, channels="BGR")
            with hist_col:
                st.caption("ROI 픽셀 밝기 히스토그램 (0~255, 32구간)")
                counts, _ = np.histogram(roi_gray, bins=32, range=(0, 256))
                st.bar_chart(counts)
            st.caption("현재 ROI 분석은 HU가 아닌 화면 표시용 픽셀 밝기를 기준으로 합니다.")

with review:
    st.subheader("검토 및 이력")
    if st.session_state.selected_case is None:
        st.info("워크리스트에서 '현재 영상 열기'로 검사를 선택하면 검토 및 이력이 표시됩니다.")
    else:
        sel = st.session_state.selected_case
        st.write(
            f"대상: **환자 {sel.get('patient_id', 'PAT-UNKNOWN')} · 검사 {sel.get('study_id', sel['case_id'])}** "
            f"(현재 상태: `{sel['status']}`)"
        )

        next_status = st.selectbox(
            "변경할 상태",
            ["접수", "검토 중", "완료"],
            index=["접수", "검토 중", "완료"].index(sel["status"]),
        )
        memo_input = st.text_area(
            "검토 메모 / 판독 요약",
            placeholder="영상 소견 및 처리 결과를 입력하세요.",
        )

        if st.button("검토 상태 및 메모 저장"):
            try:
                update_case_review(sel["case_id"], next_status, memo_input, user)
                st.session_state.selected_case["status"] = next_status
                st.success("검토 기록이 Firestore에 저장되었습니다.")
                st.rerun()
            except Exception as e:
                st.error(str(e))

        st.write("**검토 이력**")
        reviews = get_case_reviews(sel["case_id"])
        if not reviews:
            st.caption("아직 작성된 검토 메모가 없습니다.")
        else:
            for r in reviews:
                st.markdown(f"- `[{r['created_at']}]` **{r['author']}** ({r['status_at_time']}): {r['memo']}")