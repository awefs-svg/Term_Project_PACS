from pathlib import Path
import io
import cv2
import numpy as np
import pydicom
import streamlit as st

from backend.auth import login_with_email
from backend.firestore_db import (
    create_case,
    get_cases,
    update_case_review,
    get_case_reviews,
)

st.set_page_config(page_title="PACS", layout="wide")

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


def dicom_bytes_to_bgr(dicom_bytes: bytes) -> np.ndarray | None:
    """DICOM 바이트에서 픽셀 배열을 읽어 8비트 BGR 이미지로 변환합니다."""
    try:
        ds = pydicom.dcmread(io.BytesIO(dicom_bytes))
        arr = ds.pixel_array.astype(np.float32)

        # 다중 프레임(3D)인 경우 첫 번째 슬라이스 사용
        if arr.ndim == 3:
            arr = arr[0]

        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept

        min_val = float(np.min(arr))
        max_val = float(np.max(arr))
        if max_val > min_val:
            norm = (arr - min_val) / (max_val - min_val) * 255.0
        else:
            norm = np.zeros_like(arr)

        gray_u8 = np.clip(norm, 0, 255).astype(np.uint8)
        return cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)
    except Exception as e:
        st.warning(f"DICOM 디코딩 오류: {type(e).__name__}: {e}")
        return None


def decode_uploaded_or_saved_bytes(raw: bytes, filename: str = "") -> np.ndarray | None:
    """일반 이미지 또는 DICOM(.dcm) 바이트를 BGR 이미지로 디코딩합니다."""
    if not raw:
        return None

    if filename.lower().endswith(".dcm"):
        return dicom_bytes_to_bgr(raw)

    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is not None:
        return img

    # 확장자가 없거나 숨겨진 DICOM 파일일 수도 있으므로 한 번 더 시도
    return dicom_bytes_to_bgr(raw)


def encode_bgr_to_png_bytes(bgr: np.ndarray) -> bytes | None:
    """BGR 이미지를 PNG 바이트로 인코딩합니다."""
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return None
    return buf.tobytes()


def apply_image_algorithm(bgr: np.ndarray, algo: str, params: dict) -> np.ndarray:
    """선택한 알고리즘(CLAHE, Gaussian, Canny)을 BGR 이미지에 적용합니다."""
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
        st.caption(f"선택된 케이스: **{c['case_id']}** ({c['exam_type']}) | 상태: **{c['status']}**")
    else:
        st.caption("워크리스트에서 케이스를 선택하거나 영상을 열어 비교하세요.")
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
            image = cv2.imdecode(np.frombuffer(st.session_state.current_image, np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                st.image(image, channels="BGR")
            if st.button("현재 영상 닫기"):
                st.session_state.current_image = None
                st.rerun()

    with previous:
        st.write("과거 영상")
        if st.session_state.previous_image is None:
            st.info("영상 없음")
        else:
            image = cv2.imdecode(np.frombuffer(st.session_state.previous_image, np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                st.image(image, channels="BGR")
            if st.button("과거 영상 닫기"):
                st.session_state.previous_image = None
                st.rerun()

# 오른쪽 : 워크리스트 (Firestore 연동)
with worklist:
    st.subheader("워크리스트")

    # 1) 케이스 검색 및 상태 필터
    s_col1, s_col2 = st.columns([2, 1])
    with s_col1:
        search = st.text_input("검사 검색", placeholder="모의 케이스 ID 또는 검사 구분")
    with s_col2:
        status_filter = st.selectbox("상태 필터", ["전체", "접수", "검토 중", "완료"])

    try:
        cases = get_cases(keyword=search, status_filter=status_filter)
    except Exception as e:
        st.error(f"Firestore 조회 오류: {e}")
        cases = []

    if not cases:
        st.info("등록된 모의 케이스가 없습니다.")
    else:
        for case in cases:
            with st.container(border=True):
                c1, c2, c3 = st.columns([2, 1, 1])
                c1.write(f"**{case['case_id']}** · {case['exam_type']} (`{case['status']}`)")
                if c2.button("현재 영상 열기", key=f"cur_{case['case_id']}"):
                    img_path = Path(case["image_path"])
                    if img_path.exists():
                        decoded = decode_uploaded_or_saved_bytes(img_path.read_bytes(), img_path.name)
                        png_bytes = encode_bgr_to_png_bytes(decoded) if decoded is not None else None
                        if png_bytes is not None:
                            st.session_state.current_image = png_bytes
                            st.session_state.selected_case = case
                            st.rerun()
                        else:
                            st.error("영상을 디코딩할 수 없습니다.")
                    else:
                        st.error("원본 이미지 파일을 찾을 수 없습니다.")
                if c3.button("과거 영상 열기", key=f"prev_{case['case_id']}"):
                    img_path = Path(case["image_path"])
                    if img_path.exists():
                        decoded = decode_uploaded_or_saved_bytes(img_path.read_bytes(), img_path.name)
                        png_bytes = encode_bgr_to_png_bytes(decoded) if decoded is not None else None
                        if png_bytes is not None:
                            st.session_state.previous_image = png_bytes
                            st.rerun()
                        else:
                            st.error("영상을 디코딩할 수 없습니다.")
                    else:
                        st.error("원본 이미지 파일을 찾을 수 없습니다.")

    st.divider()

    # 2) 신규 케이스 및 영상 등록 (등록 담당자 전용)
    with st.expander("➕ 신규 모의 케이스 등록 (등록 담당자 전용)", expanded=(user["role"] == "등록 담당자")):
        new_case_id = st.text_input("모의 케이스 ID", placeholder="예: CASE-2026-001")
        new_exam_type = st.text_input("검사 구분", placeholder="예: Brain CT (모의)")
        file = st.file_uploader("영상 업로드", type=["png", "jpg", "jpeg", "dcm"])

        if file is not None:
            raw = file.getvalue()
            image = decode_uploaded_or_saved_bytes(raw, file.name)
            if image is None:
                st.error("유효하지 않은 영상(PNG/JPG/DICOM) 파일입니다.")
            else:
                st.image(image, channels="BGR", width=160)
                if st.button("케이스 및 영상 DB 저장"):
                    clean_id = new_case_id.strip()
                    clean_exam = new_exam_type.strip()
                    if not clean_id or not clean_exam:
                        st.warning("케이스 ID와 검사 구분을 모두 입력하세요.")
                    else:
                        try:
                            safe_name = Path(file.name).name
                            if file.name.lower().endswith(".dcm"):
                                dcm_save_path = IMAGE_DIR / f"{clean_id}_{safe_name}"
                                dcm_save_path.write_bytes(raw)

                                preview_save_path = IMAGE_DIR / f"{clean_id}_preview.png"
                                png_bytes = encode_bgr_to_png_bytes(image)
                                if png_bytes is None:
                                    raise ValueError("미리보기 PNG 생성에 실패했습니다.")
                                preview_save_path.write_bytes(png_bytes)
                                db_image_path = preview_save_path.as_posix()
                            else:
                                save_path = IMAGE_DIR / f"{clean_id}_{safe_name}"
                                save_path.write_bytes(raw)
                                db_image_path = save_path.as_posix()

                            create_case(clean_id, clean_exam, db_image_path, user)
                            st.success(f"케이스({clean_id})가 Firestore에 저장되었습니다.")
                            st.rerun()
                        except Exception as e:
                            st.error(str(e))

# 하단 : 영상처리 및 검토
st.divider()
processing, review = st.columns([1.3, 1])

with processing:
    st.subheader("영상처리 및 ROI 분석")
    if st.session_state.current_image is None:
        st.info("워크리스트에서 '현재 영상 열기'로 영상을 불러오면 영상처리 및 ROI 분석을 사용할 수 있습니다.")
    else:
        cur_bgr = cv2.imdecode(
            np.frombuffer(st.session_state.current_image, np.uint8),
            cv2.IMREAD_COLOR,
        )
        if cur_bgr is None:
            st.error("현재 영상을 불러올 수 없습니다.")
        else:
            h, w = cur_bgr.shape[:2]
            algo = st.selectbox("영상처리 알고리즘", ["CLAHE", "Gaussian", "Canny"])
            params = {}

            if algo == "CLAHE":
                p1, p2 = st.columns(2)
                params["clip_limit"] = p1.slider("Clip Limit", 0.5, 8.0, 2.0, 0.1)
                params["tile_grid"] = p2.slider("Tile Grid Size", 2, 16, 8, 2)
            elif algo == "Gaussian":
                p1, p2 = st.columns(2)
                params["ksize"] = p1.slider("커널 크기 (홀수)", 1, 21, 5, 2)
                params["sigma"] = p2.slider("Sigma", 0.1, 10.0, 1.0, 0.1)
            elif algo == "Canny":
                p1, p2 = st.columns(2)
                params["th1"] = p1.slider("임계값 1 (Low)", 0, 255, 50, 5)
                params["th2"] = p2.slider("임계값 2 (High)", 0, 255, 150, 5)

            processed_bgr = apply_image_algorithm(cur_bgr, algo, params)

            img_col1, img_col2 = st.columns(2)
            with img_col1:
                st.caption("원본 현재 영상")
                st.image(cur_bgr, channels="BGR", use_container_width=True)
            with img_col2:
                st.caption(f"처리 결과 ({algo})")
                st.image(processed_bgr, channels="BGR", use_container_width=True)

            st.markdown("**ROI(관심 영역) 설정 및 히스토그램**")
            roi_target = st.radio(
                "ROI 분석 기준 영상",
                ["처리 결과", "원본 현재 영상"],
                horizontal=True,
            )
            roi_base_bgr = processed_bgr if roi_target == "처리 결과" else cur_bgr

            roi_c1, roi_c2, roi_c3, roi_c4 = st.columns(4)
            rx = roi_c1.slider("ROI X", 0, max(0, w - 16), max(0, w // 4), 4)
            ry = roi_c2.slider("ROI Y", 0, max(0, h - 16), max(0, h // 4), 4)
            rw = roi_c3.slider("ROI 너비", 16, max(16, w - rx), min(max(16, w // 2), w - rx), 4)
            rh = roi_c4.slider("ROI 높이", 16, max(16, h - ry), min(max(16, h // 2), h - ry), 4)

            roi_vis = roi_base_bgr.copy()
            cv2.rectangle(roi_vis, (rx, ry), (rx + rw, ry + rh), (0, 255, 255), 2)
            roi_gray = cv2.cvtColor(
                roi_base_bgr[ry : ry + rh, rx : rx + rw],
                cv2.COLOR_BGR2GRAY,
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("평균 밝기", f"{np.mean(roi_gray):.1f}")
            m2.metric("표준편차", f"{np.std(roi_gray):.1f}")
            m3.metric("최소값", f"{int(np.min(roi_gray))}")
            m4.metric("최대값", f"{int(np.max(roi_gray))}")

            roi_view_col, hist_col = st.columns([1, 1.4])
            with roi_view_col:
                st.caption(f"ROI 영역 표시 ({rw}x{rh} · {roi_target})")
                st.image(roi_vis, channels="BGR", use_container_width=True)
            with hist_col:
                st.caption("ROI 픽셀 밝기 히스토그램 (0부터 255, 32구간 · X축은 구간 번호 0부터 31, 각 약 8 밝기 단위)")
                counts, _ = np.histogram(roi_gray, bins=32, range=(0, 255))
                st.bar_chart(counts)

with review:
    st.subheader("검토 및 이력")
    if st.session_state.selected_case is None:
        st.info("워크리스트에서 '현재 영상 열기'로 케이스를 선택하면 검토 및 이력이 표시됩니다.")
    else:
        sel = st.session_state.selected_case
        st.write(f"대상 케이스: **{sel['case_id']}** (현재 상태: `{sel['status']}`)")

        next_status = st.selectbox("변경할 상태", ["접수", "검토 중", "완료"], index=["접수", "검토 중", "완료"].index(sel["status"]))
        memo_input = st.text_area("검토 메모 / 판독 요약", placeholder="영상 소견 및 처리 결과를 입력하세요.")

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