from pathlib import Path
import cv2
import numpy as np
import streamlit as st
from imaging.dicom_reader import read_dicom

from backend.auth import login_with_email
from backend.firestore_db import (
    create_case,
    get_cases,
    update_case_review,
    get_case_reviews,
)

st.set_page_config(page_title="PACS", layout="wide")

# 영상 파일 읽기
def decode_image(raw,filename):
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

        clahe = cv2.createCLAHE(clipLimit=float(params["clip_limit"]),
                                tileGridSize=(grid,grid),)
        enhanced = clahe.apply(gray)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    if algo == "Gaussian":
        k =int(params["ksize"])
        if k % 2 == 0:
            k += 1 
        sigma = float(params["sigma"])
        return cv2.GaussianBlur(bgr, (k, k), sigmaX=sigma)
    if algo == "Canny":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, threshold1=int(params["th1"]),
                          threshold2=int(params["th2"]),)
        return cv2.cvtColor(edges,cv2.COLOR_GRAY2BGR)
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
            try:
                image, channels,metadata = decode_image(st.session_state.current_image["raw"],
                                               st.session_state.current_image["filename"])
                # 흑백 영상 출력
                if channels == "GRAY":
                    st.image(image)
                # 컬러 영상 출력
                else:
                    st.image(image, channels="BGR")
                # DICOM 메타데이터 출력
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
                image, channels, metadata = decode_image(st.session_state.previous_image["raw"],
                                               st.session_state.previous_image["filename"])
                # 흑백 영상 출력
                if channels == "GRAY":
                    st.image(image)
                # 컬러 영상 출력
                else:
                    st.image(image, channels="BGR")
                # DICOM 메타데이터 출력
                show_metadata(metadata)
            except Exception as e:
                st.error(f"영상 표시 오류: {e}")   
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
                        st.session_state.current_image = {"raw":img_path.read_bytes(), "filename" :img_path.name}
                        st.session_state.selected_case = case
                        st.rerun()
                    else:
                        st.error("원본 이미지 파일을 찾을 수 없습니다.")
                if c3.button("과거 영상 열기", key=f"prev_{case['case_id']}"):
                    img_path = Path(case["image_path"])
                    if img_path.exists():
                        st.session_state.previous_image = {"raw":img_path.read_bytes(), "filename" :img_path.name}
                        st.rerun()

    st.divider()

    # 2) 신규 케이스 및 영상 등록 (등록 담당자 전용)
    with st.expander("➕ 신규 모의 케이스 등록 (등록 담당자 전용)", expanded=(user["role"] == "등록 담당자")):
        new_case_id = st.text_input("모의 케이스 ID", placeholder="예: CASE-2026-001")
        new_exam_type = st.text_input("검사 구분", placeholder="예: Brain CT (모의)")
        file = st.file_uploader("영상 업로드", type=["png", "jpg", "jpeg", "dcm"])

        if file is not None:
            raw = file.getvalue()
            try:
                image, channels, metadata = decode_image(raw, file.name)
            except Exception as e:
                image = None
                st.error(f"영상 읽기 오류: {e}")
            if image is not None:
                # 흑백 영상 출력
                if channels == "GRAY":
                    st.image(image, width = 160)
                # 컬러 영상 출력
                else:
                    st.image(image, channels="BGR", width = 160)

                if st.button("케이스 및 영상 DB 저장"):
                    if not new_case_id.strip() or not new_exam_type.strip():
                        st.warning("케이스 ID와 검사 구분을 모두 입력하세요.")
                    else:
                        try:
                            save_path = IMAGE_DIR / f"{new_case_id}_{file.name}"
                            save_path.write_bytes(raw)
                            create_case(new_case_id.strip(), new_exam_type.strip(), str(save_path), user)
                            st.success(f"케이스({new_case_id})가 Firestore에 저장되었습니다.")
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
        # 기존 DICOM Reader와 영상처리 기능 연결
        try:
            image, channels, metadata = decode_image(st.session_state.current_image["raw"],
                                                     st.session_state.current_image["filename"])
            cur_bgr = to_bgr(image, channels)
        except Exception as e:
            cur_bgr = None
            st.error(f"현재 영상 읽기 오류: {e}")
        if cur_bgr is not None:
            h,w = cur_bgr.shape[:2]

            algo = st.selectbox("영상처리 알고리즘", ["CLAHE","Gaussian","Canny"])
            params = {}
            
            # CLAHE 파라미터
            if algo =="CLAHE":
                p1, p2 = st.columns(2)
                params["clip_limit"] = p1.slider("Clip Limit", 0.5, 8.0, 2.0, 0.1) 
                params["title_grid"] = p2.slider("Tile Grid Size", 2, 16, 8, 2)

            # Gaussian 파라미터
            elif algo == "Gaussian":
                p1, p2 = st.columns(2)
                params["ksize"] = p1.slider("커널 크기(홀수)",1,21,5,2)
                params["sigma"] = p2.slider("Sigma",0.1,10.0,1.0,0.1)

            # Canny 파라미터
            elif algo == "Canny":
                p1, p2 = st.columns(2)
                params["th1"] = p1.slider("임계값 1 (Low)",0,255,50,5)
                params["th2"] = p2.slider("임계값 2 (High)",0,255,150,5) 
            
            # 영상처리 실행
            processed_bgr = apply_image_algorithm(cur_bgr, algo, params)

            # 원본과 처리 결과 비교
            img_col1, img_col2 = st.columns(2)

            with img_col1:
                st.caption("원본 현재 영상")
                st.image(cur_bgr, channels="BGR")

            with img_col2:
                st.caption(f"처리 결과 ({algo})")
                st.image(processed_bgr, channels="BGR")

            # ROI 분석
            st.markdown("**ROI(관심 영역) 설정 및 히스토그램**")
            roi_target = st.radio("ROI 분석 기준 영상",["처리 결과", "원본 현재 영상"], horizontal=True)
            roi_base_bgr = (processed_bgr if roi_target == "처리 결과" else cur_bgr)

            # ROI 좌표 설정
            roi_c1, roi_c2, roi_c3, roi_c4 = st.columns(4)
            rx = int(roi_c1.number_input("ROI X",min_value=0, max_value=w-1, value=w//4))
            ry = int(roi_c2.number_input("ROI Y", min_value=0, max_value=h-1, value=h//4))
            rw = int(roi_c3.number_input("ROI 너비", min_value=1, max_value=w-rx, value=min(max(1, w//2), w-rx)))
            rh = int(roi_c4.number_input("ROI 높이", min_value=1, max_value=h-ry, value=min(max(1, h//2), h-ry)))

            # ROI 영역 표시
            roi_vis = roi_base_bgr.copy()
            cv2.rectangle(roi_vis, (rx, ry), (rx + rw - 1, ry + rh -1), (0,255,255), 2)   

            # ROI 영역 추출
            roi_gray = cv2.cvtColor(roi_base_bgr[ry:ry+rh, rx:rx+rw], cv2.COLOR_BGR2GRAY)

            # ROI 밝기 통계
            m1, m2, m3, m4 = st.columns(4)

            m1.metric("평균 밝기", f"{np.mean(roi_gray):.1f}")
            m2.metric("표준 편차", f"{np.std(roi_gray):.1f}")
            m3.metric("최솟값", f"{int(np.min(roi_gray))}")
            m4.metric("최댓값", f"{int(np.max(roi_gray))}")

            # ROI 영상 및 히스토그램 출력
            roi_view_col, hist_col = st.columns([1, 1.4])
            with roi_view_col:
                st.caption(f"ROI 영역 표시 ({rw}x{rh})")
                st.image(roi_vis, channels="BGR")
            with hist_col:
                st.caption("ROI 픽셀 밝기 히스토그램 (0~255, 32구간)")
                counts, _ = np.histogram(roi_gray, bins=32, range=(0,256))
                st.bar_chart(counts)
            st.caption("현재 ROI 분석은 HU가 아닌 화면 표시용 픽셀 밝기를 기준으로 합니다.")
            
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