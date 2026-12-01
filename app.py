from pathlib import Path
import streamlit as st

from backend.auth import login_with_email
from views.registration import show_registration
from views.review import show_review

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

# ==========================================
# 사용자 역할별 화면 실행
# ==========================================
if user["role"] == "등록 담당자":
    show_registration(user)
elif user["role"] == "검토 담당자":
    show_review(user)

else:
    st.error("접근 권한이 없는 사용자 입니다.")
    st.stop