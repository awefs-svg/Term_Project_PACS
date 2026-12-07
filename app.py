from pathlib import Path
import streamlit as st

from backend.auth import check_permission, login_with_email
from views.registration import show_registration
from views.review import show_review

st.set_page_config(page_title="PACS", layout="wide")

# 영구 저장 디렉토리 생성
IMAGE_DIR = Path("data/images")
IMAGE_DIR.mkdir(parents=True, exist_ok=True)


def _init_session_state():
    """기본 세션 상태 초기화"""
    defaults = {
        "user": None,
        "current_image": None,
        "previous_image": None,
        "selected_case": None,
        "replay_state": None,
        "active_viewer": "current",
        "current_zoom": 1.0,
        "previous_zoom": 1.0,
        "viewer_mode": "none",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _clear_user_session():
    """로그아웃 시 사용자·영상·판독 관련 세션 상태 전체 초기화"""
    st.session_state.clear()
    _init_session_state()


_init_session_state()

# 로그인 화면 (Firebase Authentication)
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

# 로그인 이후 메인 PACS 화면
user = st.session_state.user

header_col1, header_col2 = st.columns([4, 1])
with header_col1:
    st.title("PACS")
    st.caption("교육용 의료영상 관리 및 영상처리 시스템")
with header_col2:
    st.markdown(f"""
        <div style = "text-align: right;">
            👤 <b>{user['email']}</b>
        </div>""",  unsafe_allow_html=True,)
    st.markdown(f"""
        <div style = "text-align: right; font-size: 0.85rem; color: gray;">
            역할: {user['role']}
        </div>""",  unsafe_allow_html=True,)
    with st.container(horizontal=True, horizontal_alignment="right"):    
        if st.button("로그아웃"):
            _clear_user_session()
            st.rerun()

# 사용자 역할별 화면 실행
if check_permission(user, ["등록 담당자"]):
    show_registration(user)
elif check_permission(user, ["검토 담당자"]):
    show_review(user)
else:
    st.error("접근 권한이 없는 사용자입니다.")
    st.stop()