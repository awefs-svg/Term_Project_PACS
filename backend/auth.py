import requests
import streamlit as st

ALLOWED_ROLES = ("등록 담당자", "검토 담당자")

# 등록된 PACS 사용자 및 역할 명시적 관리 (소문자 이메일 기준)
ROLE_MAP = {
    "uploader@test.com": "등록 담당자",
    "reviewer@test.com": "검토 담당자",
    "reviewer1@test.com": "검토 담당자",
}


def get_user_role(email: str) -> str | None:
    """등록된 PACS 사용자의 역할 조회 (미등록 계정은 None 반환)"""
    clean_email = (email or "").strip().lower()
    return ROLE_MAP.get(clean_email)


def get_reviewers() -> list[str]:
    """등록된 검토 담당자 이메일 목록 반환"""
    return sorted(
        email for email, role in ROLE_MAP.items() if role == "검토 담당자"
    )


def is_valid_reviewer(email: str) -> bool:
    """실제 등록된 검토 담당자 계정인지 확인"""
    return get_user_role(email) == "검토 담당자"


def login_with_email(email: str, password: str) -> dict:
    """Firebase Auth REST API로 이메일/비밀번호 로그인 및 PACS 역할 검증"""
    clean_email = (email or "").strip()
    if not clean_email or not password:
        raise ValueError("이메일과 비밀번호를 모두 입력하세요.")

    try:
        api_key = st.secrets["FIREBASE_WEB_API_KEY"]
    except Exception as e:
        raise RuntimeError(
            "Firebase 인증 설정(FIREBASE_WEB_API_KEY)이 누락되었습니다. "
            ".streamlit/secrets.toml 설정을 확인하세요."
        ) from e

    if not str(api_key).strip():
        raise RuntimeError("Firebase API 키가 비어 있습니다. 설정 파일을 확인하세요.")

    url = f"https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key={api_key}"
    payload = {
        "email": clean_email,
        "password": password,
        "returnSecureToken": True,
    }

    try:
        res = requests.post(url, json=payload, timeout=10)
        data = res.json()
    except requests.RequestException as e:
        raise RuntimeError(f"Firebase 인증 서버 연결에 실패했습니다: {e}") from e
    except ValueError as e:
        raise RuntimeError("Firebase 인증 응답을 해석할 수 없습니다.") from e

    if res.status_code != 200:
        error_code = data.get("error", {}).get("message", "로그인 실패")
        if error_code in ("INVALID_LOGIN_CREDENTIALS", "INVALID_PASSWORD", "EMAIL_NOT_FOUND"):
            raise ValueError("이메일 또는 비밀번호가 올바르지 않습니다.")
        if error_code == "USER_DISABLED":
            raise PermissionError("비활성화된 계정입니다. 관리자에게 문의하세요.")
        raise ValueError(f"로그인 오류: {error_code}")

    user_email = data["email"].strip().lower()
    role = get_user_role(user_email)

    if not role:
        raise PermissionError(
            "PACS 접근 권한이 지정되지 않은 계정입니다. 관리자에게 역할 등록을 요청하세요."
        )
    if role not in ALLOWED_ROLES:
        raise PermissionError("허용되지 않은 사용자 역할입니다.")

    return {
        "uid": data["localId"],
        "email": user_email,
        "role": role,
        "id_token": data["idToken"],
    }


def check_permission(user: dict | None, allowed_roles: list[str] | tuple[str, ...]) -> bool:
    """백엔드 데이터 접근 전 로그인 및 역할 권한 검증"""
    if not user or not isinstance(user, dict):
        return False
    role = user.get("role")
    return role in ALLOWED_ROLES and role in allowed_roles


def require_permission(
    user: dict | None,
    allowed_roles: list[str] | tuple[str, ...],
    error_message: str = "해당 기능에 대한 접근 권한이 없습니다.",
) -> None:
    """로그인 및 역할 권한이 없으면 PermissionError 발생"""
    if not user or not isinstance(user, dict):
        raise PermissionError("로그인이 필요합니다.")
    if not check_permission(user, allowed_roles):
        raise PermissionError(error_message)