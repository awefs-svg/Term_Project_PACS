import time
import tomllib
import firebase_admin

from pathlib import Path
from firebase_admin import credentials, firestore
from google.auth.transport.requests import Request


# Firebase 설정 파일 불러오기
ROOT_DIR = Path(__file__).resolve().parent.parent
SECRETS_PATH = ROOT_DIR / ".streamlit" / "secrets.toml"

with open(SECRETS_PATH, "rb") as f:
    secrets = tomllib.load(f)

service_account = secrets["firebase_service_account"]

try:
    # (1) Firebase 초기화
    print("[1] Firebase 초기화 시작", flush=True)

    cred = credentials.Certificate(service_account)
    firebase_admin.initialize_app(cred)

    print("Firebase 초기화 성공")
    print("프로젝트 ID:", service_account["project_id"])

    # (2) 서비스 계정 인증
    print("\n[2] 서비스 계정 인증 시작", flush=True)

    start = time.perf_counter()

    google_cred = cred.get_credential()
    google_cred.refresh(Request())

    print("서비스 계정 인증 성공")
    print("소요 시간:", time.perf_counter() - start)

    # (3) Firestore 클라이언트 생성
    print("\n[3] Firestore 연결 준비", flush=True)

    db = firestore.client()

    print("Firestore 클라이언트 생성 성공")

    # (4) 단일 문서 조회
    print("\n[4] 단일 문서 조회 시작", flush=True)

    start = time.perf_counter()

    doc = db.collection("cases").document(
        "CASE-2026-001"
    ).get(retry=None, timeout=10)

    print("문서 존재 여부:", doc.exists)
    print("소요 시간:", time.perf_counter() - start)

    # (5) 전체 검사 목록 조회
    print("\n[5] 전체 검사 목록 조회 시작", flush=True)

    start = time.perf_counter()

    docs = db.collection("cases").order_by(
        "created_at",
        direction=firestore.Query.DESCENDING
    ).stream(retry=None, timeout=10)

    count = 0

    for doc in docs:
        print("검사 ID:", doc.id)
        count += 1

    print("전체 검사 개수:", count)
    print("소요 시간:", time.perf_counter() - start)

    print("\nFirestore 조회 테스트 완료")

except Exception as e:
    print("\n테스트 실패")
    print("오류 유형:", type(e).__name__)
    print("오류 메시지:", str(e))