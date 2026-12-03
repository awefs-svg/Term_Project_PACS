from datetime import datetime
import re
import firebase_admin
from firebase_admin import credentials, firestore
import streamlit as st

from backend.auth import is_valid_reviewer, require_permission


def _resolve_user(user: dict | None = None) -> dict | None:
    """명시적으로 전달된 사용자 또는 현재 로그인 세션 사용자 반환"""
    if user is not None:
        return user
    return st.session_state.get("user")


def get_db():
    """Firebase Admin SDK 초기화 및 Firestore 클라이언트 반환"""
    try:
        if not firebase_admin._apps:
            if "firebase_service_account" not in st.secrets:
                raise RuntimeError(
                    "Firebase 서비스 계정 설정(firebase_service_account)이 누락되었습니다. "
                    ".streamlit/secrets.toml 파일을 확인하세요."
                )
            cred_dict = dict(st.secrets["firebase_service_account"])
            cred = credentials.Certificate(cred_dict)
            firebase_admin.initialize_app(cred)
        return firestore.client()
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"Firestore 연결 및 초기화에 실패했습니다: {e}") from e


def create_case(
    case_id: str,
    exam_type: str,
    image_path: str,
    user: dict,
    patient_id: str = "",
    study_id: str = "",
    registered_date: str = "",
    storage_dir: str = "",
    series: list[dict] | None = None,
):
    """신규 모의 케이스 등록 (등록 담당자 권한 필요)"""
    require_permission(
        user,
        ["등록 담당자"],
        "케이스 등록 권한이 없습니다. (등록 담당자 전용)",
    )

    clean_case_id = (case_id or "").strip()
    clean_study_id = (study_id or clean_case_id).strip()
    clean_patient_id = (patient_id or "").strip()
    clean_exam_type = (exam_type or "").strip()
    clean_reg_date = (registered_date or datetime.now().strftime("%Y-%m-%d")).strip()
    clean_storage_dir = (storage_dir or f"data/images/{clean_study_id}").strip()

    if not clean_patient_id or not clean_case_id or not clean_exam_type:
        raise ValueError("환자 ID, 검사 ID, 검사 구분을 모두 입력하세요.")

    id_pattern = r"^[A-Za-z0-9_-]+$"
    if not re.match(id_pattern, clean_patient_id):
        raise ValueError("환자 ID는 영문, 숫자, 하이픈(-), 언더바(_)만 사용할 수 있습니다.")
    if not re.match(id_pattern, clean_case_id):
        raise ValueError("검사 ID는 영문, 숫자, 하이픈(-), 언더바(_)만 사용할 수 있습니다.")
    if not re.match(id_pattern, clean_study_id):
        raise ValueError("검사 ID는 영문, 숫자, 하이픈(-), 언더바(_)만 사용할 수 있습니다.")

    db = get_db()
    doc_ref = db.collection("cases").document(clean_case_id)
    if doc_ref.get().exists:
        raise ValueError(f"이미 존재하는 검사/케이스 ID입니다: {clean_case_id}")

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    doc_ref.set({
        "case_id": clean_case_id,
        "study_id": clean_study_id,
        "patient_id": clean_patient_id,
        "exam_type": clean_exam_type,
        "registered_date": clean_reg_date,
        "image_path": image_path,
        "storage_dir": clean_storage_dir,
        "series": series or [],
        "processed_images": [],
        "processing_history": [],
        "ai_results": [],
        "status": "접수",  # 접수 -> 검토 중 -> 완료
        "uploader": user["email"],
        "reviewer": None,
        "assigned_reviewer": None,
        "created_at": now_str,
    })


def record_processed_image(case_id: str, result_info: dict, user: dict | None = None):
    """검사 문서에 저장된 영상처리 결과 메타데이터를 누적 기록"""
    require_permission(
        _resolve_user(user),
        ["검토 담당자"],
        "영상처리 결과 저장 권한이 없습니다. (검토 담당자 전용)",
    )

    db = get_db()
    doc_ref = db.collection("cases").document(case_id)
    snap = doc_ref.get()
    if not snap.exists:
        raise ValueError("존재하지 않는 케이스입니다.")

    data = snap.to_dict() or {}
    existing = list(data.get("processed_images") or [])
    existing.append(result_info)
    doc_ref.update({
        "processed_images": existing,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    return existing


def record_processing_history(case_id: str, history_item: dict, user: dict | None = None):
    """검사 문서에 상세 영상처리 및 변경 이력(#17) 누적 기록"""
    require_permission(
        _resolve_user(user),
        ["검토 담당자"],
        "영상처리 이력 기록 권한이 없습니다. (검토 담당자 전용)",
    )

    db = get_db()
    doc_ref = db.collection("cases").document(case_id)
    snap = doc_ref.get()
    if not snap.exists:
        raise ValueError("존재하지 않는 케이스입니다.")

    data = snap.to_dict() or {}
    history = list(data.get("processing_history") or [])
    history.append(history_item)
    doc_ref.update({
        "processing_history": history,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    return history

def record_processing_result_and_history(
    case_id: str,
    result_info: dict,
    history_item: dict,
    user: dict | None = None,
) -> tuple[list[dict], list[dict]]:
    """영상처리 결과와 변경 이력을 단일 Firestore 업데이트로 동시 기록 (#15, #17)"""
    require_permission(
        _resolve_user(user),
        ["검토 담당자"],
        "영상처리 결과 및 이력 저장 권한이 없습니다. (검토 담당자 전용)",
    )

    db = get_db()
    doc_ref = db.collection("cases").document(case_id)
    snap = doc_ref.get()
    if not snap.exists:
        raise ValueError("존재하지 않는 케이스입니다.")

    data = snap.to_dict() or {}
    existing_results = list(data.get("processed_images") or [])
    existing_history = list(data.get("processing_history") or [])
    existing_results.append(result_info)
    existing_history.append(history_item)

    doc_ref.update({
        "processed_images": existing_results,
        "processing_history": existing_history,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    return existing_results, existing_history


def record_ai_analysis_result(
    case_id: str,
    ai_result_info: dict,
    history_item: dict | None = None,
    user: dict | None = None,
) -> list[dict]:
    """#13 AI 분석 결과(마스크·Overlay 경로 및 메타데이터)를 Firestore에 기록 (#15)"""
    require_permission(
        _resolve_user(user),
        ["검토 담당자"],
        "AI 분석 결과 저장 권한이 없습니다. (검토 담당자 전용)",
    )

    db = get_db()
    doc_ref = db.collection("cases").document(case_id)
    snap = doc_ref.get()
    if not snap.exists:
        raise ValueError("존재하지 않는 케이스입니다.")

    data = snap.to_dict() or {}
    existing_ai = list(data.get("ai_results") or [])
    existing_ai.append(ai_result_info)

    update_payload = {
        "ai_results": existing_ai,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if history_item is not None:
        existing_history = list(data.get("processing_history") or [])
        existing_history.append(history_item)
        update_payload["processing_history"] = existing_history

    doc_ref.update(update_payload)
    return existing_ai

def get_processing_history(case_id: str, user: dict | None = None) -> list[dict]:
    """특정 검사의 영상처리 이력 조회 (최신순 정렬)"""
    require_permission(
        _resolve_user(user),
        ["등록 담당자", "검토 담당자"],
        "영상처리 이력 조회 권한이 없습니다.",
    )

    db = get_db()
    doc_ref = db.collection("cases").document(case_id)
    snap = doc_ref.get()
    if not snap.exists:
        return []
    data = snap.to_dict() or {}
    history = list(data.get("processing_history") or [])
    return list(reversed(history))


def get_cases(
    keyword: str = "",
    status_filter: str = "전체",
    patient_filter: str = "전체",
    reviewer_email: str | None = None,
    user: dict | None = None,
) -> list[dict]:
    """케이스 목록 조회 및 환자/검색/상태 필터링"""
    require_permission(
        _resolve_user(user),
        ["등록 담당자", "검토 담당자"],
        "검사 목록 조회 권한이 없습니다.",
    )

    db = get_db()
    query = db.collection("cases")

    # 검토 담당자에게 배정된 검사만 조회
    if reviewer_email is not None:
        query = query.where(
            filter=firestore.FieldFilter("assigned_reviewer", "==", reviewer_email.strip().lower())
        )

    docs = query.stream()
    results = []

    for doc in docs:
        item = doc.to_dict()
        item.setdefault("case_id", doc.id)
        item.setdefault("study_id", item.get("case_id", doc.id))
        item.setdefault("patient_id", "PAT-UNKNOWN")
        item.setdefault("registered_date", str(item.get("created_at", ""))[:10])
        item.setdefault("storage_dir", f"data/images/{item['study_id']}")
        item.setdefault("series", [])
        item.setdefault("processed_images", [])
        item.setdefault("processing_history", [])
        item.setdefault("ai_results", [])
        item.setdefault("assigned_reviewer", None)

        results.append(item)

    results.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
    return filter_cases(results, keyword, status_filter, patient_filter)


def filter_cases(
    cases: list[dict],
    keyword: str = "",
    status_filter: str = "전체",
    patient_filter: str = "전체",
) -> list[dict]:
    """조회된 케이스 목록에서 환자/검색/상태 필터링"""
    results = []
    kw = keyword.strip().lower()
    for item in cases:
        if status_filter != "전체" and item.get("status") != status_filter:
            continue
        if patient_filter != "전체" and item.get("patient_id") != patient_filter:
            continue
        if kw:
            haystack = " ".join([
                str(item.get("patient_id", "")),
                str(item.get("study_id", "")),
                str(item.get("case_id", "")),
                str(item.get("exam_type", "")),
                str(item.get("registered_date", "")),
                str(item.get("assigned_reviewer") or ""),
            ]).lower()
            if kw not in haystack:
                continue

        results.append(item)
    return results


def assign_case_reviewer(case_id: str, reviewer_email: str, user: dict):
    """검토 담당자 배정 (등록 담당자 또는 검토 담당자 권한 및 실제 검토 담당자 계정 확인)"""
    require_permission(
        user,
        ["등록 담당자", "검토 담당자"],
        "검토 담당자 배정 권한이 없습니다.",
    )

    clean_reviewer = (reviewer_email or "").strip().lower()
    if not clean_reviewer:
        raise ValueError("배정할 검토 담당자 이메일을 입력하세요.")
    if not is_valid_reviewer(clean_reviewer):
        raise ValueError(f"등록된 검토 담당자 계정이 아닙니다: {clean_reviewer}")

    db = get_db()
    doc_ref = db.collection("cases").document(case_id)
    snap = doc_ref.get()
    if not snap.exists:
        raise ValueError("존재하지 않는 케이스입니다.")

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    doc_ref.update({
        "assigned_reviewer": clean_reviewer,
        "assigned_by": user.get("email", ""),
        "assigned_at": now_str,
        "updated_at": now_str,
    })
    return clean_reviewer


def update_case_review(case_id: str, new_status: str, memo: str, user: dict):
    """검토 상태 변경 및 판독 메모 저장 (검토 담당자 권한 및 상태 전이 규칙 검증)"""
    require_permission(
        user,
        ["검토 담당자"],
        "검토 상태 변경 및 메모 작성 권한이 없습니다. (검토 담당자 전용)",
    )

    db = get_db()
    doc_ref = db.collection("cases").document(case_id)
    snap = doc_ref.get()
    if not snap.exists:
        raise ValueError("존재하지 않는 케이스입니다.")

    current_status = snap.to_dict().get("status")
    # 상태 전이 규칙: 완료된 건은 '검토 중(재검토)'으로만 전환 가능
    if current_status == "완료" and new_status == "접수":
        raise ValueError("완료된 케이스는 접수 상태로 되돌릴 수 없습니다.")

    doc_ref.update({
        "status": new_status,
        "reviewer": user["email"],
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })

    clean_memo = (memo or "").strip()
    if clean_memo:
        db.collection("cases").document(case_id).collection("reviews").add({
            "memo": clean_memo,
            "author": user["email"],
            "status_at_time": new_status,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })


def get_case_reviews(case_id: str, user: dict | None = None) -> list[dict]:
    """특정 케이스의 검토 메모 및 이력 조회"""
    require_permission(
        _resolve_user(user),
        ["등록 담당자", "검토 담당자"],
        "검토 이력 조회 권한이 없습니다.",
    )

    db = get_db()
    docs = (
        db.collection("cases")
        .document(case_id)
        .collection("reviews")
        .order_by("created_at", direction=firestore.Query.DESCENDING)
        .stream()
    )
    return [d.to_dict() for d in docs]