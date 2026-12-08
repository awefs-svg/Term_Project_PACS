from datetime import datetime
import re
import uuid
import firebase_admin
from firebase_admin import credentials, firestore
import streamlit as st
from timm import data

from backend.auth import require_permission, verify_reviewer_account

VALID_STATUSES = ("접수", "검토 중", "완료")
ALLOWED_STATUS_TRANSITIONS = {
    "접수": ["접수", "검토 중"],
    "검토 중": ["검토 중", "완료"],
    "완료": ["완료", "검토 중"],
}


def get_allowed_next_statuses(current_status: str) -> list[str]:
    """현재 검사 상태에서 허용되는 다음 상태 목록 반환 (#16)"""
    return list(ALLOWED_STATUS_TRANSITIONS.get(current_status or "접수", ["접수", "검토 중"]))


def _resolve_user(user: dict | None = None) -> dict | None:
    """명시적으로 전달된 사용자 또는 현재 로그인 세션 사용자 반환"""
    if user is not None:
        return user
    return st.session_state.get("user")


def _normalize_case_doc(doc_id: str, data: dict) -> dict:
    item = dict(data or {})
    item.setdefault("case_id", doc_id)
    item.setdefault("study_id", item.get("case_id", doc_id))
    item.setdefault("patient_id", "PAT-UNKNOWN")
    item.setdefault("registered_date", str(item.get("created_at", ""))[:10])
    item.setdefault("storage_dir", f"data/images/{item['study_id']}")
    item.setdefault("series", [])
    item.setdefault("processed_images", [])
    item.setdefault("processing_history", [])
    item.setdefault("ai_results", [])
    item.setdefault("assignment_history", [])
    item.setdefault("assigned_reviewer", None)
    item.setdefault("status", "접수")
    item.setdefault("report_version", 0)
    item.setdefault("latest_memo", "")
    return item

def build_summary_report_text(
    case_data: dict,
    latest_memo: str = "",
    status: str | None = None,
    reviewer: str | None = None,
) -> str:
    """검사 정보와 최근 메모 기반 요약 리포트 문자열 생성"""
    pid = case_data.get("patient_id", "PAT-UNKNOWN")
    sid = case_data.get("study_id") or case_data.get("case_id", "-")
    exam_type = case_data.get("exam_type", "-")
    cur_status = status or case_data.get("status", "접수")
    assigned = case_data.get("assigned_reviewer") or "미배정"
    final_reviewer = reviewer or case_data.get("reviewer") or "-"
    memo_text = (latest_memo or "").strip() or "등록된 판독 메모가 없습니다."
    return (
        f"[검토 요약 리포트]\n"
        f"- 환자 ID: {pid} / 검사 ID: {sid} ({exam_type})\n"
        f"- 진행 상태: {cur_status}\n"
        f"- 현재 배정 검토자: {assigned}\n"
        f"- 최종 상태 변경자: {final_reviewer}\n"
        f"- 최근 소견/메모: {memo_text}"
    )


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


def verify_case_access(
    case_id: str,
    user: dict | None = None,
    require_assigned_reviewer: bool = False,
) -> tuple:
    """검사별 공통 백엔드 접근 권한 검증 (#3, #16, #17)"""
    resolved_user = _resolve_user(user)
    require_permission(
        resolved_user,
        ["등록 담당자", "검토 담당자"],
        "검사 접근 권한이 없습니다.",
    )

    db = get_db()
    doc_ref = db.collection("cases").document(case_id)
    snap = doc_ref.get()
    if not snap.exists:
        raise ValueError("존재하지 않는 케이스입니다.")

    data = _normalize_case_doc(snap.id, snap.to_dict() or {})
    role = resolved_user["role"]
    user_email = (resolved_user.get("email") or "").strip().lower()
    assigned = (data.get("assigned_reviewer") or "").strip().lower()

    if role == "검토 담당자":
        if not assigned or assigned != user_email:
            raise PermissionError(
                "해당 검사에 대한 접근 권한이 없습니다. (배정된 검토 담당자만 접근 가능)"
            )
    elif require_assigned_reviewer:
        raise PermissionError("해당 작업은 배정된 검토 담당자만 수행할 수 있습니다.")

    return doc_ref, data


def get_case_by_id(case_id: str, user: dict | None = None) -> dict:
    """단일 검사 최신 정보 조회 (접근 권한 검증 포함)"""
    _, data = verify_case_access(case_id, user=user, require_assigned_reviewer=False)
    return data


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
        "assignment_history": [],
        "status": "접수",
        "uploader": user["email"].strip().lower(),
        "reviewer": None,
        "assigned_reviewer": None,
        "created_at": now_str,
    })


def record_processed_image(case_id: str, result_info: dict, user: dict | None = None):
    """검사 문서에 저장된 영상처리 결과 메타데이터를 누적 기록"""
    doc_ref, data = verify_case_access(case_id, user=user, require_assigned_reviewer=True)
    existing = list(data.get("processed_images") or [])
    existing.append(result_info)
    doc_ref.update({
        "processed_images": existing,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    return existing


def record_processing_history(case_id: str, history_item: dict, user: dict | None = None):
    """검사 문서에 상세 영상처리 및 변경 이력(#17) 누적 기록"""
    doc_ref, data = verify_case_access(case_id, user=user, require_assigned_reviewer=True)
    entry = dict(history_item)
    entry.setdefault("history_type", "OpenCV")
    history = list(data.get("processing_history") or [])
    history.append(entry)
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
    doc_ref, data = verify_case_access(case_id, user=user, require_assigned_reviewer=True)
    entry = dict(history_item)
    entry.setdefault("history_type", "OpenCV")

    existing_results = list(data.get("processed_images") or [])
    existing_history = list(data.get("processing_history") or [])
    existing_results.append(result_info)
    existing_history.append(entry)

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
    """#13 AI 모델 추론 결과 및 표준 분석 이력(#17)을 Firestore에 동시 기록"""
    resolved_user = _resolve_user(user)
    doc_ref, data = verify_case_access(case_id, user=resolved_user, require_assigned_reviewer=True)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    run_id = ai_result_info.get("run_id") or f"AI-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
    actor = (ai_result_info.get("actor") or resolved_user.get("email") or "").strip().lower()

    standardized_ai = {
        "run_id": run_id,
        "history_type": "AI",
        "analysis_type": ai_result_info.get("analysis_type", "AI Segmentation"),
        "case_id": case_id,
        "study_id": ai_result_info.get("study_id") or data.get("study_id", case_id),
        "patient_id": ai_result_info.get("patient_id") or data.get("patient_id", "PAT-UNKNOWN"),
        "study_uid": ai_result_info.get("study_uid", "N/A"),
        "series_uid": ai_result_info.get("series_uid", "N/A"),
        "sop_instance_uid": ai_result_info.get("sop_instance_uid", "N/A"),
        "slice_info": ai_result_info.get("slice_info", "N/A"),
        "model": ai_result_info.get("model_name") or ai_result_info.get("model", "UnknownModel"),
        "model_name": ai_result_info.get("model_name") or ai_result_info.get("model", "UnknownModel"),
        "model_version": ai_result_info.get("model_version", "v1.0"),
        "weights_id": ai_result_info.get("weights_id", "default"),
        "preprocess_config": dict(ai_result_info.get("preprocess_config") or {}),
        "inference_config": dict(ai_result_info.get("inference_config") or {}),
        "mask_path": ai_result_info.get("mask_path", ""),
        "overlay_path": ai_result_info.get("overlay_path", ""),
        "quant_metrics": dict(ai_result_info.get("quant_metrics") or {}),
        "actor": actor,
        "saved_at": ai_result_info.get("executed_at") or ai_result_info.get("saved_at") or now_str,
        "executed_at": ai_result_info.get("executed_at") or ai_result_info.get("saved_at") or now_str,
    }

    existing_ai = list(data.get("ai_results") or [])
    existing_ai.append(standardized_ai)

    existing_history = list(data.get("processing_history") or [])
    if history_item is not None:
        h_entry = {**standardized_ai, **history_item, "history_type": "AI"}
    else:
        h_entry = dict(standardized_ai)
    existing_history.append(h_entry)

    doc_ref.update({
        "ai_results": existing_ai,
        "processing_history": existing_history,
        "updated_at": now_str,
    })
    return existing_ai


def get_ai_analysis_history(case_id: str, user: dict | None = None) -> list[dict]:
    """특정 검사의 AI 분석 이력 조회 (최신순, 접근 권한 검증 포함)"""
    _, data = verify_case_access(case_id, user=user, require_assigned_reviewer=False)
    ai_list = list(data.get("ai_results") or [])
    return list(reversed(ai_list))


def get_processing_history(case_id: str, user: dict | None = None) -> list[dict]:
    """특정 검사의 영상처리 및 AI 분석 통합 이력 조회 (최신순, 접근 권한 검증 포함)"""
    _, data = verify_case_access(case_id, user=user, require_assigned_reviewer=False)
    history = list(data.get("processing_history") or [])
    return list(reversed(history))


def get_cases(
    keyword: str = "",
    status_filter: str = "전체",
    patient_filter: str = "전체",
    reviewer_email: str | None = None,
    user: dict | None = None,
) -> list[dict]:
    """케이스 목록 조회 및 환자/검색/상태 필터링 (역할별 백엔드 조회 범위 강제)"""
    resolved_user = _resolve_user(user)
    require_permission(
        resolved_user,
        ["등록 담당자", "검토 담당자"],
        "검사 목록 조회 권한이 없습니다.",
    )

    db = get_db()
    query = db.collection("cases")

    # 검토 담당자는 백엔드에서도 반드시 본인 배정 검사만 조회
    if resolved_user["role"] == "검토 담당자":
        target_reviewer = (resolved_user.get("email") or "").strip().lower()
        query = query.where(
            filter=firestore.FieldFilter("assigned_reviewer", "==", target_reviewer)
        )
    elif reviewer_email is not None:
        query = query.where(
            filter=firestore.FieldFilter("assigned_reviewer", "==", reviewer_email.strip().lower())
        )

    docs = query.stream()
    results = [_normalize_case_doc(doc.id, doc.to_dict() or {}) for doc in docs]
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
    """검토 담당자 배정 및 인계 (Firebase 실계정·역할 검증 + Transaction 원자적 기록)"""
    require_permission(
        user,
        ["등록 담당자", "검토 담당자"],
        "검토 담당자 배정 권한이 없습니다.",
    )

    db = get_db()
    clean_reviewer = verify_reviewer_account(reviewer_email)
    actor_email = (user.get("email") or "").strip().lower()
    actor_role = user["role"]
    doc_ref = db.collection("cases").document(case_id)

    @firestore.transactional
    def _assign_tx(transaction):
        snap = doc_ref.get(transaction=transaction)
        if not snap.exists:
            raise ValueError("존재하지 않는 케이스입니다.")

        data = snap.to_dict() or {}
        prev_reviewer = (data.get("assigned_reviewer") or "").strip().lower() or None

        # 검토 담당자는 본인에게 배정된 검사만 인계 가능
        if actor_role == "검토 담당자" and prev_reviewer != actor_email:
            raise PermissionError("자신에게 배정된 검사만 다른 검토 담당자에게 인계할 수 있습니다.")

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        assignment_history = list(data.get("assignment_history") or [])
        assignment_history.append({
            "previous_reviewer": prev_reviewer,
            "new_reviewer": clean_reviewer,
            "changed_by": actor_email,
            "changed_at": now_str,
        })

        # 인계/재배정 시 기존 검사 상태(status)는 유지
        transaction.update(doc_ref, {
            "assigned_reviewer": clean_reviewer,
            "assigned_by": actor_email,
            "assigned_at": now_str,
            "assignment_history": assignment_history,
            "updated_at": now_str,
        })

    _assign_tx(db.transaction())
    return clean_reviewer


def update_case_review(case_id: str, new_status: str, memo: str, user: dict):
    """검토 상태 변경 및 판독 메모 저장 (Firestore Transaction 기반 권한·전이 검증 및 일관성 보장)"""
    require_permission(
        user,
        ["검토 담당자"],
        "검토 상태 변경 및 메모 작성 권한이 없습니다. (검토 담당자 전용)",
    )

    clean_status = (new_status or "").strip()
    if clean_status not in VALID_STATUSES:
        raise ValueError(f"정의되지 않은 검사 상태입니다: {clean_status}")

    clean_memo = (memo or "").strip()
    actor_email = (user.get("email") or "").strip().lower()

    db = get_db()
    doc_ref = db.collection("cases").document(case_id)

    @firestore.transactional
    def _review_tx(transaction):
        snap = doc_ref.get(transaction=transaction)
        if not snap.exists:
            raise ValueError("존재하지 않는 케이스입니다.")

        data = snap.to_dict() or {}
        assigned = (data.get("assigned_reviewer") or "").strip().lower()
        if not assigned or assigned != actor_email:
            raise PermissionError(
                "현재 배정된 검토 담당자만 상태 변경 및 판독 메모를 저장할 수 있습니다."
            )

        current_status = data.get("status") or "접수"
        allowed_next = get_allowed_next_statuses(current_status)
        if clean_status not in allowed_next:
            raise ValueError(
                f"허용되지 않은 상태 변경입니다: '{current_status}' → '{clean_status}'"
            )

        if clean_status == current_status and not clean_memo:
            raise ValueError("상태를 변경하거나 검토 메모를 입력하세요.")

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        next_report_version = int(data.get("report_version") or 0) + 1
        effective_latest_memo = (
            f"{clean_memo} (작성자: {actor_email})"
            if clean_memo
            else (data.get("latest_memo") or "등록된 판독 메모가 없습니다.")
        )
        report_text = build_summary_report_text(
            data,
            latest_memo=effective_latest_memo,
            status=clean_status,
            reviewer=actor_email,
        )

        case_update_payload = {
            "status": clean_status,
            "reviewer": actor_email,
            "report_version": next_report_version,
            "latest_report_at": now_str,
            "updated_at": now_str,
        }
        if clean_memo:
            case_update_payload["latest_memo"] = effective_latest_memo

        transaction.update(doc_ref, case_update_payload)

        # 메모 없이 상태만 변경해도 변경 이력을 새 문서로 누적 저장 (기존 기록 덮어쓰기 방지)
        review_ref = doc_ref.collection("reviews").document()
        transaction.set(review_ref, {
            "memo": clean_memo,
            "author": actor_email,
            "previous_status": current_status,
            "status_at_time": clean_status,
            "status_changed": current_status != clean_status,
            "entry_type": "review" if clean_memo else "status_change",
            "created_at": now_str,
        })

        # 검토 당시의 요약 리포트 스냅샷을 reports 서브컬렉션에 버전별로 보존
        report_ref = doc_ref.collection("reports").document()
        transaction.set(report_ref, {
            "report_id": f"RPT-v{next_report_version}-{datetime.now().strftime('%Y%m%d%H%M%S')}",
            "version": next_report_version,
            "case_id": case_id,
            "patient_id": data.get("patient_id", "PAT-UNKNOWN"),
            "study_id": data.get("study_id", case_id),
            "exam_type": data.get("exam_type", "-"),
            "status_at_time": clean_status,
            "assigned_reviewer": data.get("assigned_reviewer") or "미배정",
            "reviewer_at_time": actor_email,
            "latest_memo": effective_latest_memo,
            "report_text": report_text,
            "author": actor_email,
            "trigger": "review_update",
            "created_at": now_str,
        })

        _review_tx(db.transaction())


def get_case_reviews(case_id: str, user: dict | None = None) -> list[dict]:
    """특정 케이스의 검토 메모 및 상태 변경 이력 조회 (최신순, 접근 권한 검증 포함)"""
    doc_ref, _ = verify_case_access(case_id, user=user, require_assigned_reviewer=False)
    docs = (
        doc_ref.collection("reviews")
        .order_by("created_at", direction=firestore.Query.DESCENDING)
        .stream()
    )
    return [d.to_dict() for d in docs]

def save_case_report(
    case_id: str,
    report_text: str,
    user: dict,
    latest_memo: str = "",
) -> dict:
    """현재 요약 리포트 스냅샷을 Firestore에 새 버전으로 저장"""
    require_permission(
        user,
        ["검토 담당자"],
        "요약 리포트 저장 권한이 없습니다. (검토 담당자 전용)",
    )

    clean_report = (report_text or "").strip()
    if not clean_report:
        raise ValueError("저장할 요약 리포트 내용이 비어 있습니다.")

    actor_email = (user.get("email") or "").strip().lower()
    db = get_db()
    doc_ref = db.collection("cases").document(case_id)
    saved_report: dict = {}

    @firestore.transactional
    def _save_report_tx(transaction):
        snap = doc_ref.get(transaction=transaction)
        if not snap.exists:
            raise ValueError("존재하지 않는 케이스입니다.")

        data = snap.to_dict() or {}
        assigned = (data.get("assigned_reviewer") or "").strip().lower()
        if not assigned or assigned != actor_email:
            raise PermissionError("현재 배정된 검토 담당자만 요약 리포트를 저장할 수 있습니다.")

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        next_version = int(data.get("report_version") or 0) + 1
        report_doc = {
            "report_id": f"RPT-v{next_version}-{datetime.now().strftime('%Y%m%d%H%M%S')}",
            "version": next_version,
            "case_id": case_id,
            "patient_id": data.get("patient_id", "PAT-UNKNOWN"),
            "study_id": data.get("study_id", case_id),
            "exam_type": data.get("exam_type", "-"),
            "status_at_time": data.get("status") or "접수",
            "assigned_reviewer": data.get("assigned_reviewer") or "미배정",
            "reviewer_at_time": data.get("reviewer") or actor_email,
            "latest_memo": (latest_memo or "").strip() or data.get("latest_memo") or "등록된 판독 메모가 없습니다.",
            "report_text": clean_report,
            "author": actor_email,
            "trigger": "manual_save",
            "created_at": now_str,
        }

        report_ref = doc_ref.collection("reports").document()
        transaction.set(report_ref, report_doc)
        transaction.update(doc_ref, {
            "report_version": next_version,
            "latest_report_at": now_str,
            "updated_at": now_str,
        })
        saved_report.update(report_doc)

    _save_report_tx(db.transaction())
    return saved_report


def get_case_reports(case_id: str, user: dict | None = None) -> list[dict]:
    """특정 케이스의 저장된 요약 리포트 버전 목록 조회 (최신 버전순, 접근 권한 검증 포함)"""
    doc_ref, _ = verify_case_access(case_id, user=user, require_assigned_reviewer=False)
    reports = [d.to_dict() for d in doc_ref.collection("reports").stream()]
    reports.sort(
        key=lambda item: (int(item.get("version") or 0), str(item.get("created_at") or "")),
        reverse=True,
    )
    return reports