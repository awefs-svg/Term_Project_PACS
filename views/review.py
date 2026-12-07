from datetime import datetime
import hashlib
from pathlib import Path
import uuid
import cv2
import numpy as np
import streamlit as st

from imaging.roi_analysis import(
    extract_roi, calculate_roi_status,
    analyze_hu_roi, calculate_roi_area,
)

from ai_classifier import analyze_hemorrhage

from imaging.interactive_viewer import show_interactive_viewer

from imaging.drag_drop import ( encode_thumbnail, 
                               show_draggable_thumbnails, show_drop_target, )

from backend.firestore_db import (
    assign_case_reviewer,
    get_allowed_next_statuses,
    get_case_by_id,
    get_case_reviews,
    get_cases,
    filter_cases,
    get_processing_history,
    record_processing_result_and_history,
    update_case_review,
    record_ai_analysis_result,
)

from views.common import (
    _safe_slug,
    cleanup_created_paths,
    decode_image,
    decode_dicom,
    get_study_storage_dir,
    resolve_storage_path,
    show_metadata,
    to_storage_posix,
)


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
    return to_storage_posix(out_path)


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

# 영상 파일 조회 및 유효성 검증
def load_image_file(file_path):
    if not file_path:
        raise ValueError("영상 파일 경로가 없습니다.")
    path = resolve_storage_path(file_path)
    if not path.is_file():
        raise FileNotFoundError("영상 파일을 찾을 수 없습니다.")
    raw = path.read_bytes()

    # 영상 디코딩 가능 여부 확인
    decode_image(raw, path.name)
    return {"raw":raw, "filename": path.name, "selected_path":to_storage_posix(path), }

# 의료영상 썸네일 생성
@st.cache_data(max_entries=1024, show_spinner=False)
def create_thumbnail(raw, filename):
    image, channels, metadata = decode_image(raw,filename)
    h, w = image.shape[:2]
    scale = 120 / max(h,w)

    thumbnail = cv2.resize(image,(max(1, int(w*scale)), max(1, int(h * scale))),
                           interpolation=cv2.INTER_AREA,)
    return thumbnail, channels

# CT 시리즈 선택 및 슬라이스 탐색
def select_ct_slice(image_data, viewer_key):
    series = image_data.get("series") or []
    # 일반 이미지 및 기존 단일 영상
    if not series:
        return image_data
    # 검사별 위젯 구분
    case_id = image_data["case_id"]
    key = f"{viewer_key}_{case_id}"

    # 현재 뷰어에 등록된 CT 시리즈
    series_index = image_data.get("series_index", 0)
    st.caption(f"Series {series_index + 1}"
               f"({len(series[series_index]['slice_paths'])}장)")
    slice_paths = series[series_index]["slice_paths"]
    if not slice_paths:
        raise ValueError("선택한 시리즈에 영상이 없습니다.")

    # 슬라이스 선택
    slice_key = f"{key}_slice_{series_index}"
    if slice_key not in st.session_state:
        st.session_state[slice_key] = 1
    if len(slice_paths) > 1:
        index = st.slider(
                "슬라이스 선택",
                min_value = 1,
                max_value = len(slice_paths),
                key=slice_key,
            ) - 1
    else:
        index = 0

    # 선택한 DICOM 영상 경로 (환경 호환 경로 해석)
    path = resolve_storage_path(slice_paths[index])
    selected_path = to_storage_posix(path)

    # 동일한 영상이면 기존 데이터 재사용
    if image_data.get("selected_path") == selected_path:
        return image_data

    if not path.exists():
        raise FileNotFoundError(f"선택한 슬라이스 파일을 찾을 수 없습니다: {slice_paths[index]}")

    # 새로운 영상 파일 읽기
    slice_data = load_image_file(selected_path)
    return {
        **image_data,
        **slice_data,
    }


# 활성 뷰어 변경
def select_viewer(viewer_key):
    st.session_state.active_viewer = viewer_key

# windowing 설정
def set_windowing(viewer_key, ww, wl):
    if ww is None or wl is None:
        ww, wl = None, None
    st.session_state[f"{viewer_key}_ww"] = ww
    st.session_state[f"{viewer_key}_wl"] = wl

# windowing 설정 UI
def show_windowing(viewer_key):
    ww_key = f"{viewer_key}_ww"
    wl_key = f"{viewer_key}_wl"
    if ww_key not in st.session_state:
        set_windowing(viewer_key, 80, 40)
    st.markdown("**window / Level 설정**")
    p1, p2, p3 = st.columns(3)
    p1.button("Brain", key=f"{viewer_key}_brain",on_click=set_windowing,
              args=(viewer_key, 80, 40), width="stretch")
    p2.button("Bone", key=f"{viewer_key}_bone",on_click=set_windowing,
              args=(viewer_key, 2000, 500), width="stretch")
    p3.button("초기화", key=f"{viewer_key}_window_reset", on_click=set_windowing,
              args=(viewer_key, None, None), width="stretch")

    if st.session_state[ww_key] is None:
        st.info("기본 영상 표시 방식이 적용되었습니다.")
        if st.button("사용자 지정", key=f"{viewer_key}_custom"):
            set_windowing(viewer_key, 80, 40)
            st.rerun()
        return
    st.session_state[f"_{ww_key}"] = st.session_state[ww_key]
    st.session_state[f"_{wl_key}"] = st.session_state[wl_key]
    st.slider("Window Width(WW)", min_value=1, max_value=4000, key=f"_{ww_key}"
    ,on_change=lambda: st.session_state.update({ww_key: st.session_state[f"_{ww_key}"]}))
    st.slider("Window Level(WL)", min_value=-1000, max_value=2000, key=f"_{wl_key}"
    ,on_change=lambda: st.session_state.update({wl_key: st.session_state[f"_{wl_key}"]}))

# 영상처리 알고리즘 적용
def apply_image_algorithm(bgr: np.ndarray, algo: str, params: dict) -> np.ndarray:
    if algo == "CLAHE":
        try:
            clip_limit = float(params["clip_limit"])
            grid = int(params["tile_grid"])
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError("CLAHE Clip Limit과 Tile Grid Size 값이 올바르지 않습니다.") from e

        if clip_limit < 0.5 or clip_limit > 8.0:
            raise ValueError("Clip Limit은 0.5~8.0 범위여야 합니다.")
        if grid < 2 or grid > 16:
            raise ValueError("Tile Grid Size는 2~16 범위여야 합니다.")

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=(grid, grid),
        )
        enhanced = clahe.apply(gray)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    if algo == "Gaussian":
        try:
            k = int(params["ksize"])
            sigma = float(params["sigma"])
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError("Gaussian Blur 커널 크기와 Sigma 값이 올바르지 않습니다.") from e

        if k < 1 or k > 21:
            raise ValueError("커널 크기는 1~21 범위여야 합니다.")
        if k % 2 == 0:
            k = min(k + 1, 21)
        if sigma <= 0.0 or sigma > 10.0:
            raise ValueError("Sigma는 0보다 크고 10.0 이하의 값이어야 합니다.")

        return cv2.GaussianBlur(bgr, (k, k), sigmaX=sigma)
    if algo == "Canny":
        try:
            th1 = int(params["th1"])
            th2 = int(params["th2"])
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError("Canny 임계값(Low/High)이 올바르지 않습니다.") from e

        if th1 < 0 or th1 > 255 or th2 < 0 or th2 > 255:
            raise ValueError("Canny 임계값은 0~255 범위여야 합니다.")
        if th1 >= th2:
            raise ValueError("Low Threshold는 High Threshold보다 작아야 합니다.")

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(
            gray,
            threshold1=th1,
            threshold2=th2,
        )
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)


# 영상처리를 위한 BGR 영상 변환
def to_bgr(image, channels):
    if channels == "GRAY":
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image.copy()

# 영상 및 판독 정보 초기화
def reset_review_state():
    st.session_state.ai_analysis = None
    st.session_state.current_image = None
    st.session_state.previous_image = None
    st.session_state.selected_case = None
    st.session_state.replay_state = None
    st.session_state.roi_image_key = None

    st.session_state.current_zoom = 1.0
    st.session_state.previous_zoom = 1.0
    st.session_state.active_viewer = "current"
    st.session_state.viewer_mode = "none"

    # windowing 설정 초기화
    set_windowing("current", None, None)
    set_windowing("previous", None, None)

# 선택한 CT 시리즈를 뷰어에 표시
def open_series(case, series_index, viewer_key, slice_index = None):
    cid = case["case_id"]
    pid = case["patient_id"]
    series_list =  case["series"]
    slice_paths = series_list[series_index]["slice_paths"]

    # 시리즈 내부 영상 확인
    if not slice_paths:
        raise ValueError("선택한 시리즈에 영상이 없습니다.")
    # 슬라이스가 지정되지 않으면 중앙 영상 선택
    if slice_index is None:
        slice_index = len(slice_paths) // 2
    # 슬라이스 범위 확인
    if not 0 <= slice_index < len(slice_paths):
        raise ValueError("잘못된 슬라이스 번호입니다.")
    image_data = load_image_file(slice_paths[slice_index])

    # 서로 다른 환자의 영상 비교 제한
    if viewer_key == "previous":
        current_image = st.session_state.current_image
        if current_image is not None:
            if current_image.get("patient_id") != pid:
                raise ValueError("동일 환자의 검사 영상만 비교할 수 있습니다.")
    else:
        previous_image = st.session_state.previous_image
        if previous_image is not None:
            if previous_image.get("patient_id") != pid:
                st.session_state.previous_image = None                        
                st.session_state.previous_zoom = 1.0
        st.session_state.selected_case = case
        st.session_state.replay_state = None

    # 선택한 영상 저장
    st.session_state[f"{viewer_key}_image"] = {
        **image_data, "case_id":cid,
        "patient_id": pid, "series":series_list,
        "series_index": series_index,
    }
    # 시리즈 및 슬라이스 선택 상태 저장
    key = f"{viewer_key}_{cid}"
    st.session_state[f"{key}_slice_{series_index}"] = slice_index + 1
    st.session_state[f"{viewer_key}_zoom"] = 1.0
    st.session_state.active_viewer = viewer_key
    st.session_state.viewer_mode = "none"

    # windowing 초기화
    set_windowing(viewer_key, None, None)

# 일반 단일 영상을 뷰어에 표시
def open_single_image(case, viewer_key):
    cid = case["case_id"]
    pid = case["patient_id"]
    image_data = load_image_file(case.get("image_path"))
    # 동일 환자 비교 제한
    if viewer_key == "previous":
        current_image = st.session_state.current_image
        if current_image is not None:
            if current_image.get("patient_id") != pid:
                raise ValueError("동일 환자의 검사 영상만 비교할 수 있습니다.")
    else:
        previous_image = st.session_state.previous_image
        if previous_image is not None:
            if previous_image.get("patient_id") != pid:
                st.session_state.previous_image = None
                st.session_state.previous_zoom = 1.0
        st.session_state.selected_case = case
        st.session_state.replay_state = None
    st.session_state[f"{viewer_key}_image"] = {
        **image_data,
        "case_id": cid,
        "patient_id": pid,
    }
    st.session_state[f"{viewer_key}_zoom"] = 1.0
    st.session_state.active_viewer = viewer_key
    st.session_state.viewer_mode = "none"

    # windowing 초기화
    set_windowing(viewer_key, None, None)

# Drop된 영상 정보에 따라 영상 조회
def open_dropped_image(case, payload, viewer_key):
    series_index = payload.get("series_index")
    slice_index = payload.get("slice_index")
    if series_index is None:
        open_single_image(case, viewer_key)
    else:
        open_series(case, series_index, viewer_key, slice_index,)

# 시리즈 선택 버튼 콜백
def select_series(case, series_index, viewer_key, slice_index = None):
    try:
        open_series(case,series_index, viewer_key, slice_index)
        st.session_state.series_error = None
    except Exception as e:
        st.session_state.series_error = str(e)

# AI 뇌출혈 분석
def show_ai_analysis(user):
    st.subheader("AI 뇌출혈 분석")
    current = st.session_state.current_image

    # CT 시리즈 선택 여부 확인
    if not current or not current.get("series"):
        st.info("현재 뷰어에 CT 시리즈를 불러와 주세요.")
        st.session_state.ai_analysis = None
        return
    case_id = current["case_id"]
    series_index = current["series_index"]

    # 검사 접근 권한 및 시리즈 확인
    try:
        case = get_case_by_id(case_id, user=user)
        slice_paths = case["series"][series_index]["slice_paths"]
    except Exception as e:
        st.session_state.ai_analysis = None
        st.error(f"검사 조회 실패: {e}")
        return
    analysis_key = (case_id, series_index, tuple(slice_paths))

    # 다른 시리즈 선택 시 기존 결과 초기화
    saved = st.session_state.get("ai_analysis")
    if saved and saved["key"] != analysis_key:
        st.session_state.ai_analysis = None
    # AI 분석 실행
    if st.button("AI 분석 실행", key="run_ai_classification",
                 type = "primary", width="stretch", icon=":material/neurology:"):
        st.session_state.ai_analysis = None
        try:
            paths = [resolve_storage_path(path) for path in slice_paths]
            with st.spinner("AI 뇌출혈 분석 중"):
                analysis = analyze_hemorrhage(paths)

            st.session_state.ai_analysis = {"key": analysis_key, "analysis": analysis,
                                            "saved": False, "executed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
        except Exception as e:
            st.error(f"AI 분석 실패: {e}")
    # 분석 결과 출력
    saved = st.session_state.get("ai_analysis")
    if saved:
        analysis = saved["analysis"]
        results = analysis["results"]
        st.metric("전체 뇌출혈 예측 점수", f"{results['any']['score']:.2%}")

        if results["any"]["suspected"]:
            st.warning("모델 분류 기준: 출혈 의심")
        else:
            st.info("모델 분류 기준: 출혈 의심 기준 미만")
        
        for label, result in results.items():
            if label != "any":
                st.progress(result["score"],
                            text=f"{label}: {result['score']:.2%}")
        st.caption(f"모델: {analysis['model']}")
        st.caption(f"분석 영상: {analysis['slice_count']}장")
        st.caption(f"분석 시간: {analysis['inference_time']:.2f}초")

        # AI 분석 결과 Firestore 저장
        if st.button("AI 분석 결과 저장", key="save_ai_classification",
                     icon=":material/save:", width="stretch", disabled=saved.get("saved", False)):
            try:
                ai_result_info ={ "analysis_type" : "AI Classification",
                                 "model_name":analysis["model"],
                                 "weights_id": "best_resnet50.pth",
                                 "study_id": case.get("study_id", case_id),
                                 "patient_id": case["patient_id"],
                                 "study_uid": analysis["study_uid"],
                                 "series_uid": analysis["series_uid"],
                                 "slice_info": f"Series {series_index + 1} (전체 {analysis['slice_count']}장)",
                                 "preprocess_config": {"channel_order": ["Bony","Subdural","Brain"],
                                                       "brain":[40, 80],
                                                       "subdural":[75, 215],
                                                       "bony": [600, 2800], "image_size": 512},
                                 "inference_config": {"threshold": analysis["threshold"],
                                                      "activation":"sigmoid", "aggregation": "max"},
                                 "quant_metrics": {"results": analysis["results"], "series_index": series_index,
                                                   "slice_count": analysis["slice_count"], "inference_time": analysis["inference_time"]},
                                 "actor": user["email"], "executed_at": saved["executed_at"] }
                record_ai_analysis_result(case_id, ai_result_info, user=user)
                saved["saved"] = True
                st.session_state.ai_analysis = saved
                st.rerun()
            except Exception as e:
                st.error(f"AI 분석 결과 저장 실패: {e}")
        if saved.get("saved", False):
            st.success("AI 분석 결과가 저장되었습니다.")

# 검토 담당자 전용 화면
def show_review(user):
    if user["role"] != "검토 담당자":
        st.error("검토 권한이 없습니다.")
        return
    st.subheader("의료영상 조회 및 검토")

    # 이전 실행에서 전달된 Drop 이벤트 처리
    pending_drop = st.session_state.pop("pending_drop", None)
    if pending_drop is not None:
        try:
            dropped_case = get_case_by_id(pending_drop["case"]["case_id"], user=user)
            open_dropped_image(
                dropped_case,
                pending_drop["payload"],
                pending_drop["viewer_key"],
            )
        except Exception as e:
            st.error(f"영상 조회 실패: {e}")

    # 시리즈 조회 오류 표시
    if st.session_state.get("series_error"):
        st.warning(st.session_state.pop("series_error"))

    # 선택된 검사의 최신 배정 권한 재확인 (타인 재배정 등으로 권한 회수 시 화면 초기화)
    if st.session_state.selected_case is not None:
        sel_cid = st.session_state.selected_case.get("case_id")
        if sel_cid:
            try:
                st.session_state.selected_case = get_case_by_id(sel_cid, user=user)
            except (PermissionError, ValueError) as e:
                reset_review_state()
                st.warning(f"선택된 검사의 접근 권한이 변경되어 화면을 초기화했습니다: {e}")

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
            reset_review_state()
            st.rerun()

    # 공통 영상 조작 도구
    active = st.session_state.active_viewer
    zoom_key = f"{active}_zoom"
    has_image = st.session_state[f"{active}_image"] is not None

    tool1, tool2, tool3, tool4, tool5, tool6 = st.columns(6)
    with tool1:
        if st.button(
            "확대",
            icon=":material/zoom_in:",
            width="stretch",
            disabled=not has_image,
        ):
            st.session_state[zoom_key] = min(3.0, round(st.session_state[zoom_key] + 0.1, 2))

    with tool2:
        if st.button(
            "축소",
            icon=":material/zoom_out:",
            width="stretch",
            disabled=not has_image,
        ):
            st.session_state[zoom_key] = max(0.5, round(st.session_state[zoom_key] - 0.1, 2))

    with tool3:
        if st.button(
            "이동",
            icon=":material/pan_tool:",
            width="stretch",
            disabled=not has_image,
            type="primary" if st.session_state.viewer_mode == "pan" else "secondary",
        ):
            if st.session_state.viewer_mode == "pan":
                st.session_state.viewer_mode = "none"
            else:
                st.session_state.viewer_mode = "pan"
            st.rerun()

    with tool4:
        active_image = st.session_state[f"{active}_image"]
        is_dicom=(active_image is not None and active_image["filename"].lower().endswith(".dcm"))
        if st.button("WW/WL", icon=":material/brightness_6:", 
                     width="stretch",disabled=not is_dicom, type="primary" if st.session_state.viewer_mode == "window" else "secondary"):
            if st.session_state.viewer_mode == "window":
                st.session_state.viewer_mode = "none"
            else:
                st.session_state.viewer_mode = "window"
            st.rerun()

    with tool5:
        st.link_button("ROI", "#roi-analysis", icon=":material/crop_free:", 
                     width="stretch",disabled=st.session_state.current_image is None,)

    with tool6:
        if st.button(
            "초기화",
            icon=":material/restart_alt:",
            width="stretch",
            disabled=not has_image,
        ):
            st.session_state[zoom_key] = 1.0
            st.session_state.viewer_mode = "none"
            
            # 활성 뷰어 Windowing 초기화
            set_windowing(active, None, None)
            
            st.rerun()
    # 활성 뷰어 windowing 설정
    if st.session_state.viewer_mode == "window" and is_dicom:
        show_windowing(active)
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
    viewer, worklist = st.columns([2, 1])

    # 왼쪽 : 영상 조회 화면
    with viewer:
        st.subheader("영상 뷰어")
        current, previous = st.columns(2)

        # 현재 영상 뷰어
        with current:
            with st.container(key="current_viewer"):
                st.button(
                    "현재 영상",
                    key="select_current_viewer",
                    on_click=select_viewer,
                    args=("current",),
                    type="primary" if st.session_state.active_viewer == "current" else "secondary",
                    width="stretch",
                )
                current_drop = None
                if st.session_state.current_image is None:
                    current_drop = show_drop_target("current")
                else:
                    try:
                        st.session_state.current_image = select_ct_slice(
                            st.session_state.current_image,
                            "current",
                        )
                        current_decoded = decode_image(
                            st.session_state.current_image["raw"],
                            st.session_state.current_image["filename"],
                            st.session_state.get("current_ww"),
                            st.session_state.get("current_wl"),
                        )

                        image, channels, metadata = current_decoded

                        # 현재 영상 확대 및 축소 및 이동
                        scale = st.session_state.current_zoom
                        st.caption(f"확대 배율: {scale:.2f}x")

                        show_interactive_viewer(
                            image=image,
                            scale=scale,
                            pan_enabled=(
                                st.session_state.viewer_mode == "pan"
                                and st.session_state.active_viewer == "current"
                            ),
                        )

                        show_metadata(metadata)
                    except Exception as e:
                        st.session_state.current_image = None
                        st.session_state.selected_case = None
                        st.session_state.replay_state = None
                        st.session_state.current_zoom = 1.0
                        current_decoded = None
                        st.error(f"영상 표시 오류: {e}")

                    if st.button("현재 영상 닫기"):
                        st.session_state.current_image = None
                        st.session_state.current_zoom = 1.0
                        st.session_state.selected_case = None
                        st.session_state.replay_state = None
                        st.session_state.roi_image_key = None

                        set_windowing("current", None, None)
                        if st.session_state.active_viewer == "current":
                            st.session_state.viewer_mode = "none"
                        st.rerun()

        # 과거 영상 뷰어
        with previous:
            with st.container(key="previous_viewer"):
                st.button(
                    "과거 영상",
                    key="select_previous_viewer",
                    on_click=select_viewer,
                    args=("previous",),
                    type="primary" if st.session_state.active_viewer == "previous" else "secondary",
                    width="stretch",
                )
                previous_drop = None

                if st.session_state.previous_image is None:
                    previous_drop = show_drop_target("previous")
                else:
                    try:
                        st.session_state.previous_image = select_ct_slice(
                            st.session_state.previous_image,
                            "previous",
                        )
                        previous_decoded = decode_image(
                            st.session_state.previous_image["raw"],
                            st.session_state.previous_image["filename"],
                            st.session_state.get("previous_ww"),
                            st.session_state.get("previous_wl")
                        )
                        image, channels, metadata = previous_decoded

                        # 과거 영상 확대 및 축소
                        scale = st.session_state.previous_zoom
                        st.caption(f"확대 배율: {scale:.2f}x")
                        show_interactive_viewer(
                            image=image,
                            scale=scale,
                            pan_enabled=(
                                st.session_state.viewer_mode == "pan"
                                and st.session_state.active_viewer == "previous"
                            ),
                        )
                        show_metadata(metadata)
                    except Exception as e:
                        st.session_state.previous_image = None
                        st.session_state.previous_zoom = 1.0
                        st.error(f"영상 표시 오류: {e}")
                    if st.button("과거 영상 닫기"):
                        st.session_state.previous_image = None
                        st.session_state.previous_zoom = 1.0
                        set_windowing("previous", None, None)

                        if st.session_state.active_viewer == "previous":
                            st.session_state.viewer_mode = "none"
                        st.rerun()

    # 오른쪽 : 환자 및 검사 워크리스트 (Firestore 연동)
    with worklist:
        st.subheader("나의 검토 워크리스트")
        st.caption("배정된 환자 및 검사 목록")

        try:
            all_cases = get_cases(
                keyword="",
                status_filter="전체",
                patient_filter="전체",
                reviewer_email=user["email"],
            )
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
            selected_patient = st.selectbox(
                "환자 선택 (환자별 검사 조회)",
                patient_options,
                key="review_patient_filter",
                on_change=reset_review_state,
            )
        with f_col2:
            status_filter = st.selectbox("상태 필터", ["전체", "접수", "검토 중", "완료"])

        search = st.text_input(
            "환자 ID / 검사 ID / 검사 정보 검색",
            placeholder="예: PAT-001, STUDY-2026-001, Brain CT",
        )

        try:
            cases = filter_cases(
                all_cases,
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
            if not all_cases:
                st.info("현재 배정된 검사가 없습니다.")
            else:
                st.info("검색 조건에 맞는 검사가 없습니다.")
        else:
            # 조회 가능한 검사 목록
            case_options = {case["case_id"]:case for case in cases}
            # 워크리스트에서 검사 선택
            selected_case_id = st.selectbox(
                "검사 선택", options=list(case_options.keys()),
                format_func=lambda cid:(f"{case_options[cid]['patient_id']} | {cid}"),
                key="worklist_selected_case",
            )
            # 선택한 검사만 표시
            selected_cases = [case_options[selected_case_id]]
            for idx, case in enumerate(selected_cases):
                cid = case.get("case_id", f"CASE-{idx}")
                pid = case.get("patient_id", "PAT-UNKNOWN")
                sid = case.get("study_id", cid)
                reg_date = case.get("registered_date", str(case.get("created_at", ""))[:10])
                proc_list = case.get("processed_images") or []
                assigned_rev = case.get("assigned_reviewer") or "미배정"

                with st.container(border=True):
                    st.markdown(f"**환자 {pid}**")
                    st.write(f"검사 {sid} | {case['exam_type']}")
                    st.caption(f"상태: {case['status']}")
                    st.caption(f"등록일: {reg_date}")
                    st.caption(f"검토 담당자: {assigned_rev}")
                    st.caption(f"저장된 처리 결과: {len(proc_list)}건")

                    # CT 시리즈 및 슬라이스 썸네일
                    series_list = case.get("series") or []
                    if series_list:
                        st.caption(f"CT 시리즈: {len(series_list)}개")
                        series_items=[]
                        # 시리즈별 대표 영상 생성
                        for s_idx, series_item in enumerate(series_list):
                            slice_paths = series_item.get("slice_paths") or []
                            if not slice_paths:
                                continue
                            try:
                                middle_index = len(slice_paths) // 2
                                path = resolve_storage_path(slice_paths[middle_index])
                                thumbnail, channels = create_thumbnail(path.read_bytes(), path.name,)
                                series_items.append({"image":encode_thumbnail(thumbnail),
                                                     "label":f"Series {s_idx + 1}({len(slice_paths)}장)",
                                                     "payload":{"case_id" : cid, "series_index":s_idx, "slice_index":middle_index,},})
                            except Exception as e:
                                st.caption(f"미리보기 생성 실패: {e}")
                        # 선택된 시리즈 저장
                        series_key = f"thumbnail_series_{cid}"
                        if series_key not in st.session_state:
                            st.session_state[series_key] = 0
                        # 대표 영상 가로 배치
                        result = show_draggable_thumbnails(series_items,key=f"series_thumbnails_{cid}"
                                                           , draggable=False, selected_index=st.session_state[series_key],)
                        if result.selected:
                            new_series = result.selected["series_index"]
                            if new_series != st.session_state[series_key]:
                                st.session_state[series_key] = new_series
                                st.rerun()
                        selected_series = st.session_state[series_key]
                        st.caption(f"Series {selected_series + 1} 개별 영상")

                        # 선택한 시리즈의 슬라이스 목록
                        slice_paths = series_list[selected_series].get("slice_paths") or []

                        # 페이지당 24장의 썸네일 표시 ( 슬라이스 썸네일 로딩을 최적화하기 위해 )
                        page_size = 24
                        total_slices = len(slice_paths)
                        total_pages = max(1, (total_slices + page_size - 1 ) // page_size )
                        page = st.number_input("썸네일 페이지", min_value=1, max_value=total_pages,
                                                value=1, step=1, key=f"thumbnail_page_{cid}_{selected_series}",)
                        start_idx = (page - 1) * page_size
                        end_idx = min(start_idx + page_size, total_slices)
                        st.caption(f"Slice {start_idx + 1} ~ {end_idx} / 전체 {total_slices}장"
                                   if total_slices else "슬라이스 없음")
                        slice_items = []
                    
                        for slice_idx in range(start_idx, end_idx):
                            file_path = slice_paths[slice_idx]
                            try:
                                path = resolve_storage_path(file_path)
                                thumbnail, channels = create_thumbnail(path.read_bytes(), path.name,)
                                slice_items.append({
                                    "image": encode_thumbnail(thumbnail),
                                    "label": f"Slice {slice_idx + 1}",
                                    "payload": {
                                        "case_id": cid,
                                        "series_index": selected_series,
                                        "slice_index": slice_idx, },
                                })
                            except Exception as e:
                                st.caption(f"슬라이스 생성 실패: {e}")
                        # 개별 슬라이스 가로 배치
                        show_draggable_thumbnails( slice_items,
                            key=f"slice_thumbnails_{cid}_{selected_series}",)
                    # 일반 단일 영상
                    else:
                        try:
                            path = resolve_storage_path(case.get("image_path"))
                            thumbnail, channels = create_thumbnail( path.read_bytes(), path.name, )
                            show_draggable_thumbnails([{
                                "image":encode_thumbnail(thumbnail),
                                "label": "단일 영상",
                                "payload":{"case_id" : cid,
                                           "series_index": None,
                                           "slice_index": None,},
                            }], key=f"single_thumbnail_{cid}",)
                        except Exception as e:
                            st.caption(f"미리보기 생성 실패 :{e}")

                    if proc_list:
                        with st.expander(f"저장된 처리 결과 보기 ({len(proc_list)}건)", expanded=False):
                            for p_idx, p_item in enumerate(reversed(proc_list)):
                                p_raw_path = p_item.get("path", "")
                                p_algo = p_item.get("algo", "RESULT")
                                p_saved_at = p_item.get("saved_at", "")
                                pc1, pc2 = st.columns([2.5, 1])
                                pc1.caption(f"`{p_algo}` · `{p_saved_at}` · `{p_raw_path}`")
                                
                                if pc2.button("뷰어 열기", key=f"open_proc_{cid}_{idx}_{p_idx}"):
                                    try:
                                        image_data = load_image_file(p_item.get("path"))

                                        # 다른 환자의 처리 결과를 열면 과거 영상 초기화
                                        previous_image = st.session_state.previous_image
                                        if previous_image is not None:
                                            if previous_image.get("patient_id") != pid:
                                                st.session_state.previous_image = None
                                                st.session_state.previous_zoom = 1.0
                                        st.session_state.current_image = {
                                            **image_data,
                                            "case_id":cid,
                                            "patient_id": pid,
                                        }
                                        st.session_state.selected_case = case
                                        st.session_state.replay_state = None
                                        st.session_state.current_zoom = 1.0
                                        set_windowing("current", None, None)
                                        st.rerun()
                                    except Exception as e:
                                        st.session_state.current_image = None
                                        st.session_state.selected_case = None
                                        st.session_state.replay_state = None
                                        st.session_state.current_zoom = 1.0
                                        current_decoded = None
                                        st.error(f"처리 결과 조회 실패: {e}")
                    ai_list = case.get("ai_results") or []
                    if ai_list:
                        with st.expander(f"저장된 AI 분석 결과 보기 ({len(ai_list)}건)", expanded=False):
                            for a_idx, a_item in enumerate(reversed(ai_list)):
                                # AI 출혈 분류 결과 조회
                                if a_item.get("analysis_type") == "AI Classification": 
                                    st.markdown(f"**{a_item.get('model_name', 'AI')}**")
                                    st.caption(f"분석 일시: {a_item.get('executed_at','-')}")
                                    st.caption(f"분석 대상: {a_item.get('slice_info', '-')}")

                                    metrics = a_item.get("quant_metrics", {})
                                    results = metrics.get("results", {})

                                    if "any" in results:
                                        st.metric("전체 뇌출혈 예측 점수", f"{results['any']['score']:.2%}")

                                        if results["any"]["suspected"]:
                                            st.warning("모델 분류 기준: 출혈 의심")
                                        else:
                                            st.info("모델 분류 기준: 출혈 의심 기준 미만")
                                    
                                    for label, result in results.items():
                                        if label != "any":
                                            st.progress( result["score"], text=f"{label}: {result['score']:.2%}")

                                    st.caption(f"분석 시간: {metrics.get('inference_time',0):.2f}초")
                                    st.divider()
                                    continue
                                
                                a_model = a_item.get("model", "AI")
                                a_saved_at = a_item.get("saved_at", "")
                                a_overlay_raw = a_item.get("overlay_path","")

                                ac1, ac2 = st.columns([2.5, 1])
                                ac1.caption(f"`{a_model}` · `{a_saved_at}` · `{a_overlay_raw}`")
                                try:
                                    a_overlay = resolve_storage_path(a_overlay_raw)
                                except Exception:
                                    a_overlay = None
                                if a_overlay is not None and a_overlay.is_file() and ac2.button("Overlay 보기", key=f"open_ai_{cid}_{idx}_{a_idx}"):
                                    try:
                                        image_data = load_image_file(a_overlay_raw)
                                        # 다른 환자의 영상을 열면 과거 영상 초기화
                                        previous_image = st.session_state.previous_image
                                        if previous_image is not None:
                                            if previous_image.get("patient_id") != pid:
                                                st.session_state.previous_image = None
                                                st.session_state.previous_zoom = 1.0
                                        st.session_state.current_image = {
                                            **image_data,
                                            "case_id": cid,
                                            "patient_id": pid,
                                        }
                                        st.session_state.selected_case = case
                                        st.session_state.replay_state = None
                                        st.session_state.current_zoom = 1.0
                                        set_windowing("current", None, None)
                                        st.rerun()
                                    except Exception as e:
                                        st.error(f"AI 분석 결과 읽기 실패: {e}")

        st.divider()

    # 왼쪽 하단 : 영상처리 및 ROI 분석

    # 현재 및 과거 뷰어의 Drop 이벤트 확인
    for viewer_key, drop_result in [("current",current_drop), ("previous", previous_drop),]:
        if drop_result is not None and drop_result.dropped:
            payload = drop_result.dropped
            dropped_case_id = payload.get("case_id")
            # 접근 가능한 검사 중 Drop된 검사 검색
            dropped_case = next((case for case in all_cases if case["case_id"] == dropped_case_id), None,)
            if dropped_case is None:
                st.error("조회할 수 없는 검사입니다.")
                continue
            st.session_state.pending_drop ={
                "case":dropped_case,
                "payload": payload,
                "viewer_key": viewer_key,
            }
            st.rerun()

    with viewer:
        show_ai_analysis(user)
        st.divider()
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

                # 분석 대상 영상 변경 확인
                roi_image_key = (st.session_state.current_image["case_id"],
                                 st.session_state.current_image.get("selected_path"),)
                if st.session_state.get("roi_image_key") != roi_image_key:
                    st.session_state.roi_image_key = roi_image_key
                    st.session_state.replay_state = None
                    st.session_state.replay_nonce = (st.session_state.get("replay_nonce", 0) + 1)
                replay = st.session_state.replay_state
                nonce = st.session_state.get("replay_nonce", 0)

                algo_options = ["CLAHE", "Gaussian", "Canny"]
                default_algo_idx = (
                    algo_options.index(replay["algo"])
                    if replay and replay.get("algo") in algo_options
                    else 0
                )
                algo = st.selectbox(
                    "영상처리 알고리즘",
                    algo_options,
                    index=default_algo_idx,
                    key=f"algo_sel_{nonce}",
                )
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
                        key=f"clahe_clip_{nonce}",
                    )
                    params["tile_grid"] = p2.slider(
                        "Tile Grid Size",
                        2,
                        16,
                        int(r_params.get("tile_grid", 8)),
                        2,
                        key=f"clahe_grid_{nonce}",
                    )

                elif algo == "Gaussian":
                    p1, p2 = st.columns(2)
                    params["ksize"] = p1.slider(
                        "커널 크기(홀수)",
                        1,
                        21,
                        int(r_params.get("ksize", 5)),
                        2,
                        key=f"gauss_ksize_{nonce}",
                    )
                    params["sigma"] = p2.slider(
                        "Sigma",
                        0.1,
                        10.0,
                        float(r_params.get("sigma", 1.0)),
                        0.1,
                        key=f"gauss_sigma_{nonce}",
                    )

                elif algo == "Canny":
                    p1, p2 = st.columns(2)
                    params["th1"] = p1.slider(
                        "임계값 1 (Low)",
                        0,
                        255,
                        int(r_params.get("th1", 50)),
                        5,
                        key=f"canny_th1_{nonce}",
                    )
                    params["th2"] = p2.slider(
                        "임계값 2 (High)",
                        0,
                        255,
                        int(r_params.get("th2", 150)),
                        5,
                        key=f"canny_th2_{nonce}",
                    )

                proc_error = None
                try:
                    processed_bgr = apply_image_algorithm(cur_bgr, algo, params)
                except ValueError as e:
                    proc_error = str(e)
                    processed_bgr = None
                    st.error(f"파라미터 오류: {proc_error}")

                img_col1, img_col2 = st.columns(2)
                with img_col1:
                    st.caption("원본 현재 영상")
                    st.image(cur_bgr, channels="BGR")
                with img_col2:
                    st.caption(f"처리 결과 ({algo})")
                    if processed_bgr is not None:
                        st.image(processed_bgr, channels="BGR")
                    else:
                        st.warning("유효한 파라미터를 설정하면 처리 결과가 표시됩니다.")

                st.markdown('<div id="roi-analysis"></div>', unsafe_allow_html=True)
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
                    key=f"roi_target_{nonce}",
                )
                roi_base_bgr = (
                    processed_bgr
                    if (roi_target == "처리 결과" and processed_bgr is not None)
                    else cur_bgr
                )

                r_roi = replay.get("roi", {}) if replay else {}
                def_rx = min(max(0, int(r_roi.get("x", w // 4))), w - 1)
                def_ry = min(max(0, int(r_roi.get("y", h // 4))), h - 1)
                def_rw = min(max(1, int(r_roi.get("width", max(1, w // 2)))), w - def_rx)
                def_rh = min(max(1, int(r_roi.get("height", max(1, h // 2)))), h - def_ry)

                roi_c1, roi_c2, roi_c3, roi_c4 = st.columns(4)
                rx = int(
                    roi_c1.number_input(
                        "ROI X", min_value=0, max_value=w - 1, value=def_rx, key=f"roi_x_{nonce}"
                    )
                )
                ry = int(
                    roi_c2.number_input(
                        "ROI Y", min_value=0, max_value=h - 1, value=def_ry, key=f"roi_y_{nonce}"
                    )
                )
                rw = int(
                    roi_c3.number_input(
                        "ROI 너비",
                        min_value=1,
                        max_value=w - rx,
                        value=min(def_rw, w - rx),
                        key=f"roi_w_{nonce}",
                    )
                )
                rh = int(
                    roi_c4.number_input(
                        "ROI 높이",
                        min_value=1,
                        max_value=h - ry,
                        value=min(def_rh, h - ry),
                        key=f"roi_h_{nonce}",
                    )
                )

                roi_vis = roi_base_bgr.copy()
                cv2.rectangle(roi_vis, (rx, ry), (rx + rw - 1, ry + rh - 1), (0, 255, 255), 2)
                roi_gray = cv2.cvtColor(extract_roi(roi_base_bgr, rx, ry, rw, rh), cv2.COLOR_BGR2GRAY)

                roi_stats = calculate_roi_status(roi_gray)

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("평균 밝기", f"{roi_stats['mean']:.1f}")
                m2.metric("분산", f"{roi_stats['var']:.1f}")
                m3.metric("표준 편차", f"{roi_stats['std']:.1f}")
                m4.metric("최솟값", f"{roi_stats['min']}")
                m5.metric("최댓값", f"{roi_stats['max']}")

# #11 Canny 경계 픽셀 정량 분석 (ROI 내부 경계 픽셀 수 및 비율)
                if algo == "Canny" and processed_bgr is not None:
                    canny_roi_gray = cv2.cvtColor(
                        processed_bgr[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2GRAY
                    )
                    total_roi_pixels = int(canny_roi_gray.size)
                    edge_pixel_count = int(np.count_nonzero(canny_roi_gray > 0))
                    edge_pixel_ratio = (
                        round((edge_pixel_count / total_roi_pixels) * 100.0, 2)
                        if total_roi_pixels > 0
                        else 0.0
                    )
                    roi_stats["roi_total_pixels"] = total_roi_pixels
                    roi_stats["edge_pixel_count"] = edge_pixel_count
                    roi_stats["edge_pixel_ratio"] = edge_pixel_ratio

                    e1, e2, e3 = st.columns(3)
                    e1.metric("ROI 전체 픽셀 수", f"{total_roi_pixels:,}")
                    e2.metric("검출 경계 픽셀 수", f"{edge_pixel_count:,}")
                    e3.metric("경계 픽셀 비율", f"{edge_pixel_ratio:.2f}%")
                    st.caption("※ 검출된 경계 픽셀 수가 많다는 이유만으로 검출 성능이 우수하다고 판단할 수 없습니다.")

                roi_view_col, hist_col = st.columns([1, 1.4])
                with roi_view_col:
                    st.caption(f"ROI 영역 표시 ({rw}x{rh})")
                    st.image(roi_vis, channels="BGR")
                with hist_col:
                    st.caption("ROI 픽셀 밝기 히스토그램 (0~255, 32구간)")
                    counts, _ = np.histogram(roi_gray, bins=32, range=(0, 256))
                    st.bar_chart(counts)
                # 원본 HU 기반 ROI 정량 분석
                hu_stats = None
                roi_area = None
                roi_total_pixels = rw * rh
                roi_valid_pixels = roi_total_pixels
                if metadata is not None:
                    st.divider()
                    st.markdown("**원본 HU 기반 ROI 정량 분석**")
                    dicom = decode_dicom(cur_raw)

                    hu_result = analyze_hu_roi( dicom["hu"], dicom["valid_mask"],
                                               rx, ry, rw, rh)
                    hu_stats = hu_result["stats"]
                    roi_total_pixels = hu_result["total_pixels"]
                    roi_valid_pixels = hu_result["valid_pixels"]

                    if hu_stats is not None:
                        h1, h2, h3 ,h4 ,h5 = st.columns(5)
                        h1.metric("평균 HU", hu_stats["mean"])
                        h2.metric("HU 분산", hu_stats["var"])
                        h3.metric("HU 표준편차", hu_stats["std"])
                        h4.metric("최소 HU", hu_stats["min"])
                        h5.metric("최대 HU", hu_stats["max"])

                        # Hu 히스토그램
                        counts, bins = np.histogram(hu_result["values"], bins = 32)
                        st.caption("원본 HU 히스토그램")
                        st.bar_chart({"HU": bins[:-1],
                                      "픽셀 수": counts}, x="HU", y="픽셀 수")
                    else:
                        st.warning("ROI 내부에 유효한 HU 픽셀이 없습니다.")

                    # ROI 면적 계산
                    roi_area = calculate_roi_area(roi_total_pixels,
                                                  metadata.get("pixel_spacing"))
                    a1, a2, a3 = st.columns(3)
                    a1.metric("전체 픽셀 수", roi_total_pixels)
                    a2.metric("유효 픽셀 수", roi_valid_pixels)

                    if roi_area is not None:
                        a3.metric("ROI 면적", f"{roi_area:.2f} mm²")
                    else:
                        a3.metric("ROI 면적", "측정 불가")
                    st.caption("원본 HU 통계는 WW/WL 설정의 영향을 받지 않습니다.")

                # 영상처리 전후 ROI 밝기 비교
                st.divider()
                st.markdown("**영상처리 전후 ROI 밝기 비교 (0~255)**")
                original_gray = cv2.cvtColor( extract_roi(cur_bgr, rx, ry, rw, rh),
                                             cv2.COLOR_BGR2GRAY)
                original_stats = calculate_roi_status(original_gray)
                processed_stats = None
                if processed_bgr is not None:
                    processed_gray = cv2.cvtColor(extract_roi(processed_bgr, rx, ry, rw, rh),
                                             cv2.COLOR_BGR2GRAY)
                    processed_stats = calculate_roi_status(processed_gray)
                    comparison =[]
                    for key, label in [ ("mean", "평균"), ("var", "분산"), ("std", "표준편차"),
                                       ("min", "최솟값"), ("max", "최댓값"),]:
                        comparison.append({"항목": label, "처리 전": original_stats[key],
                                           "처리 후": processed_stats[key], 
                                           "변화량": round(processed_stats[key]-original_stats[key],2),})
                    st.table(comparison)
                    # 처리 전후 히스토그램 비교
                    original_counts, bins = np.histogram(original_gray, bins=32, range=(0, 256))
                    processed_counts, _ = np.histogram(processed_gray, bins=32, range=(0,256))
                    
                    st.caption("처리 전후 밝기 히스토그램 비교")

                    st.bar_chart({"밝기": bins[:-1], "처리 전": original_counts,
                                  "처리 후": processed_counts,}, x="밝기", y=["처리 전", "처리 후"], stack=False)
                else:
                    st.info("유효한 영상처리 결과가 필요합니다.")

                # #15 & #17 영상처리 결과 저장 및 처리 이력 기록
                if st.session_state.selected_case is not None:
                    sel_case = st.session_state.selected_case
                    target_study_id = sel_case.get("study_id", sel_case["case_id"])
                    if st.button(
                        "처리 결과 저장 (검사 폴더 & DB 기록)",
                        disabled=processed_bgr is None,
                    ):
                        saved_file_path: Path | None = None
                        try:
                            saved_path = save_processed_image(target_study_id, algo, processed_bgr)
                            saved_file_path = resolve_storage_path(saved_path)
                            saved_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            run_id = f"RUN-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"

                            # 영상처리에 사용한 windowing 설정
                            windowing = {
                                "ww": st.session_state.get("current_ww") if metadata is not None else None,
                                "wl": st.session_state.get("current_wl") if metadata is not None else None,
                            }

                            # ROI 정량 분석 결과
                            roi_analysis = {
                                "hu_stats": hu_stats,
                                "original_stats": original_stats,
                                "processed_stats": processed_stats,
                                "total_pixels": roi_total_pixels,
                                "valid_pixels": roi_valid_pixels,
                                "area_mm2": roi_area,
                                "pixel_spacing": metadata.get("pixel_spacing") if metadata else None, 
                            }
                            result_info = {
                                "run_id": run_id,
                                "study_id": target_study_id,
                                "dicom_uid": dicom_uid,
                                "slice_number": slice_no,
                                "source_path": st.session_state.current_image.get("selected_path", ""),
                                "algo": algo,
                                "params": params,
                                "windowing": windowing,
                                "path": saved_path,
                                "saved_by": user["email"],
                                "saved_at": saved_at,
                            }
                            history_entry = {
                                "run_id": run_id,
                                "study_id": target_study_id,
                                "dicom_uid": dicom_uid,
                                "series_uid": metadata.get("series_uid") if metadata else None,
                                "sop_instance_uid": metadata.get("image_uid") if metadata else None,
                                "slice_number": slice_no,
                                "source_path": st.session_state.current_image.get("selected_path", ""),
                                "algo": algo,
                                "params": params,
                                "windowing": windowing,
                                "roi_target": roi_target,
                                "roi": {"x": rx, "y": ry, "width": rw, "height": rh},
                                "roi_stats": roi_stats,
                                "roi_analysis": roi_analysis,
                                "output_path": saved_path,
                                "actor": user["email"],
                                "executed_at": saved_at,
                            }
                            updated_list, updated_history = record_processing_result_and_history(
                                sel_case["case_id"],
                                result_info,
                                history_entry,
                                user=user,
                            )
                            st.session_state.selected_case["processed_images"] = updated_list
                            st.session_state.selected_case["processing_history"] = updated_history
                            st.success(
                                f"처리 결과 및 이력(`{run_id}`)이 저장되었습니다: `{saved_path}`"
                            )
                            st.rerun()
                        except Exception as e:
                            if saved_file_path is not None:
                                cleanup_created_paths([saved_file_path])
                            st.error(f"처리 결과 저장 오류: {e}")

                # #17 영상처리 및 변경 이력 조회 / 재현
                if st.session_state.selected_case is not None:
                    st.divider()
                    st.markdown("**영상처리 및 AI 분석 이력**")
                    sel_cid = st.session_state.selected_case["case_id"]
                    try:
                        history_items = get_processing_history(sel_cid, user=user)
                    except Exception as e:
                        st.error(f"이력 조회 오류: {e}")
                        history_items = []

                    hist_filter = st.radio(
                        "이력 유형 필터",
                        ["전체", "OpenCV 영상처리", "AI 분석"],
                        horizontal=True,
                        key=f"hist_filter_{sel_cid}",
                    )
                    if hist_filter == "OpenCV 영상처리":
                        filtered_history = [
                            h for h in history_items if h.get("history_type", "OpenCV") != "AI"
                        ]
                    elif hist_filter == "AI 분석":
                        filtered_history = [
                            h for h in history_items if h.get("history_type") == "AI"
                        ]
                    else:
                        filtered_history = history_items

                    if not filtered_history:
                        st.caption("조건에 맞는 이력이 없습니다.")
                    else:
                        for h_idx, h_item in enumerate(filtered_history):
                            r_id = h_item.get("run_id", f"RUN-{h_idx}")
                            is_ai = h_item.get("history_type") == "AI"
                            h_actor = h_item.get("actor", "-")
                            h_time = h_item.get("executed_at", "-")

                            with st.container(border=True):
                                if is_ai:
                                    st.caption("AI 분석")
                                    st.markdown(f"**{h_item.get('model_name', '-')}**")
                                    st.caption(f"실행자: {h_actor} | {h_time}")
                                    st.write(f"분석 대상: {h_item.get('slice_info', 'N/A')}")

                                    with st.expander("분석 상세 정보"):
                                        st.write(f"실행 ID: {r_id}")
                                        st.write(f"분석 유형: {h_item.get('analysis_type', '-')}")
                                        st.write(f"모델 버전: {h_item.get('model_version', '-')}")
                                        st.write(f"가중치: {h_item.get('weights_id', '-')}")
                                        st.write(f"Study UID: {h_item.get('study_uid', 'N/A')}")
                                        st.write(f"Series UID: {h_item.get('series_uid', 'N/A')}")
                                        st.write(f"SOP UID: {h_item.get('sop_instance_uid', 'N/A')}")
                                        st.write("전처리 설정", h_item.get("preprocess_config", {}))
                                        st.write("추론 설정", h_item.get("inference_config", {}))
                                        st.write("정량 결과", h_item.get("quant_metrics", {}))

                                    st.divider()

                                    # AI 출혈 분류 분석 이력 조회
                                    if h_item.get("analysis_type") == "AI Classification":
                                        metrics = h_item.get("quant_metrics", {})
                                        results = metrics.get("results", {})

                                        if "any" in results:
                                            st.metric("전체 뇌출혈 예측 점수", f"{results['any']['score']:.2%}")

                                            if results["any"]["suspected"]:
                                                st.warning("모델 분류 기준: 출혈 의심")
                                            else:
                                                st.info("모델 분류 기준: 출혈 의심 기준 미만")

                                        for label, result in results.items():
                                            if label != "any":
                                                st.progress(result["score"], text=f"{label}: {result['score']:.2%}")

                                        st.caption(f"분석 시간: {metrics.get('inference_time',0):.2f}초")
                                        continue

                                    ai_c1, ai_c2 = st.columns(2)
                                    for btn_col, label, path_key in [
                                        (ai_c1, "분할 마스크 보기", "mask_path"),
                                        (ai_c2, "Overlay 보기", "overlay_path"),
                                    ]:
                                        raw_p = h_item.get(path_key, "")
                                        target_f = None
                                        if raw_p:
                                            try:
                                                target_f = resolve_storage_path(raw_p)
                                            except Exception:
                                                target_f = None
                                        if (
                                            target_f
                                            and target_f.is_file()
                                            and btn_col.button(
                                                label, key=f"ai_{path_key}_{sel_cid}_{r_id}_{h_idx}"
                                            )
                                        ):
                                            try:
                                                image_data = load_image_file(raw_p)
                                                st.session_state.current_image = {
                                                    **image_data,
                                                    "case_id": sel_cid,
                                                    "patient_id": st.session_state.selected_case["patient_id"]
                                                    }
                                                st.session_state.replay_state = None
                                                st.session_state.current_zoom = 1.0
                                                set_windowing("current", None, None)
                                                st.rerun()
                                            except Exception as e:
                                                st.error(f"AI 분석 결과 조회 실패: {e}")
                                else:
                                    h_algo = h_item.get("algo", "-")
                                    h_params = h_item.get("params", {})
                                    h_windowing = h_item.get("windowing") or {}
                                    h_uid = h_item.get("dicom_uid", "N/A")
                                    h_slice = h_item.get("slice_number", "N/A")
                                    h_roi = h_item.get("roi", {})
                                    h_stats = h_item.get("roi_stats") or {}
                                    h_roi_analysis = h_item.get("roi_analysis") or {}
                                    h_out = h_item.get("output_path", "")
                                    st.caption("OpenCV 영상처리")
                                    st.markdown(f"**{h_algo}**")
                                    st.caption(f"실행자: {h_actor} | {h_time}")
                                    st.write(f"분석 대상: Slice {h_slice}")

                                    with st.expander("분석 상세 정보"):
                                        st.write(f"실행 ID: {r_id}")
                                        st.write(f"DICOM UID: {h_uid}")
                                        st.write("처리 설정", h_params)
                                        # windowing 설정 조회
                                        if h_windowing.get("ww") is not None:
                                            st.write(f"Window width: {h_windowing.get('ww')}")
                                            st.write(f"Window Level: {h_windowing.get('wl')}")
                                        else:
                                            st.caption("별도 windowing 설정 없음")
                                        st.write("ROI 영역", h_roi)
                                        st.write("ROI 통계", h_stats)
                                        # ROI 정량 분석 이력 조회
                                        if h_roi_analysis:
                                            st.write("원본 HU 통계", h_roi_analysis.get("hu_stats"))
                                            st.write("처리 전 밝기 통계", h_roi_analysis.get("original_stats"))
                                            st.write("처리 후 밝기 통계", h_roi_analysis.get("processed_stats"))
                                            st.write("전체 픽셀 수", h_roi_analysis.get("total_pixels"))
                                            st.write("유효 픽셀 수", h_roi_analysis.get("valid_pixels"))

                                            area = h_roi_analysis.get("area_mm2")
                                            if area is not None:
                                                st.write(f"ROI 면적: {area:.2f} mm²")
                                            else:
                                                st.caption("ROI 면적 측정 불가")
                                    st.divider()

                                    stat_c1, stat_c2 = st.columns(2)
                                    stat_c1.metric("평균", h_stats.get("mean", "-"))
                                    stat_c2.metric("표준편차", h_stats.get("std", "-"))
                                    b_col1, b_col2 = st.columns([1, 1])
                                    out_file = None
                                    if h_out:
                                        try:
                                            out_file = resolve_storage_path(h_out)
                                        except Exception:
                                            out_file = None
                                    if (
                                        out_file
                                        and out_file.is_file()
                                        and b_col1.button(
                                            "처리 결과 보기", key=f"hist_view_{sel_cid}_{r_id}_{h_idx}"
                                        )
                                    ):
                                        try:
                                            image_data = load_image_file(h_out)
                                            st.session_state.current_image = {
                                                **image_data,
                                                "case_id": sel_cid,
                                                "patient_id": st.session_state.selected_case["patient_id"]
                                            }
                                            st.session_state.replay_state = None
                                            st.session_state.current_zoom = 1.0
                                            set_windowing("current", None, None)
                                            st.rerun()
                                        except Exception as e:
                                            st.error(f"영상처리 결과 조회 실패: {e}")
                                    
                                    if b_col2.button(
                                        "설정 재현", key=f"hist_replay_{sel_cid}_{r_id}_{h_idx}"
                                    ):
                                        current_image = st.session_state.current_image
                                        # 기존 분석 대상 영상인지 확인
                                        if current_image is None or dicom_uid != h_uid:
                                            st.warning("기존 분석 대상 영상을 먼저 불러와주세요.")
                                        else:
                                            # 기존 Windowing 설정 복원
                                            set_windowing("current", h_windowing.get("ww"),h_windowing.get("wl"))
                                        
                                            st.session_state.replay_state = {
                                                "algo": h_algo,
                                                "params": h_params,
                                                "roi_target": h_item.get("roi_target", "처리 결과"),
                                                "roi": h_roi,
                                            }
                                            st.session_state.replay_nonce = (
                                                st.session_state.get("replay_nonce", 0) + 1
                                            )
                                            st.rerun()
    # 오른쪽 하단 : 검토 및 판독 관리
    with worklist:
        st.subheader("검토 및 판독 관리")
        if st.session_state.selected_case is None:
            st.info("워크리스트의 영상 썸네일을 현재 영상 뷰어에 끌어다 놓으면 검토 및 판독 기록을 관리할 수 있습니다. ")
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

                        # 다른 검토 담당자에게 인계한 경우
                        if saved_rev != user["email"]:
                            reset_review_state()
                        else:
                            st.session_state.selected_case["assigned_reviewer"] = saved_rev
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))

         # 2) 상태 변경 및 검토 메모 작성
            with st.container(border=True):
                st.markdown("**2. 상태 변경 및 판독 메모**")
                status_options = get_allowed_next_statuses(cur_status)
                default_idx = status_options.index(cur_status) if cur_status in status_options else 0
                next_status = st.selectbox(
                    "변경할 상태 (허용 전이만 표시)",
                    status_options,
                    index=default_idx,
                    key=f"status_sel_{cid}",
                )
                memo_input = st.text_area(
                    "검토 메모 / 요약 소견",
                    placeholder="영상 소견, 이상 유무, 영상처리/ROI 관찰 요약을 입력하세요. (상태만 변경 시 비워둘 수 있음)",
                    key=f"memo_area_{cid}",
                )

                if st.button("검토 상태 및 메모 저장", key=f"btn_save_rev_{cid}"):
                    try:
                        clean_memo = (memo_input or "").strip()
                        update_case_review(cid, next_status, clean_memo, user)
                        st.session_state.selected_case = get_case_by_id(cid, user=user)
                        st.success("검토 상태 및 판독 기록이 Firestore Transaction으로 저장되었습니다.")
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))

            # 3) 검토 기록 조회 및 요약 리포트
            try:
                reviews = get_case_reviews(cid, user=user)
            except Exception as e:
                st.error(f"검토 기록 조회 오류: {e}")
                reviews = []

            st.markdown("**3. 검토 기록 및 요약 리포트**")
            memo_entries = [r for r in reviews if (r.get("memo") or "").strip()]
            latest_memo = (
                f"{memo_entries[0]['memo']} (작성자: {memo_entries[0].get('author', '-')})"
                if memo_entries
                else "등록된 판독 메모가 없습니다."
            )
            report_text = (
                f"[검토 요약 리포트]\n"
                f"- 환자 ID: {pid} / 검사 ID: {sid} ({sel.get('exam_type', '-')})\n"
                f"- 진행 상태: {st.session_state.selected_case.get('status', cur_status)}\n"
                f"- 현재 배정 검토자: {st.session_state.selected_case.get('assigned_reviewer') or '미배정'}\n"
                f"- 최종 상태 변경자: {st.session_state.selected_case.get('reviewer') or '-'}\n"
                f"- 최근 소견/메모: {latest_memo}"
            )
            with st.expander("판독 요약 리포트 보기", expanded=False):
                st.code(report_text, language="text")

            if not reviews:
                st.caption("아직 저장된 검토 이력이 없습니다.")
            else:
                for r in reviews:
                    prev_s = r.get("previous_status")
                    cur_s = r.get("status_at_time", "-")
                    status_badge = f"{prev_s} → {cur_s}" if (prev_s and prev_s != cur_s) else cur_s
                    memo_txt = (r.get("memo") or "").strip() or "(메모 없이 상태만 변경)"
                    st.markdown(
                        f"- `[{r.get('created_at', '-')}]` **{r.get('author', '-')}** "
                        f"(`{status_badge}`): {memo_txt}"
                    )