import cv2
import streamlit as st

from views.review_report import ( show_processing_history, 
                                 show_review_report )
from views.review_ai import show_ai_analysis
from views.review_analysis import ( show_image_analysis,
                                   extract_dicom_uid, )

from imaging.interactive_viewer import show_interactive_viewer

from imaging.drag_drop import ( encode_thumbnail, 
                               show_draggable_thumbnails, show_drop_target, )

from backend.firestore_db import (
    get_case_by_id,
    get_cases,
    filter_cases,
)

from views.common import (
    decode_image,
    resolve_storage_path,
    show_metadata,
    to_storage_posix,
)

# 영상 뷰어 및 워크리스트 높이
PANEL_HEIGHT = 600
IMAGE_HEIGHT = 280
DROP_HEIGHT = 520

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
        scale = st.session_state[f"{viewer_key}_zoom"]
        st.caption(f"확대 배율: {scale:.2f}x")
        return image_data
    # 검사별 위젯 구분
    case_id = image_data["case_id"]
    key = f"{viewer_key}_{case_id}"

    # 현재 뷰어에 등록된 CT 시리즈
    series_index = image_data.get("series_index", 0)
    scale = st.session_state[f"{viewer_key}_zoom"]
    st.caption(f"Series {series_index + 1}"
               f"({len(series[series_index]['slice_paths'])}장) | "
               f"확대 배율: {scale:.2f}x")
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
                label_visibility="collapsed",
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

# 하단 분석 및 검토 메뉴 변경
def select_review_menu(menu):
    if st.session_state.get("review_menu") == menu:
        st.session_state.review_menu = None
    else:
        st.session_state.review_menu = menu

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

# 영상 및 판독 정보 초기화
def reset_review_state():
    st.session_state.review_menu = "analysis"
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

# 선택한 뷰어 영상 닫기
def close_viewer(viewer_key):
    st.session_state[f"{viewer_key}_image"] = None
    st.session_state[f"{viewer_key}_zoom"] = 1.0
    set_windowing(viewer_key, None, None)
    if viewer_key == "current":
        st.session_state.selected_case = None
        st.session_state.replay_state = None
        st.session_state.roi_image_key = None
        st.session_state.ai_analysis = None
    if st.session_state.active_viewer == viewer_key:
        st.session_state.viewer_mode = "none"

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

# 검토 담당자 전용 화면
def show_review(user):
    if user["role"] != "검토 담당자":
        st.error("검토 권한이 없습니다.")
        return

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
    toolbar1, toolbar2 = st.columns([6, 1])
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
        with st.container(horizontal=True, horizontal_alignment="right"):
            st.button("전체 영상 닫기", key="close_all_viewer", on_click=reset_review_state,)

    # 공통 영상 조작 도구
    active = st.session_state.active_viewer
    zoom_key = f"{active}_zoom"
    has_image = st.session_state[f"{active}_image"] is not None

    tool1, tool2, tool3, tool4, tool5 = st.columns(5)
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

    # 현재 영상 디코딩 결과 초기화
    current_decoded = None

    # 활성 뷰어 테두리 스타일
    active = st.session_state.active_viewer
    st.markdown(
        f"""
        <style>
        .st-key-current_viewer, .st-key-previous_viewer {{
            border: 1px solid #808080;
            border-radius: 8px;
            padding :8px;
        }}
        [data-stale="true"] {{
            opacity: hidden !important;
        }}
        .st-key-current_viewer [data-testid="stVerticalBlock"],
        .st-key-previous_viewer [data-testid="stVerticalBlock"] {{
            gap: 0.25rem;
        }}
        .block-container {{
            padding-top: 4rem;
            padding-bottom: 1rem;
            padding-left: 2rem;
            padding-right: 2rem;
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
        current, previous = st.columns(2)

        # 현재 영상 뷰어
        with current:
            with st.container(key="current_viewer", height = PANEL_HEIGHT):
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
                        # 영상 표시 위치 확보
                        image_slot = st.empty()
                        # 슬라이스 선택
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
                        # 슬라이스 선택 UI 위에 영상 표시
                        with image_slot.container():
                            show_interactive_viewer(image=image, scale=scale,
                                                    height=IMAGE_HEIGHT,pan_enabled=(
                                                        st.session_state.viewer_mode == "pan"
                                                        and st.session_state.active_viewer == "current"
                                                    ), )
                        show_metadata(metadata)
                    except Exception as e:
                        st.session_state.current_image = None
                        st.session_state.selected_case = None
                        st.session_state.replay_state = None
                        st.session_state.current_zoom = 1.0
                        current_decoded = None
                        st.error(f"영상 표시 오류: {e}")

                    st.button("현재 영상 닫기", key="close_current_viewer",
                                on_click=close_viewer, args=("current",), width="stretch",)

        # 과거 영상 뷰어
        with previous:
            with st.container(key="previous_viewer", height = PANEL_HEIGHT):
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
                        # 영상 표시 위치 확보
                        image_slot = st.empty()
                        # 슬라이스 선택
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
                        with image_slot.container():
                            show_interactive_viewer(
                                image=image,
                                scale=scale,
                                height=IMAGE_HEIGHT,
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
                    st.button("과거 영상 닫기", key="close_previous_viewer",
                               on_click=close_viewer, args=("previous", ), width="stretch", )

    # 오른쪽 : 환자 및 검사 워크리스트 (Firestore 연동)
    with worklist.container(height=PANEL_HEIGHT, border=False):
        st.subheader("나의 검토 워크리스트")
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
                "검사 선택", options=list(case_options.keys()), index = None, placeholder="검사를 선택하세요.",
                format_func=lambda cid:(f"{case_options[cid]['patient_id']} | {cid}"),
                key="worklist_selected_case",
            )
            # 선택한 검사만 표시
            selected_cases = []
            if selected_case_id is not None:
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
                    st.caption(f"상태: {case['status']} | 등록일: {reg_date}")
                    st.caption(f"검토 담당자: {assigned_rev} | 처리 결과: {len(proc_list)}건")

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

    # 하단 분석 및 검토 메뉴
    st.divider()

    # 영상처리 및 ROI 기본 활성화
    if "review_menu" not in st.session_state:
        st.session_state.review_menu = "analysis"
    menu = st.session_state.review_menu
    m1, m2, m3, m4 = st.columns(4)
    
    m1.button( "영상처리 및 ROI", icon=":material/tune:", key="review_menu_analysis",
              width="stretch", type="primary" if menu == "analysis" else "secondary",
              on_click=select_review_menu, args=("analysis",), )

    m2.button( "AI 분석", icon=":material/psychology:", key="review_menu_ai",
                width="stretch", type="primary" if menu == "ai" else "secondary",
                on_click=select_review_menu, args=("ai",), )

    m3.button( "검토 및 판독", icon=":material/assignment:", key="review_menu_report",
                width="stretch", type="primary" if menu == "report" else "secondary",
                on_click=select_review_menu, args=("report",), )

    m4.button( "분석 이력", icon=":material/history:", key="review_menu_history",
                width="stretch", type="primary" if menu == "history" else "secondary",
                on_click=select_review_menu, args=("history",), )

    # 현재 영상 UID 확인
    dicom_uid = None
    if current_decoded is not None and st.session_state.current_image is not None:
        current_image = st.session_state.current_image
        _, _, metadata = current_decoded

        dicom_uid = extract_dicom_uid( metadata, 
                                      current_image["raw"], current_image["filename"],)
        # 분석 대상 영상 변경 확인
        roi_image_key = ( current_image["case_id"],
                         current_image.get("selected_path"), )
        if st.session_state.get("roi_image_key") != roi_image_key:
            st.session_state.roi_image_key = roi_image_key
            st.session_state.replay_state = None
            st.session_state.replay_nonce = (st.session_state.get("replay_nonce", 0) +1)
    # 선택된 메뉴만 표시
    menu_content = st.empty()
    menu_content.empty()
    with menu_content.container():
        if menu == "analysis":
            show_image_analysis(user, current_decoded)
        elif menu == "ai":
            show_ai_analysis(user)
        elif menu == "report":
            show_review_report(user, reset_review_state)
        elif menu == "history":
            if dicom_uid is not None:
                show_processing_history(user, dicom_uid, load_image_file, set_windowing,)
            else:
                st.info("현재 영상을 불러오면 분석 이력을 조회할 수 있습니다.")
        else:
            st.caption("사용할 분석 및 검토 기능을 선택하세요.")