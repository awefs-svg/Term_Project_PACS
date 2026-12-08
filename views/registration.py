from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import streamlit as st

from imaging.dicom_series import group_series, sorted_series

from backend.firestore_db import (
    create_case,
    get_db,
    get_cases,
    filter_cases,
    assign_case_reviewer,
)
from views.common import (
    cleanup_created_paths,
    decode_image,
    get_study_storage_dir,
    show_metadata,
    to_storage_posix,
)


# 다중 DICOM 영상 분류 및 저장 (실패 시 이번 작업에서 생성한 파일만 정리)
def save_dicom_series(files, study_dir: Path):
    series_info = []
    created_files: list[Path] = []
    created_dirs: list[Path] = []

    with TemporaryDirectory() as temp_dir:
        paths = []

        # 업로드한 영상을 임시 폴더에 저장 및 유효성 선검증
        for i, file in enumerate(files):
            raw_bytes = file.getvalue()
            if not raw_bytes:
                raise ValueError(f"비어 있는 DICOM 파일입니다: {file.name}")
            # 각 파일이 정상 DICOM인지 사전 확인
            decode_image(raw_bytes, file.name)
            path = Path(temp_dir) / f"{i:04d}.dcm"
            path.write_bytes(raw_bytes)
            paths.append(path)

        # CT 시리즈 분류 및 정렬
        grouped = group_series(paths)
        ordered_series = [(uid, sorted_series(series_paths)) for uid, series_paths in grouped.items()]

        if not ordered_series:
            raise ValueError("저장할 유효한 DICOM 시리즈가 없습니다.")

        # 동일한 검사에 속하는 영상인지 확인
        study_uids = {str(ds.StudyInstanceUID) for _, pairs in ordered_series for _, ds in pairs}
        if len(study_uids) != 1:
            raise ValueError("서로 다른 검사의 영상이 포함되어 있습니다.")

        # 시리즈별 원본 영상 저장
        try:
            series_root = study_dir / "series"
            if not series_root.exists():
                series_root.mkdir(parents=True, exist_ok=True)
                created_dirs.append(series_root)

            for series_number, (uid, pairs) in enumerate(ordered_series, start=1):
                series_dir = series_root / str(series_number)
                if not series_dir.exists():
                    series_dir.mkdir(parents=True, exist_ok=True)
                    created_dirs.append(series_dir)

                slice_paths = []
                for slice_number, (path, ds) in enumerate(pairs, start=1):
                    save_path = series_dir / f"{slice_number:04d}.dcm"
                    if save_path.exists():
                        raise FileExistsError(
                            f"기존 원본 영상과 경로가 충돌하여 덮어쓰기를 차단했습니다: {save_path.as_posix()}"
                        )
                    save_path.write_bytes(path.read_bytes())
                    created_files.append(save_path)
                    slice_paths.append(to_storage_posix(save_path))

                series_info.append(
                    {
                        "series_uid": uid,
                        "slice_count": len(slice_paths),
                        "slice_paths": slice_paths,
                    }
                )
        except Exception:
            cleanup_created_paths(created_files, created_dirs)
            raise

    return series_info, created_files, created_dirs


# 등록 담당자 전용 화면
def show_registration(user):
    if user["role"] != "등록 담당자":
        st.error("등록 권한이 없습니다.")
        return
    if "registration_version" not in st.session_state:
        st.session_state.registration_version = 0
    version = st.session_state.registration_version
    if st.session_state.pop("registration_success", False):
        st.success("환자 및 검사 영상 등록 완료")
    st.subheader("환자 및 검사 등록")
    register_col, preview_col = st.columns([1, 1])

    with register_col:
        st.subheader("신규 검사 등록")
        new_patient_id = st.text_input("모의 환자 ID", placeholder="예: PAT-001", key=f"reg_patient_{version}",)
        new_study_id = st.text_input("검사 ID", placeholder="예: STUDY-2026-001" , key=f"reg_study_{version}",)
        new_exam_type = st.text_input("검사 구분", placeholder="예: Brain CT (모의)", key=f"reg_exam_{version}",)
        new_reg_date = st.date_input("등록일", value=date.today(), key=f"reg_date_{version}",)
        files = st.file_uploader(
            "영상 업로드",
            type=["png", "jpg", "jpeg", "dcm"],
            accept_multiple_files=True,
            key=f"reg_files_{version}",
        )

        submitted = st.button(
            "검사 및 영상 등록",
            type="primary",
            width="stretch",
            disabled=not files,
        )

    with preview_col:
        st.subheader("업로드 영상 미리보기")
        if not files:
            st.info("등록할 영상을 업로드하세요.")
        else:
            # 업로드 파일 종류 확인
            is_dicom = all(file.name.lower().endswith(".dcm") for file in files)
            if not is_dicom and len(files) != 1:
                st.warning("일반 이미지는 한 장씩 등록하세요.")
            else:
                st.caption(f"선택한 영상: {len(files)}장")
                try:
                    # 대표 영상 디코딩
                    image, channels, metadata = decode_image(files[0].getvalue(), files[0].name)
                    # 대표 영상 미리보기
                    if channels == "GRAY":
                        st.image(image, width=320)
                    else:
                        st.image(image, channels="BGR", width=320)
                    # 영상 정보 표시
                    show_metadata(metadata)
                    st.caption(f"파일 형식: {Path(files[0].name).suffix.upper()}")
                    st.caption("등록 상태: 등록 대기")
                    st.success("대표 영상 확인 완료")

                    if submitted:
                        clean_patient = (new_patient_id or "").strip()
                        clean_study = (new_study_id or "").strip()
                        clean_exam = (new_exam_type or "").strip()
                        reg_date_str = new_reg_date.strftime("%Y-%m-%d")

                        if not clean_patient or not clean_study or not clean_exam:
                            raise ValueError("환자 ID, 검사 ID, 검사 구분을 모두 입력하세요.")

                        id_pattern = r"^[A-Za-z0-9_-]+$"
                        if not re.match(id_pattern, clean_patient):
                            raise ValueError(
                                "환자 ID는 영문, 숫자, 하이픈(-), 언더바(_)만 사용할 수 있습니다."
                            )
                        if not re.match(id_pattern, clean_study):
                            raise ValueError(
                                "검사 ID는 영문, 숫자, 하이픈(-), 언더바(_)만 사용할 수 있습니다."
                            )

                        if user["role"] != "등록 담당자":
                            raise PermissionError("등록 권한이 없습니다.")

                        # 중복 검사 ID 사전 차단 (기존 파일 및 DB 보호)
                        if get_db().collection("cases").document(clean_study).get().exists:
                            raise ValueError("이미 존재하는 검사 ID 입니다.")

                        study_dir = get_study_storage_dir(clean_study, create=False)
                        study_dir_created = not study_dir.exists()
                        if study_dir_created:
                            study_dir.mkdir(parents=True, exist_ok=True)

                        created_files: list[Path] = []
                        created_dirs: list[Path] = [study_dir] if study_dir_created else []
                        series_info = []

                        try:
                            # 1) 원본 영상 파일 저장
                            if is_dicom:
                                series_info, dcm_files, dcm_dirs = save_dicom_series(files, study_dir)
                                created_files.extend(dcm_files)
                                created_dirs.extend(dcm_dirs)
                                image_path = series_info[0]["slice_paths"][0]
                            else:
                                file = files[0]
                                safe_name = Path(file.name).name
                                save_path = study_dir / safe_name
                                if save_path.exists():
                                    raise FileExistsError(
                                        f"기존 원본 영상이 이미 존재하여 덮어쓰기를 차단했습니다: {save_path.as_posix()}"
                                    )
                                save_path.write_bytes(file.getvalue())
                                created_files.append(save_path)
                                image_path = to_storage_posix(save_path)
                        except Exception:
                            cleanup_created_paths(created_files, created_dirs)
                            raise

                        # 2) Firestore 검사 정보 등록 (실패 시 실제 DB 등록 여부 확인 후 파일 정리)
                        try:
                            create_case(
                                case_id=clean_study,
                                exam_type=clean_exam,
                                image_path=image_path,
                                user=user,
                                patient_id=clean_patient,
                                registered_date=reg_date_str,
                                storage_dir=to_storage_posix(study_dir),
                                series=series_info,
                            )
                        except Exception:
                            should_cleanup = True
                            try:
                                if get_db().collection("cases").document(clean_study).get().exists:
                                    should_cleanup = False
                            except Exception:
                                # DB 상태 확인 자체가 실패하면 이미 등록되었을 가능성을 고려해 안전하게 미삭제 유지하거나
                                # 명백한 로컬 검증 오류(ValueError/PermissionError)만 정리
                                should_cleanup = False
                            if should_cleanup:
                                cleanup_created_paths(created_files, created_dirs)
                            raise

                        st.session_state.registragtion_success = True
                        st.session_state.registration_version += 1
                        st.rerun()
                except Exception as e:
                    st.error(str(e))

    st.divider()
    st.subheader("등록된 검사 목록")
    try:
        all_cases = get_cases(keyword="", status_filter="전체", patient_filter="전체")
    except Exception as e:
        st.error(f"Firestore 조회 오류: {e}")
        return

    # 환자 선택 목록
    patient_ids = sorted(
        {c.get("patient_id", "PAT-UNKNOWN") for c in all_cases if c.get("patient_id")}
    )
    patient_options = ["전체"] + patient_ids

    # 검색 및 상태 필터
    f_col1, f_col2, f_col3 = st.columns([1, 1, 2])
    with f_col1:
        selected_patient = st.selectbox("환자 선택 (환자별 검사 조회)", patient_options)
    with f_col2:
        status_filter = st.selectbox("상태 필터", ["전체", "접수", "검토 중", "완료"])
    with f_col3:
        search = st.text_input(
            "환자 및 검사 검색",
            placeholder="환자 ID / 검사 ID / 검사 정보",
        )

    # 검색 조건 적용
    clean_search = (search or "").strip()
    cases = filter_cases(
        all_cases,
        keyword=clean_search,
        status_filter=status_filter,
        patient_filter=selected_patient,
    )
    st.caption(f"전체 검사 {len(all_cases)}건 | 검색 결과 {len(cases)}건")

    # 검색 결과 출력
    if not cases:
        st.info("조건에 맞는 환자/검사 데이터가 없습니다.")
        return
    rows = []
    for case in cases:
        rows.append(
            {
                "환자 ID": case.get("patient_id", "PAT-UNKNOWN"),
                "검사 ID": case.get("study_id", case["case_id"]),
                "검사 구분": case.get("exam_type", "-"),
                "등록일": case.get("registered_date", "-"),
                "상태": case.get("status") or "접수",
                "검토 담당자": case.get("assigned_reviewer") or "미배정",
                "영상 수": sum(s.get("slice_count", 0) for s in (case.get("series") or [])) or 1,
            }
        )

    st.dataframe(rows, hide_index=True, width="stretch")

    # 검토 담당자 배정
    if st.session_state.pop("assignment_reset", False):
        st.session_state["reg_selected_case"] = None
        for key in list(st.session_state.keys()):
            if key.startswith("reg_assign_"):
                del st.session_state[key]

    if st.session_state.pop("assignment_success", False):
        st.markdown("**검토 담당자 배정**")
    case_map = {case["case_id"]: case for case in cases}

    a_col1, a_col2 = st.columns(2)

    with a_col1:
        selected_case_id = st.selectbox( "검사 선택", list(case_map.keys()), index=None,
                                        placeholder="검사를 선택하세요.", key="reg_selected_case",)
    selected_case = case_map.get(selected_case_id, {})

    with a_col2:
        reviewer_input = st.text_input(
            "검토 담당자",
            value=selected_case.get("assigned_reviewer") or "",
            placeholder="예: reviewer@test.com",
            key=f"reg_assign_{selected_case_id}",
            disabled=selected_case_id is None,
        )
        if st.button("검토 담당자 배정", disabled=selected_case_id is None,):
            try:
                clean_reviewer = (reviewer_input or "").strip()
                saved_rev = assign_case_reviewer(
                    selected_case_id,
                    clean_reviewer,
                    user,
                )
                st.session_state.assignment_reset = True
                st.session_state.assignment_success = True
                st.rerun()
            except Exception as e:
                st.error(str(e))