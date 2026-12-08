import streamlit as st

from backend.firestore_db import (
    assign_case_reviewer,
    build_summary_report_text,
    get_allowed_next_statuses,
    get_case_by_id,
    get_case_reports,
    get_case_reviews,
    get_processing_history,
    save_case_report,
    update_case_review,
)

from views.common import resolve_storage_path

# 영상처리 및 AI 분석 이력 조회 / 재현
def show_processing_history(user, dicom_uid, load_image_file, set_windowing):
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
                                st.session_state.review_menu = "analysis"
                                st.rerun()

# 검토 및 판독 관리
def show_review_report(user, reset_review_state):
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

        try:
            saved_reports = get_case_reports(cid, user=user)
        except Exception as e:
            st.error(f"저장된 요약 리포트 조회 오류: {e}")
            saved_reports = []

        st.markdown("**3. 검토 기록 및 요약 리포트**")
        memo_entries = [r for r in reviews if (r.get("memo") or "").strip()]
        latest_memo = (
            f"{memo_entries[0]['memo']} (작성자: {memo_entries[0].get('author', '-')})"
            if memo_entries
            else "등록된 판독 메모가 없습니다."
        )
        report_text = build_summary_report_text(
            st.session_state.selected_case,
            latest_memo=latest_memo,
            status=st.session_state.selected_case.get("status", cur_status),
            reviewer=st.session_state.selected_case.get("reviewer"),
        )

        with st.expander("판독 요약 리포트 보기 및 버전 관리", expanded=False):
            st.caption("현재 검사 정보 기반 요약 리포트")
            st.code(report_text, language="text")

            if st.button("현재 요약 리포트 저장", key=f"btn_save_report_{cid}"):
                try:
                    saved = save_case_report(cid, report_text, user, latest_memo=latest_memo)
                    st.session_state.selected_case = get_case_by_id(cid, user=user)
                    st.success(f"요약 리포트 v{saved['version']}이 Firestore에 저장되었습니다.")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

            st.divider()
            st.caption(f"저장된 요약 리포트 이력 (총 {len(saved_reports)}건)")
            if not saved_reports:
                st.caption("아직 Firestore에 저장된 요약 리포트가 없습니다. 검토 저장 또는 위 버튼으로 저장할 수 있습니다.")
            else:
                ver_options = list(range(len(saved_reports)))
                selected_idx = st.selectbox(
                    "리포트 버전 선택",
                    options=ver_options,
                    format_func=lambda i: (
                        f"v{saved_reports[i].get('version', '?')}"
                        f"{' (최신)' if i == 0 else ''} | "
                        f"{saved_reports[i].get('created_at', '-')} | "
                        f"{saved_reports[i].get('status_at_time', '-')} | "
                        f"{saved_reports[i].get('author', '-')}"
                    ),
                    key=f"report_ver_sel_{cid}",
                )
                chosen = saved_reports[selected_idx]
                st.caption(
                    f"리포트 ID: `{chosen.get('report_id', '-')}` | "
                    f"저장 작성자: `{chosen.get('author', '-')}` | "
                    f"저장 시각: `{chosen.get('created_at', '-')}` | "
                    f"당시 상태: `{chosen.get('status_at_time', '-')}` | "
                    f"당시 배정 검토자: `{chosen.get('assigned_reviewer', '-')}`"
                )
                st.code(chosen.get("report_text", ""), language="text")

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