from datetime import datetime
import streamlit as st

from ai_classifier import analyze_hemorrhage

from backend.firestore_db import (
    get_case_by_id,
    record_ai_analysis_result,
)

from views.common import resolve_storage_path

# AI 뇌출혈 분석
def show_ai_analysis(user):
    st.subheader("AI 뇌출혈 분석")
    st.caption("교육용 AI 분석 결과이며 실제 의료 진단에 사용할 수 없습니다.")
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

    # AI 분석 자동 실행 및 재분석
    saved = st.session_state.get("ai_analysis")
    if saved and saved["key"] != analysis_key:
        st.session_state.ai_analysis = None

    saved = st.session_state.get("ai_analysis")
    retry = False
    if saved is not None:
        retry = st.button("다시 분석" , key="run_ai_classification",
                        icon=":material/refresh:")
    # 최초 분석 또는 다른 시리즈 선택 시 자동 실행
    if saved is None or retry:
        st.session_state.ai_analysis = None
        try:
            paths = [resolve_storage_path(path) for path in slice_paths]
            progress_bar = st.progress(0, text="AI 분석 준비 중...")

            def update_progress(done, total):
                progress_bar.progress(done / total, text=f"CT 영상 특징 추출 중: {done}/{total}장")

            try:
                analysis = analyze_hemorrhage(paths, progress_callback=update_progress,)
            finally:
                progress_bar.empty()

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
        st.caption(f"모델: {analysis['model']} | "
                   f"분석 영상: {analysis['slice_count']}장")
        st.caption(f"추론 시간: {analysis['inference_time']:.2f}초 | "
                   f"전체 분석 시간: {analysis.get('total_time', analysis['inference_time']):.2f}초")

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
