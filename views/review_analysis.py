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
from backend.firestore_db import (
    record_processing_result_and_history,
)
from views.common import (
    _safe_slug,
    cleanup_created_paths,
    decode_dicom,
    get_study_storage_dir,
    resolve_storage_path,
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

def show_image_analysis(user, current_decoded):
    st.subheader("영상처리 및 ROI 분석")
    st.caption("본 영상처리 및 정량 분석 결과는 교육용입니다.")
    if st.session_state.current_image is None:
        st.info("워크리스트에서 현재 영상을 불러오면 영상처리 및 ROI 분석을 사용할 수 있습니다.")
        return None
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
            if replay and replay.get("algo") in algo_options else 0)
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

        st.markdown("**ROI(관심 영역) 설정 및 히스토그램**")
        roi_target_options = ["처리 결과", "원본 현재 영상"]
        default_roi_target_idx = (
            roi_target_options.index(replay["roi_target"])                    if replay and replay.get("roi_target") in roi_target_options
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
                if total_roi_pixels > 0                        else 0.0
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
        return dicom_uid