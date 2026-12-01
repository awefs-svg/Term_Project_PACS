from pathlib import Path

import numpy as np

from imaging.dicom_series import (
    dicom_paths,
    group_series,
    validate_series,
    sorted_series
)


ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = (
    ROOT_DIR / "data" / "samples" / "brain_ct" / "CQ500-CT-2"
)


# 슬라이스의 공간 위치 계산
def slice_positions(pairs):
    first = pairs[0][1]

    orient = np.asarray(
        first.ImageOrientationPatient,
        dtype=float
    )

    normal = np.cross(orient[:3], orient[3:])
    normal = normal / np.linalg.norm(normal)

    positions = np.array([
        np.dot(
            np.asarray(ds.ImagePositionPatient, dtype=float),
            normal
        )
        for _, ds in pairs
    ])

    return positions


# 예상된 오류가 발생하는지 검증
def expect_error(name, paths, expected_message):
    try:
        sorted_series(paths)

    except ValueError as e:
        if expected_message not in str(e):
            raise AssertionError(
                f"{name}: 예상과 다른 오류 - {e}"
            ) from e

        print(f"[PASS] {name}")
        print(f"오류 메시지: {e}")

    else:
        raise AssertionError(
            f"{name}: 오류가 발생하지 않았습니다."
        )


def main():

    print("=" * 50)
    print("CT 시리즈 종합 테스트")
    print("=" * 50)

    # T01. DICOM 탐색 및 시리즈 분류
    paths = dicom_paths(DATA_DIR)
    series = group_series(paths)

    total = sum(len(files) for files in series.values())

    assert total == len(paths)
    assert len(paths) == 288
    assert len(series) == 2
    assert sorted(len(files) for files in series.values()) == [32, 256]

    print("\n[T01] DICOM 탐색 및 분류")
    print("전체 DICOM 파일 수:", len(paths))
    print("전체 시리즈 수:", len(series))
    print("[PASS] 시리즈 분류 검증")

    for index, (uid, files) in enumerate(series.items(), start=1):

        print("\n" + "-" * 50)
        print(f"Series {index}")
        print("Series UID:", uid)

        # T02. 데이터 일관성 검증
        metadata = validate_series(files)

        print("\n[T02] 데이터 일관성 검증")
        print("영상 크기:", metadata["rows"], "x", metadata["columns"])
        print("PixelSpacing:", metadata["pixel_spacing"])
        print("슬라이스 수:", metadata["slice_count"])
        print("Frame UID:", metadata["frame_uid"])
        print("[PASS] 데이터 일관성 검증")

        # T03. 공간 위치 기반 정렬
        pairs = sorted_series(files)
        positions = slice_positions(pairs)

        assert len(pairs) == len(files)
        assert {p for p, _ in pairs} == set(files)
        assert np.all(np.diff(positions) > 1e-4)

        print("\n[T03] 공간 위치 기반 정렬")
        print("첫 번째 위치:", round(float(positions[0]), 4))
        print("마지막 위치:", round(float(positions[-1]), 4))
        print("[PASS] 전체 슬라이스 정렬 검증")

        # T04. 슬라이스 간격 확인
        intervals = np.diff(positions)

        print("\n[T04] 슬라이스 간격 확인")

        if len(intervals) > 0:
            print(f"최소 간격: {np.min(intervals):.4f} mm")
            print(f"최대 간격: {np.max(intervals):.4f} mm")
            print(f"평균 간격: {np.mean(intervals):.4f} mm")

        print("[PASS] 슬라이스 간격 계산")

        # T05. 역순 입력 테스트
        reversed_pairs = sorted_series(list(reversed(files)))

        original_order = [p for p, _ in pairs]
        reversed_order = [p for p, _ in reversed_pairs]

        assert original_order == reversed_order

        print("\n[T05] 역순 입력 테스트")
        print("[PASS] 입력 순서와 관계없이 동일하게 정렬")

    # 비정상 데이터 테스트
    print("\n" + "=" * 50)
    print("비정상 데이터 테스트")
    print("=" * 50)

    series_files = list(series.values())

    # T06. 중복 영상
    expect_error( "T06. 중복 영상 입력",
        [series_files[0][0], series_files[0][0]], "중복된 DICOM 영상"
    )

    # T07. 서로 다른 시리즈 혼합
    expect_error( "T07. 서로 다른 시리즈 혼합",
        [series_files[0][0], series_files[1][0]], "시리즈 UID 불일치"
    )

    # T08. 빈 시리즈
    expect_error(
        "T08. 빈 시리즈 입력",
        [],
        "시리즈에 영상이 없습니다"
    )

    print("\n" + "=" * 50)
    print("전체 CT 시리즈 테스트 완료")
    print("=" * 50)


if __name__ == "__main__":
    main()