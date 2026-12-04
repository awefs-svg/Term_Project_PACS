import torch
import torch.nn.functional as F
import pydicom
import numpy as np
import cv2
import time

from pathlib import Path
from pydicom.pixels import apply_modality_lut
from test_cnn_lstm_model import load_model, LABELS

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ( BASE_DIR / "data" / "samples" / "brain_ct" )

MEAN = np.array( [0.485, 0.456, 0.406], dtype=np.float32 )
STD = np.array( [0.229, 0.224, 0.225], dtype=np.float32 )

# DICOM 영상을 HU 값으로 변환
def to_hu(ds):
    return np.asarray(apply_modality_lut(ds.pixel_array, ds),
                      dtype=np.float32)

# Windowing 함수
def window_image(hu, center, width):
    window_min = center - (width // 2)
    window_max = center + (width // 2)
    image = np.clip(hu, window_min, window_max)
    image = 255 * ((image - window_min) / width)
    return image.astype(np.uint8)

# DICOM 전처리
def preprocess_dicom(ds):
    hu = to_hu(ds)
    if ds.Modality != "CT" or hu.ndim != 2:
        raise ValueError("단일 슬라이스 CT만 지원합니다.")
    # 공식 모델의 Windowing 설정
    brain = window_image(hu, 40, 80)
    subdural = window_image(hu, 75, 215)
    bony = window_image(hu, 600, 2800)

    # 3채널 영상 구성
    image = np.stack([bony, subdural, brain], axis=-1)

    # 모델 입력 크기
    if image.shape[:2] != (512, 512):
        image = cv2.resize(image, (512, 512))

    # 정규화 
    image = image.astype(np.float32) / 255.0
    image = (image - MEAN) / STD

    # HWC -> CHW
    image = np.transpose(image, (2, 0, 1))
    return torch.from_numpy(image).float()

# DICOM 시리즈 불러오기 및 정렬
def load_series(case_name, series_name):
    case_dir = DATA_DIR / case_name
    series_dirs = [ path for path in case_dir.rglob(series_name)
                   if path.is_dir() ]
    if len(series_dirs) != 1:
        raise ValueError("시리즈 폴더를 확인해주세요.")
    files = list(series_dirs[0].glob("*.dcm"))
    if not files:
        raise ValueError("DICOM 파일이 없습니다.")
    datasets = [pydicom.dcmread(path) for path in files]

    # 동일 시리즈 확인
    series_uids = { str(ds.SeriesInstanceUID) for ds in datasets }
    if len(series_uids) != 1:
        raise ValueError("서로 다른 시리즈가 포함되어 있습니다.")

    # 공식 학습 Notebook의 Z축 정렬 방식
    datasets.sort(key=lambda ds: float(ds.ImagePositionPatient[2]))
    return datasets

# CNN-LSTM 시리즈 추론
def analyze_series(model, datasets):
    features = []
    with torch.inference_mode():
        # CNN 특징 추출
        for i, ds in enumerate(datasets):
            image = preprocess_dicom(ds)
            image = image.unsqueeze(0)

            x = model.layer0(image)
            x = model.layer1(x)
            x = model.layer2(x)
            x = model.layer3(x)
            x = model.layer4(x)

            x = F.adaptive_avg_pool2d(x, 1)
            x = torch.flatten(x, 1)
            features.append(x)

            if (i + 1) % 10 == 0:
                print(f"처리 중: {i + 1}/{len(datasets)}")

        # 전체 슬라이스 특징 결합
        x = torch.cat(features, dim=0)
        x = x.unsqueeze(0)

        # 전체 시리즈에 LSTM 적용
        x, _ = model.decoder.recurrent(x)
        logits = model.decoder.fc(x)
        scores = torch.sigmoid(logits)
        scores = scores.squeeze(0)

        # 검사 단위 최대 점수
        study_scores = scores.max(dim=0).values
    assert scores.shape == (len(datasets), 6)
    assert torch.isfinite(scores).all()
    return scores, study_scores

def main():
    case_name = "CQ500-CT-0"
    series_name = "CT Plain"
    print("검사:", case_name)
    print("시리즈:", series_name)
    datasets = load_series(case_name, series_name)
    print("전체 슬라이스 수:", len(datasets))

    model = load_model()
    print("모델 로딩 성공")
    # compare_inference(model, datasets)
    # return
    start_time = time.perf_counter()
    scores, study_scores = analyze_series(model, datasets)
    end_time = time.perf_counter()

    print("\n슬라이스별 출력 크기:", scores.shape)
    print("\n검사 단위 최대 점수:")
    for label, score in zip(LABELS, study_scores):
        probability = score.item()
        print(f"{label}: {probability:.4f} "
              f"({probability * 100:.2f}%)")
    print(f"\n전체 분석 시간: "
          f"{end_time - start_time:.3f}초")

# 공식 추론 방식과 현재 추론 방식 비교
def compare_inference(model, datasets):
    sample = datasets[:5]
    images = torch.stack([
        preprocess_dicom(ds) for ds in sample
    ])

    # 공식 모델 추론 방식
    with torch.inference_mode():
        logits = model(images, len(sample))
        official_scores = torch.sigmoid(logits)

    # 현재 구현 방식
    current_scores, _ = analyze_series(model, sample)
    difference = torch.abs(official_scores - current_scores)

    print("\n추론 방식 비교")
    print("최대 오차:", difference.max().item())
    print("평균 오차:", difference.mean().item())

    print("결과 일치:", torch.allclose(
        official_scores,
        current_scores,
        atol=1e-5,
        rtol=1e-4
    ))

if __name__ == "__main__":
    main()
