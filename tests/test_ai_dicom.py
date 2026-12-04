import pydicom
import numpy as np
from pydicom.pixels import apply_modality_lut
import cv2
import torch
import json
from test_ai_model import load_model
import time

# 모델 설정 불러오기
with open("models/brain_hemorrhage/config.json", "r") as f:
    config = json.load(f) # 입력 영상 크기 & 정규화 설정을 가져오기 위한 코드

# DICOM 파일 경로
dicom_path = r"data/samples/brain_ct/CQ500-CT-0/CQ500CT0 CQ500CT0/Unknown Study/CT Plain/CT000023.dcm"
# DICOM 파일 읽기
ds = pydicom.dcmread(dicom_path)

print("DICOM 파일 읽기 완료")
print("Modality:", ds.Modality)
print("Pixel Array 형태:", ds.pixel_array.shape)
print("Rescale Slope:", ds.RescaleSlope)
print("Rescale Intercept:", ds.RescaleIntercept)

# HU 변환 함수
def to_hu(ds):
    return np.asarray(apply_modality_lut(ds.pixel_array, ds),
                      dtype=np.float32)
# HU 변환 수행
hu = to_hu(ds)

print("HU 변환 완료")
print("HU 영상 형태:", hu.shape)
print("최소 HU:", hu.min())
print("최대 HU:", hu.max())

# Windowing 함수
def window_image(values, center, width, invert=False):
    if width <= 0:
        raise ValueError("Window Width는 양수여야 합니다.")
    view = np.clip((np.asarray(values,float) - (center - width /2)) / width, 0, 1)
    if invert:
        view = 1 - view
    return np.rint(view*255).astype(np.uint8)

# Windowing 적용
brain = window_image(hu, center=40, width=80)
subdural = window_image(hu, center=80, width=200)
bone = window_image(hu, center=600, width=2800)

# 3채널 영상 구성
image = np.stack([brain, subdural, bone], axis=-1)
print("3채널 영상 형태:", image.shape)

# 모델 입력 크기에 맞게 Resize
img_size = config["img_size"]
image = cv2.resize(image, (img_size, img_size))
print("Resize 완료:", image.shape)

# 픽셀 값을 0~1 범위로 변환
image = image.astype(np.float32) / 255.0
# 모델 설정에 따른 정규화
mean = np.array(config["mean"], dtype=np.float32)
std = np.array(config["std"], dtype=np.float32)

image = (image-mean) / std
print("정규화 완료")

# 채널 순서 변경
image = np.transpose(image, (2,0,1))
# Numpy 배열을 Tensor로 변환
image = torch.from_numpy(image).float()
# Batch 차원 추가
image = image.unsqueeze(0)
print("Tensor 변환 완료")
print("최종 입력 형태:", image.shape)
print("자료형:", image.dtype)

# 사전학습 모델 불러오기
model = load_model()
print("사전학습 모델 로딩 완료")

# 실제 DICOM 영상 AI 추론
start_time = time.perf_counter()
with torch.no_grad():
    logits = model(image)
    scores = torch.sigmoid(logits)
end_time = time.perf_counter()

print("AI 추론 완료")
print("출력 형태:", scores.shape)
print(f"추론 시간: {end_time - start_time:.3f}초")

# 출혈 유형별 예측 점수 출력
threshold = config["threshold"]
for label, score in zip(config["labels"],scores[0]):
    probability = score.item()
    if probability >= threshold:
        result = "출혈 의심"
    else:
        result = "임계값 미만"
    
    print(f"{label}: {score.item():.4f} | {result}")