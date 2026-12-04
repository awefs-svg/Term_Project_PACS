import torch
import timm
import json
import numpy as np
import torch.nn as nn

# 모델 설정 불러오기
with open("models/brain_hemorrhage/config.json","r") as f:
    config = json.load(f)
# 모델 구조 생성
class InceptionV4RSNA(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone   = timm.create_model("inception_v4", pretrained=False,
                                             num_classes=0, global_pool="avg")
        self.classifier = nn.Sequential(
            nn.Linear(1536, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Dropout(0.4), nn.Linear(512, 128), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(128, 6),
        )
    def forward(self, x):
        return self.classifier(self.backbone(x))

model = InceptionV4RSNA()
print("모델 구조 생성 완료")

with torch.serialization.safe_globals([
    np._core.multiarray.scalar, np.dtype,
    np.dtypes.Float64DType
]):
    weights = torch.load("models/brain_hemorrhage/inceptionv4_rsna_best.pth",
                        map_location="cpu", weights_only = True)
print("가중치 파일 읽기 완료")

if isinstance(weights, dict):
    print(list(weights.keys())[:10])

# 학습된 분류 계층의 구조 확인
for key, value in weights["model_state_dict"].items():
    if key.startswith("classifier."):
        print(key, value.shape)

model.load_state_dict( weights["model_state_dict"], strict=True )

# # 사전 학습 가중치 적용
# model.load_state_dict(state_dict, strict=True)

# 추론 모드로 전환
model.eval()
print("사전 학습 모델 로딩 완료")

# 테스트용 임시 입력 영상 생성
image = torch.zeros(1,3,299,299)

# AI 모델 추론
with torch.no_grad():
    logits = model(image)
    scores = torch.sigmoid(logits)
print("AI 추론 완료")
print("출력 형태:", scores.shape)

# 출혈 유형별 예측 점수 출력
for label, score in zip(config["labels"],scores[0]):
   print(f"{label}: {score.item():.4f}")