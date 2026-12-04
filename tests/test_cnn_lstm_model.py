import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50
from collections import OrderedDict
from pathlib import Path
import time

BASE_DIR = Path(__file__).resolve().parents[1]
WEIGHT_PATH = (BASE_DIR / "models" / "cnn_lstm_ich" / "best_resnet50.pth")
LABELS = ["any", "intraparenchymal", "intraventricular",
          "subarachnoid","subdural","epidural"]

# LSTM Decoder
class RecurrentDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.recurrent = nn.LSTM( input_size = 2048, hidden_size=512, num_layers=2,
                                 dropout=0.0, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(1024, 6)
    def forward(self, x, seq_len):
        x = F.adaptive_avg_pool2d(x,1)
        x = torch.flatten(x, 1)

        x = x.reshape(-1, seq_len, x.size(-1))
        x, _ = self.recurrent(x)
        x = self.fc(x)
        x = x.reshape(-1, x.size(-1))
        return x

# CNN-LSTM 모델
class ResNet3D(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = resnet50(weights=None)
        self.layer0 = nn.Sequential(
            OrderedDict([ ("conv1", backbone.conv1),
                         ("bn1",backbone.bn1),
                         ("relu", backbone.relu),
                         ("maxpool", backbone.maxpool) ])
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.decoder = RecurrentDecoder()
    def forward(self, x, seq_len):
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.decoder(x, seq_len)
        return x

# 사전학습 모델 불러오기
def load_model():
    model = ResNet3D()
    checkpoint = torch.load(WEIGHT_PATH, map_location="cpu",weights_only = True)
    model.load_state_dict( checkpoint["state_dict"], strict=True )

    model.eval()
    return model

# 모델 추론 테스트
def main():
    # 가중치 파일 확인
    print("모델 파일:", WEIGHT_PATH)
    print("파일 존재:", WEIGHT_PATH.exists())

    model = load_model()
    print("\n 모델 가중치 복원 성공 ")
    # 가상의 CT 슬라이스 10장
    seq_len = 10
    image = torch.zeros(seq_len, 3, 512, 512)

    print("입력 크기:", image.shape)
    start_time = time.perf_counter()

    with torch.inference_mode():
        logits = model(image, seq_len)
        scores = torch.sigmoid(logits)
        study_scores = scores.max(dim=0).values
    end_time = time.perf_counter()
    print("출력 크기:", scores.shape)

    assert scores.shape == (seq_len, 6)
    assert torch.isfinite(scores).all()
    print("\n검사 단위 최대 점수:")

    for label, score in zip(LABELS, study_scores):
        print(f"{label}: {score.item():.4f}")
    print(f"\n 추론시간:" f"{end_time - start_time:.3f}초")

if __name__ == "__main__":
    main()