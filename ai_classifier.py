import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50
from collections import OrderedDict
from pathlib import Path
from pydicom.pixels import apply_modality_lut
import pydicom
import numpy as np
import cv2
import time
import streamlit as st

# 1. 모델 설정
BASE_DIR = Path(__file__).resolve().parent
WEIGHT_PATH = BASE_DIR / "models" / "cnn_lstm_ich" / "best_resnet50.pth"

LABELS = ["any", "intraparenchymal", "intraventricular",
          "subarachnoid", "subdural", "epidural"]
THRESHOLD = 0.5
BATCH_SIZE = 4
CPU_THREADS = 4
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# 2. LSTM 모델 구조
class RecurrentDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.recurrent = nn.LSTM(input_size = 2048, hidden_size = 512,
                                 num_layers=2, dropout=0.0, bidirectional=True, batch_first=True)

        self.fc = nn.Linear(1024, 6)
    def forward(self, x, seq_len):
        x = F.adaptive_avg_pool2d(x, 1)
        x = torch.flatten(x, 1)
        x = x.reshape(-1, seq_len, x.size(-1))
        x, _ = self.recurrent(x)
        x = self.fc(x)
        return x.reshape(-1, x.size(-1))

# 3. CNN-LSTM 모델 구조
class ResNet3D(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = resnet50(weights=None)
        self.layer0 = nn.Sequential(OrderedDict([
            ("conv1", backbone.conv1),
            ("bn1", backbone.bn1),
            ("relu", backbone.relu),
            ("maxpool", backbone.maxpool)
        ]))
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
        return self.decoder(x, seq_len)

# 4. 사전학습 모델 불러오기
@st.cache_resource(show_spinner=False)
def load_model():
    torch.set_num_threads(CPU_THREADS)
    
    model = ResNet3D()
    checkpoint = torch.load(WEIGHT_PATH, map_location ="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model

# 5. HU 변환
def to_hu(ds):
    return np.asarray(
        apply_modality_lut(ds.pixel_array, ds),
        dtype = np.float32
    )

# 6. Windowing
def window_image(hu, center, width):
    window_min = center - (width // 2)
    window_max = center + (width // 2)
    image =np.clip(hu, window_min, window_max)
    image = 255*((image-window_min) / width)

    return image.astype(np.uint8)

# 7. DICOM 영상 전처리
def preprocess_dicom(ds):
    hu = to_hu(ds)
    if ds.Modality != "CT" or hu.ndim != 2:
        raise ValueError("단일 슬라이스 CT만 지원합니다.")
    brain = window_image(hu, 40, 80)
    subdural = window_image(hu, 75, 215)
    bony = window_image(hu, 600, 2800)

    image = np.stack([bony, subdural, brain], axis=-1)
    if image.shape[:2] != (512, 512):
        image = cv2.resize(image, (512, 512))
    image = image.astype(np.float32) / 255.0
    image = (image - MEAN) / STD
    image = np.transpose(image, (2, 0, 1))

    return torch.from_numpy(image).float()

# 8. CT 시리즈 단위 추론
def analyze_series(model, datasets, progress_callback=None):
    features = []
    with torch.inference_mode():
        # CT 영상을 배치 단위로 CNN에 전달
        for start in range(0, len(datasets), BATCH_SIZE):
            batch = datasets[start:start + BATCH_SIZE]
            images = torch.stack([preprocess_dicom(ds) for ds in batch])

            x = model.layer0(images)
            x = model.layer1(x)
            x = model.layer2(x)
            x = model.layer3(x)
            x = model.layer4(x)

            x = F.adaptive_avg_pool2d(x, 1)
            x = torch.flatten(x, 1)
            features.append(x)

            if progress_callback is not None:
                progress_callback(
                    min(start + BATCH_SIZE, len(datasets)),
                    len(datasets),
                )

        # 전체 CT 시리즈의 특징 결합
        x = torch.cat(features, dim=0)
        x = x.unsqueeze(0)
        # LSTM을 이용한 전체 시리즈 분석
        x, _ = model.decoder.recurrent(x)
        logits = model.decoder.fc(x)
        scores = torch.sigmoid(logits)
        scores = scores.squeeze(0)
        study_scores = scores.max(dim=0).values
    
    if not torch.isfinite(scores).all():
        raise ValueError("유효하지 않은 AI 분석 결과입니다.")
    return scores, study_scores

# 9.PACS AI 출혈 분석 
def analyze_hemorrhage(slice_paths, progress_callback=None):
    total_start = time.perf_counter()
    if not slice_paths:
        raise ValueError("분석할 CT 영상이 없습니다.")
    datasets = [ pydicom.dcmread(path) for path in slice_paths ]

    study_uids = {str(ds.StudyInstanceUID) for ds in datasets}
    series_uids = {str(ds.SeriesInstanceUID) for ds in datasets}

    if len(study_uids) != 1 or len(series_uids) != 1:
        raise ValueError("서로 다른 CT 시리즈가 포함되어있습니다.")
    datasets.sort(key=lambda ds: float(ds.ImagePositionPatient[2]))
    model = load_model()

    start_time = time.perf_counter()
    _, study_scores = analyze_series(model, datasets, progress_callback)
    elapsed = time.perf_counter() - start_time

    results = {}

    for label, score in zip(LABELS, study_scores):
        probability = score.item()
        results[label] = {"score": probability,
                          "suspected": probability >= THRESHOLD}
    return{
        "model": "CNN-LSTM ResNet50",
        "study_uid": str(datasets[0].StudyInstanceUID),
        "series_uid": str(datasets[0].SeriesInstanceUID),
        "threshold": THRESHOLD,
        "slice_count": len(datasets),
        "inference_time": elapsed,
        "total_time": time.perf_counter() - total_start,
        "results": results
    }