# PACS 실행

해당 문서는 교육용 웹 PACS의 실행 환경 구성, 의존성 설치, Firebase 설정, 시연 데이터 준비, 로컬 실행, 테스트 및 JCloud 실행 방법을 안내합니다.

- GitHub : https://github.com/awefs-svg/Term_Project_PACS
- JCloud 접속 주소 : http://s.jedutools.io:53138

## 1. 실행 환경 및 의존성 설치

### 1-1. 실행 환경
- 운영체제 : Windows / Ubuntu
- Python : 3.12
- 패키지 관리자 : uv
- 웹 프레임워크 : streamlit
- 영상처리 : OpenCV, NumPy
- DICOM 처리 : pydicom, pylibjpeg
- AI 모델 : PyTorch, torchvision, timm
- 사용자 인증 : Firebase Authentication
- 데이터베이스: Cloud Firestore

### 1-2. Git 및 uv 설치
Git이 설치되어 있지 않은 경우 아래의 링크에서 설치를 진행합니다.
https://git-scm.com/downloads

uv가 설치되어 있지 않은 경우 아래의 명령어를 실행합니다.
**1. Windows (PowerShell)**
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

**2. Ubuntu**
curl -LsSf https://astral.sh/uv/install.sh | sh

설치 후 터미널을 다시 실행하여 설치 여부를 확인합니다.

git --version
uv --version

### 1-3. 프로젝트 다운로드
터미널에서 프로젝트를 저장할 위치로 이동한 후 아래의 명령어를 실행합니다.

git clone https://github.com/awefs-svg/Term_Project_PACS.git
cd Term_Project_PACS

### 1-4. Python 및 의존성 설치
uv python install 3.12
uv sync --locked

**pyproject.toml과 uv.lock을 기반으로 가상환경(.venv)과 실행에 필요한 패키지가 설치됩니다.**

설치 완료 후 실행 환경을 확인합니다.

uv run python --version
uv run streamlit --version
uv run python -c "import cv2, numpy, pydicom, torch, firebase_admin; print('Dependencies OK')"

Dependencies OK가 출력되면 주요 패키지가 정상적으로 설치된 것입니다.
이후 모든 로컬 실행 명령어는 프로젝트 최상위 폴더인 Term_Project_PACS/에서 실행합니다.

## 2. Firebase DB 설정
기존 팀원이 공동 Firebase 프로젝트를 사용하는 경우
별도의 Firebase 프로젝트 및 DB 생성은 필요하지 않습니다.

기존 인증 설정 파일인 secrets.toml을 안전한 방법으로
전달받아 프로젝트 최상위 폴더의 .streamlit/에 배치합니다.

독립적인 실행 환경을 구성하는 경우 아래의
Firebase 프로젝트 생성 절차를 수행합니다.

### 2-1. Firebase 프로젝트 생성
별도의 로컬 실행 환경을 구성하기 위해 Firebase 프로젝트를 준비합니다.
Firebase Console: https://console.firebase.google.com/

1. Firebase Console에서 프로젝트를 생성합니다.
2. Authentication 메뉴에서 이메일/비밀번호 로그인 방식을 활성화합니다.
3. Authentication의 Users 메뉴에서 테스트 계정을 생성합니다.
4. Firestore Database 메뉴에서 기본 데이터베이스를 생성합니다.
5. 프로젝트 설정의 일반 메뉴에서 웹 API 키를 확인합니다.
6. 프로젝트 설정의 서비스 계정 메뉴에서 새 비공개 키를 생성하여 JSON 파일을 다운로드합니다.

**사용자 역할 설정**
Firebase Authentication에서 생성한 사용자 이메일은
backend/auth.py의 ROLE_MAP에 등록해야 합니다.

| 이메일 | 역할 |
| --- | --- |
| uploader@test.com | 등록 담당자 |
| reviewer@test.com | 검토 담당자 |
| reviewer1@test.com | 검토 담당자 |

기존 ROLE_MAP과 동일한 이메일을 사용하는 경우
별도의 코드 수정 없이 로그인할 수 있습니다.

**이미 배포된 JCloud 서비스를 이용하는 경우 Firebase를 별도로 설정할 필요가 없습니다.**

### 2-2. Firebase 인증 파일 생성
프로젝트 최상위 폴더에 .streamlit 디렉터리를 생성하고 secrets.toml 파일을 작성합니다.

Term_Project_PACS/
├── .streamlit/
│   └── secrets.toml
├── backend/
├── app.py
├── pyproject.toml
└── uv.lock

secrets.toml에 아래와 같은 형식으로 인증 정보를 입력합니다.
FIREBASE_WEB_API_KEY = "발급받은 웹 API 키"

[firebase_service_account]
type = "service_account"
project_id = "YOUR_PROJECT_ID"
private_key_id = "YOUR_PRIVATE_KEY_ID"
private_key = "YOUR_PRIVATE_KEY"
client_email = "YOUR_CLIENT_EMAIL"
client_id = "YOUR_CLIENT_ID"
auth_uri = "https://accounts.google.com/o/oauth2/auth"
token_uri = "https://oauth2.googleapis.com/token"
auth_provider_x509_cert_url = "YOUR_AUTH_PROVIDER_CERT_URL"
client_x509_cert_url = "YOUR_CLIENT_CERT_URL"

firebase_service_account 항목에는 Firebase에서 다운로드한 서비스 계정 JSON 파일의 실제 값을 입력합니다.

private_key는 원본 JSON의 줄바꿈 문자가 유지되도록 작성합니다.

서비스 계정에는 Cloud Firestore 읽기·쓰기 및 Firebase Authentication 계정 조회에 필요한 권한이 있어야 합니다.

### 2-3. 데이터베이스 초기 설정
별도의 SQL 파일이나 초기 데이터베이스 생성 스크립트는 필요하지 않습니다.

환자 및 검사를 등록하고 분석 결과를 저장하면 Cloud Firestore에 필요한 문서가 생성됩니다.

Firebase 연결 상태는 5-2절의 테스트를 통해 확인할 수 있습니다.

**유의사항**
- 서비스 계정 비공개 키 및 secrets.toml은 Git 저장소에 포함하지 않습니다.
- JCloud 평가용 테스트 계정 및 비밀번호는 LMS 제출란에 별도로 제공합니다.
- 기존 JCloud 데이터에 영향을 주지 않도록 로컬 실행 시 별도의 Firebase 프로젝트를 사용하는 것을 권장합니다.

## 3. 시연 데이터 준비

### 3-1. AI 모델 가중치 준비
AI 뇌출혈 분석 기능을 실행하기 위해 CNN-LSTM ResNet50 기반 사전학습 모델의 가중치 파일을 준비합니다.

- 참고 코드: https://github.com/vinbigdata-medical/midl2020-cnnlstm-ich
- 가중치 다운로드: https://www.kaggle.com/datasets/dattran2346/midl2020-cnn-lstm

1. Kaggle 다운로드 페이지에서 best_resnet50.pth 파일을 다운로드합니다.
2. 프로젝트 최상위 폴더에 models/cnn_lstm_ich/ 디렉터리를 생성합니다.
3. 다운로드한 가중치 파일을 해당 디렉터리에 배치합니다.

Term_Project_PACS/
└── models/
    └── cnn_lstm_ich/
        └── best_resnet50.pth

가중치 파일은 GitHub 저장소에 포함되지 않으므로 로컬 및 신규 배포 환경에서 별도로 준비해야 합니다.

### 3-2. DICOM 데이터 준비
- 데이터셋: CQ500
- 제공 기관: Qure.ai
- 다운로드: https://academictorrents.com/details/47e9d8aab761e75fd0a81982fa62bddf3a173831

1. 데이터셋 배포 페이지에서 이용 조건을 확인합니다.
2. Torrent 파일을 다운로드합니다.
3. qBittorrent 등의 프로그램을 이용하여 CQ500-CT-0 ~ CQ500-CT-9와 reads.csv 파일을 다운로드합니다.
4. 검사 데이터의 압축을 해제합니다.
5. 기존 검사 및 시리즈 폴더 구조를 유지한 상태로 data/samples/brain_ct/에 배치합니다.
6. 전문의 판독 정보 파일인 reads.csv를 data/samples/에 배치합니다.

**reads.csv는 AI 모델의 정량적 성능 검증에만 필요하며, 일반적인 영상 조회 및 AI 분석 실행에는 필요하지 않습니다.**

### 3-3. 파일 배치 확인
Firebase 인증 정보, AI 모델 가중치 및 DICOM 데이터 준비를 완료하면 다음과 같은 디렉터리 구조가 되어야 합니다.

Term_Project_PACS/
├── .streamlit/
│   └── secrets.toml
├── data/
│   └── samples/
│       ├── reads.csv
│       └── brain_ct/
│           ├── CQ500-CT-0/
│           ├── CQ500-CT-1/
│           ├── CQ500-CT-2/
│           ├── CQ500-CT-3/
│           ├── CQ500-CT-4/
│           ├── CQ500-CT-5/
│           ├── CQ500-CT-6/
│           ├── CQ500-CT-7/
│           ├── CQ500-CT-8/
│           └── CQ500-CT-9/
├── models/
│   └── cnn_lstm_ich/
│       └── best_resnet50.pth
├── app.py
├── pyproject.toml
└── uv.lock

**CQ500 검사 내부의 원본 시리즈 폴더명과 구조는 변경하지 않습니다.**

reads.csv는 AI 모델의 정량적 성능 검증에만 필요하며, 일반적인 영상 조회 및 AI 분석 실행에는 필요하지 않습니다.

### 3-4. 시연용 검사 구성

기존 프로젝트와 동일한 시연 환경을 구성하려면 애플리케이션 실행 후 다음 데이터를 등록합니다.

| 검사 ID | CQ500 원본 | 사용 시리즈 | 영상 수 | 검토 담당자 |
| --- | --- | --- | --- | --- |
| STUDY-DEMO-01 | CQ500-CT-0 | CT Plain | 30 | 미배정 |
| STUDY-DEMO-02 | CQ500-CT-1 | CT 2.55mm | 36 | reviewer1@test.com |
| STUDY-DEMO-03 | CQ500-CT-2 | CT 5mm | 32 | reviewer@test.com |
| STUDY-DEMO-04 | CQ500-CT-3 | CT Plain / CT PLAIN THIN | 270 | reviewer@test.com |
| STUDY-DEMO-05 | CQ500-CT-4 | CT 5mm | 36 | reviewer@test.com |
| STUDY-DEMO-06 | CQ500-CT-5 | CT Plain 3mm | 53 | reviewer@test.com |
| STUDY-DEMO-07 | CQ500-CT-6 | CT 3.753.75mm Plain | 98 | reviewer@test.com |
| STUDY-DEMO-08 | CQ500-CT-7 | CT Plain | 32 | reviewer1@test.com |
| 합계 | 8건 | | 587 | |

환자 ID는 검사 번호에 대응하도록 PAT-DEMO-01 ~ PAT-DEMO-08을 사용합니다.

현재 JCloud 배포 환경에는 위 시연용 데이터가 등록되어 있으므로 기존 배포 서비스를 이용하는 경우 별도로 등록할 필요가 없습니다.

**기존 Firebase 사용 시 주의사항**
동일한 Firebase 프로젝트를 사용하는 경우 검사 정보와
분석 기록은 공유되지만 의료영상 파일은 공유되지 않습니다.

기존 검사 데이터를 조회하려면 DB에 기록된 파일 경로에
대응하는 실제 영상 파일을 준비해야 합니다.

새로운 검사를 등록하는 경우 기존 검사 ID와
중복되지 않도록 설정합니다.

## 4. 로컬 실행

### 4-1. Streamlit 실행
1~3장의 설치 및 설정을 완료한 후 프로젝트 최상위 폴더에서 다음 명령어를 실행합니다.
uv run --locked streamlit run app.py

웹 브라우저에서 다음 주소에 접속합니다.
http://localhost:8501

PACS 로그인 화면이 표시되는지 확인합니다.

### 4-2. 시연 데이터 등록
등록 담당자 계정으로 로그인합니다.

1. 환자 ID, 검사 ID 및 검사 정보를 입력합니다.
2. 3-4절의 시연용 검사에 해당하는 DICOM 파일을 업로드합니다.
3. 검사 등록 버튼을 누릅니다.
4. 검사 목록에서 등록된 데이터를 확인합니다.
5. 검토 담당자 배정 영역에서 검사 및 담당자를 선택하고 저장합니다.

### 4-3. 등록 데이터 조회 및 기능 실행
등록 담당자 계정에서 로그아웃하고, 검토 담당자 계정으로 로그인합니다.

1. 워크리스트에서 자신에게 배정된 검사를 선택합니다.
2. 영상 썸네일을 현재 영상 뷰어에 드래그하거나 영상 열기 기능을 사용합니다.
3. 영상처리 및 ROI, AI 분석, 검토 및 판독 기능을 실행합니다.
4. 분석 결과 및 검토 기록을 저장합니다.
5. 분석 이력 메뉴에서 저장된 결과를 조회합니다.

### 4-4. 데이터 저장 및 실행 종료
- 로컬 환경의 기본 영상 저장 경로 : data/images/

원본 영상과 영상처리 결과 파일은 위 경로에 저장되며, 검사 정보 및 분석 이력은 Cloud Firestore에 저장됩니다.

애플리케이션을 종료하려면 실행 중인 터미널에서 Ctrl + C를 입력합니다.

다시 실행할 경우 동일한 Streamlit 실행 명령어를 사용합니다.

uv run --locked streamlit run app.py

재실행 후 기존에 등록한 영상 및 저장한 분석 기록이 정상적으로 조회되는지 확인합니다.

## 5. 테스트
모든 테스트 명령어는 프로젝트 최상위 폴더에서 실행합니다.

### 5-1. DICOM 및 영상처리 테스트

1. DICOM 영상 읽기 및 압축 형식 검증
uv run python -m tests.test_dicom_reader

2. DICOM 시리즈 분류 및 정렬 검증
uv run python -m tests.test_dicom_series

3. DICOM 예외 처리 검증
uv run python -m tests.test_dicom_errors

4. Window Width / Window Level 검증
uv run python -m tests.test_windowing

5. ROI 분석 검증
uv run python -m tests.test_roi_analysis

| 테스트 | 실행 전 준비 사항 | 확인 내용 |
| --- | --- | --- |
| test_dicom_reader.py | CQ500 DICOM 데이터 | 영상 디코딩 및 HU 변환 |
| test_dicom_series.py | CQ500-CT-2 전체 288장 | 2개 시리즈 분류 및 정렬 |
| test_dicom_errors.py | 별도 데이터 불필요 | 잘못된 파일 예외 처리 |
| test_windowing.py | 별도 데이터 불필요 | Windowing 및 Pixel Padding |
| test_roi_analysis.py | 별도 데이터 불필요 | ROI 통계, HU 및 면적 계산 |

**DICOM 시리즈 테스트에는 CQ500-CT-2의 전체 시리즈(32장 및 256장)가 필요합니다.**

각 테스트를 실행하여 검증 성공 메시지 및 오류 발생 여부를 확인합니다.

### 5-2. Firebase DB 연동 테스트
2장의 Firebase 설정을 완료한 후 실행합니다.
uv run python -m tests.test_firestore

아래의 결과가 출력되는지 확인합니다.
- Firebase 초기화 성공
- 서비스 계정 인증 성공
- Firestore 클라이언트 생성 성공
- 검사 문서 및 검사 목록 조회
- Firestore 조회 테스트 완료

**신규 데이터베이스의 경우 등록된 검사가 없어 검사 개수가 0으로 표시될 수 있습니다.**

### 5-3. AI 모델 테스트
3장의 AI 모델 가중치 및 DICOM 데이터 준비를 완료한 후 실행합니다.

1. 사전학습 모델 복원 및 추론
uv run python -u tests/test_cnn_lstm_model.py

2. DICOM 시리즈 추론
uv run python -u tests/test_cnn_lstm_dicom.py

3. 전문의 판독 정보 기반 성능 검증
uv run python -u tests/test_cnn_lstm_labels.py

모델 가중치가 정상적으로 로드되고 DICOM 시리즈에 대한 추론이 수행되는지 확인합니다.

정량적 성능 검증에서는 CQ500-CT-0 ~ CQ500-CT-9의 예측 결과와 TP, TN, FP, FN, Accuracy, Recall, Specificity 및 전체 평가 시간이 출력되는지 확인합니다.

### 5-4. 시연용 데이터 기반 기능 테스트

| 검사 ID | 테스트 방법 | 확인 결과 |
| --- | --- | --- |
| STUDY-DEMO-01 | 환자 및 검사 ID 검색 | 해당 검사 조회 |
| STUDY-DEMO-02 | 담당자 배정 및 역할별 로그인 | 배정된 검사의 접근 권한 확인 |
| STUDY-DEMO-03 | 영상처리 3종 적용 및 ROI 선택 | 처리 결과, 통계 및 히스토그램 표시 |
| STUDY-DEMO-04 | 다중 시리즈 조회 | 시리즈별 영상 탐색 |
| STUDY-DEMO-05 | 썸네일 드래그 앤 드롭 | 선택 영상의 뷰어 표시 |
| STUDY-DEMO-06 | AI 뇌출혈 분석 실행 | 출혈 유형별 예측 점수 표시 및 저장 |
| STUDY-DEMO-07 | 확대·축소·이동 및 WW/WL 조절 | 영상 표시 상태 변경 |
| STUDY-DEMO-08 | 검토 메모 및 리포트 조회 | 저장 기록 및 리포트 버전 확인 |

기존 JCloud 배포 환경에 접속하거나 3-4절의 시연 데이터를
등록한 후 위 기능을 순서대로 확인합니다.

상세 테스트 및 실험 결과는 최종 프로젝트 보고서를 참고합니다.

## 6. JCloud 실행 방법

### 6-1. 배포된 서비스 이용
- 서비스 접속 주소 : http://s.jedutools.io:53138

기존 JCloud 배포 환경을 이용하는 경우 Python, Firebase 및 AI 모델을 별도로 설치할 필요가 없습니다.

1. 웹 브라우저에서 서비스 주소에 접속합니다.
2. LMS 제출란에 제공된 역할별 테스트 계정으로 로그인합니다.
3. 등록 담당자 및 검토 담당자 화면에 정상적으로 접근되는지 확인합니다.
4. 5-4절의 시연용 검사를 이용하여 주요 기능을 실행합니다.

### 6-2. JCloud 서버 환경
별도의 JCloud 환경에 프로젝트를 배포하는 경우 다음 실행 환경을 기준으로 구성합니다.

| 구분 | 환경 |
| --- | --- |
| 운영체제 | Ubuntu 24.04.5 LTS |
| CPU | 4vCPU |
| RAM | 약 4GB |
| Python | 3.12 |
| 패키지 관리자 | uv |
| AI 추론 환경 | CPU 기반 PyTorch |
| 내부 서비스 포트 | 8080 |
| 프로젝트 경로 | /home/ubuntu/Term_Project_PACS/ |
| 영구 저장 경로 | /home/ubuntu/pacs-data/ |
| 서비스 관리 | systemd |

### 6-3. JCloud 서버 접속 및 의존성 설치
1. JCloud에서 Ubuntu 인스턴스를 생성하고 SSH 접속 정보와 개인키를 준비합니다.

2. 터미널에서 JCloud가 발급한 SSH 접속 정보를 사용하여 서버에 접속합니다.
ssh -i "개인키_파일_경로" -p SSH포트 ubuntu@서버주소

3. 서버에 Git, curl 및 uv를 설치합니다.
sudo apt update
sudo apt install -y git curl

curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"

4. 프로젝트를 다운로드하고 의존성을 설치합니다.
cd /home/ubuntu

git clone https://github.com/awefs-svg/Term_Project_PACS.git
cd Term_Project_PACS

uv python install 3.12
uv sync --locked

5. 2장 및 3장의 설정 방법을 참고하여 다음 파일을 서버에 배치합니다.
.streamlit/secrets.toml
models/cnn_lstm_ich/best_resnet50.pth

6. 인증 정보 파일의 접근 권한을 설정합니다.

chmod 600 .streamlit/secrets.toml

### 6-4. 영구 저장 공간 설정
원본 의료영상 및 영상처리 결과 파일을 저장하기 위한 디렉터리를 생성합니다.

mkdir -p /home/ubuntu/pacs-data
chmod 700 /home/ubuntu/pacs-data

저장 경로 환경변수를 설정합니다.

export PACS_STORAGE_ROOT=/home/ubuntu/pacs-data

영상 저장 공간을 Git 저장소와 분리하여 코드 업데이트 이후에도 기존 영상 파일이 유지되도록 구성합니다.

### 6-5. 포트 포워딩 및 수동 실행

JCloud 관리 화면에서 외부 서비스 포트와 인스턴스의 내부 포트 8080을 연결합니다.

프로젝트 최상위 폴더에서 다음 명령어를 실행합니다.

uv run --locked streamlit run app.py \
    --server.address 0.0.0.0 \
    --server.port 8080 \
    --server.headless true

JCloud에서 할당받은 외부 접속 주소에 접속하여 로그인 화면을 확인합니다.

신규 배포 환경에서는 4-2절의 방법을 참고하여 시연용 검사 데이터를 등록합니다.

### 6-6. systemd 자동 실행 설정

SSH 연결 종료 및 서버 재부팅 이후에도 서비스가 실행되도록 systemd를 설정합니다.

수동 실행 중인 Streamlit 프로세스가 있다면 Ctrl + C로 종료합니다.

서비스 설정 파일을 생성합니다.

sudo nano /etc/systemd/system/pacs.service

설정 예시:
[Unit]
Description=PACS Medical Image System
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=ubuntu
Group=ubuntu
WorkingDirectory=/home/ubuntu/Term_Project_PACS
Environment="PACS_STORAGE_ROOT=/home/ubuntu/pacs-data"
ExecStart=/home/ubuntu/Term_Project_PACS/.venv/bin/streamlit run app.py --server.address 0.0.0.0 --server.port 8080 --server.headless true
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target

설정을 저장한 후 서비스를 등록하고 실행합니다.
sudo systemctl daemon-reload
sudo systemctl enable --now pacs
sudo systemctl status pacs --no-pager

**Active: active (running)이 표시되는지 확인합니다.**

### 6-7. 코드 업데이트 및 재배포
1. GitHub의 최신 main 브랜치를 배포 환경에 반영하는 경우 다음 명령어를 실행합니다.

cd /home/ubuntu/Term_Project_PACS

git status
git pull --ff-only origin main
uv sync --locked

sudo systemctl restart pacs

2. 배포된 커밋 SHA를 확인합니다.

git rev-parse HEAD

3. 최종 제출 시 GitHub main 브랜치의 커밋 SHA와 JCloud 서버의 커밋 SHA가 일치하는지 확인합니다.

### 6-8. 실행 상태 확인 및 오류 복구

1. 서비스 실행 상태 확인
sudo systemctl status pacs --no-pager

2. 서비스 로그 확인
sudo journalctl -u pacs -n 100 --no-pager

3. 서버 내부 접속 확인
curl -I http://127.0.0.1:8080

4. 자동 실행 설정 확인
sudo systemctl is-enabled pacs

5. 서비스 재시작
sudo systemctl restart pacs

### 6-9. 서비스 유지
- 최종 제출 전 GitHub main 브랜치와 JCloud 배포 버전의 일치 여부를 확인합니다.
- 서비스 재시작 이후 기존 영상 및 분석 기록이 정상적으로 조회되는지 확인합니다.
- 채점 기간 동안 JCloud 인스턴스 및 PACS 서비스를 유지합니다.