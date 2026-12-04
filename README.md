# PACS
초급프로젝트(PBL) 텀프로젝트로 진행하는 교육용 뇌 CT 기반 의료영상 관리 및 영상처리 시스템입니다.

## 1. 프로젝트 소개
Python과 Streamlit을 활용해 의료영상의 등록, 조회, 영상처리 및 검토 기능을 제공하는 웹 기반 PACS 프로토타입을 개발하는 프로젝트입니다.

실제 PACS의 작업 흐름을 참고해 오른쪽 워크리스트에서 검사를 선택, 왼쪽 영상 뷰어에서 영상을 조회하거나 과거 영상과 비교할 수 있도록 구현할 예정입니다.

## 2. 초기 개발 환경 
11주차 PBL 이미지 처리 및 Streamlit 실습 코드를 기반으로 프로젝트의 초기 환경을 구성했습니다.

**"현재 구현된 내용**
1. Streamlit을 활용한 PACS 기본 웹 화면 구성
2. 왼쪽 영상 뷰어, 오른쪽 워크리스트 영역 구성
3. PNG/JPEG 이미지 업로드 및 미리보기 표시
4. 현재 영상과 과거 영상을 나란히 표시하는 비교 화면 구성
5. 버튼을 이용한 영상 열기 및 초기화 기능
6. OpenCV와 NumPy를 활용한 이미지 읽기
7. 영상처리, ROI 분석, 검토 및 이력 관리 영역 구성

DICOM 영상 지원과 뇌 CT 시리즈 탐색 기능은 현재 개발 중입니다. Firebase Aunthentication 및 Cloud FireStore의 기본 연동 코드는 구성되어 있으며, 일부 기능은 실제 실행 환경에서 추가 검증이 필요합니다.

## 3. 개발 및 실행 환경
- **Language / Package Manager:** Python 3.12, `uv`
- **Framework & Libraries:** Streamlit, OpenCV (`opencv-python-headless`), NumPy, Matplotlib/Plotly
- **Auth & Database:** Firebase Authentication, Cloud Firestore, Firebase Storage (또는 JCloud 영구 볼륨)
- **Deploy:** JCloud

## 4. 설치 및 로컬 실행 방법

1. 저장소 클론 및 의존성 설치
--- 
   git clone https://github.com/awefs-svg/Term_Project_PACS.git
   cd Term_Project_PACS
   uv sync
---
2. Firebase 관련 기능을 사용하려면 '.streamlit/secrets.toml'에 개발용 인증 정보를 설정해야 합니다.
3. Streamlit 실행
---
uv run streamlit run app.py
---

## 5. 초기 기능 사용 방법

1. Firebase 계정으로 로그인을 합니다.
2. 오른쪽 워크리스트 영역에 PNG/JPEG 이미지를 업로드합니다.
3. 업로드한 이미지의 미리보기를 확인합니다.
4. 현재 영상으로 열기 또는 과거 영상으로 열기 버튼을 클릭합니다.
5. 왼쪽 영상 뷰어에서 두 영상을 나란히 확인합니다.
6. 영상 초기화 버튼으로 표시된 영상을 초기화할 수 있습니다.

## 6. 향후 개발 계획

- 환자 및 검사 등록, 검색, 조회 기능
- 검사별 영상 썸네일 목록 및 판독문 조회
- 영상 썸네일 드래그 앤 드롭을 통한 좌측 영상 뷰어 표시
- 현재 영상과 과거 영상의 나란히 보기 및 비교 기능
- DICOM 영상 지원 및 메타데이터 추출
- 검사별 CT 시리즈 선택 및 슬라이스 탐색
- HU 변환 및 Window Width/Level 조절 기능
- 영상 확대, 축소, 이동, 초기화 및 비교 기능
- 영상처리 알고리즘 3종 이상 구현
- ROI 선택, 통계 및 히스토그램 분석
- HU 기반 후보 영역 추출 및 정량 분석
- 영상처리 및 분석 결과 내보내기
- 검토 담당자 배정 및 검사 진행 상태 관리
- 판독 메모, 요약 리포트 및 처리 이력 저장 및 조회
- 의료영상 및 영상처리 결과 영구 저장
- Firebase Authentication 및 Firestore 연동
- 사용자 역할별 접근 권한 관리
- 영상처리 알고리즘 및 시스템 기능 검증
- JCloud 배포

## 7. 참고 자료

- 초급프로젝트(PBL) 11주차 이미지 처리 및 Streamlit 실습
- 초급프로젝트(PBL) 12주차 PBL 인식앱 실패사례와 개선
- 초급프로젝트(PBL) 13주차 PBL DICOM task 이미지 처리
- 의료영상과 PACS 특강
- ChatGPT(GPT-6) => 개발 과정에서 코드 구성 참고

## AI 뇌출혈 분석 모델 설치
해당 프로젝트는 CNN-LSTM ResNet50 기반 사전학습 모델을 활용해 CT 시리즈 단위 뇌출혈 분류를 수행합니다.

**모델 출처**
- GitHub : https://github.com/vinbigdata-medical/midl2020-cnnlstm-ich
- 사전학습 가중치 : https://www.kaggle.com/dattran2346/midl2020-cnn-lstm

**설치 방법**
1. 위 Kaggal 링크에서 best_resnet50.pth 파일을 다운로드합니다.
2. 프로젝트 최상위 폴더에 models/cnn_lstm_ich 디렉터리를 생성합니다.
3. 다운로드한 가중치 파일을 아래 경로에 배치합니다.
=> models/cnn_lstm_ich/best_resnet50.pth
4. 프로젝트 의존성을 설치합니다.
=> uv sync
5. PACS를 실행합니다.
=> uv run streamlit run app.py

모델 가중치 파일은 용량이 크므로 Git 저장소에 포함하지 않습니다. AI 분석 기능을 사용하려면 별도의 가중치 설치가 필요합니다. 해당 AI 분석 기능은 교육용으로 구현되었으며 실제 의료 진단을 대체하지 않습니다.

**DICOM 의료영상 준비 방법**
- 데이터셋: CQ500
- 제공 기관: Qure.ai
- 다운로드: https://academictorrents.com/details/47e9d8aab761e75fd0a81982fa62bddf3a173831
- 파일 형식: DICOM (.dcm)

1. 위 링크에 접속하여 데이터셋의 이용 조건을 확인합니다.
2. Torrent 파일을 다운로드하고 qBittorrent 등의 프로그램으로 필요한 검사 데이터를 다운로드합니다.
3. AI 성능 검증을 재현하는 경우 CQ500-CT-0부터 CQ500-CT-9까지 총 10개의 검사 데이터와 reads.csv 파일을 다운로드합니다.
4. 프로젝트 최상위 폴더에 data/samples/brain_ct 디렉터리를 생성합니다.
5. 검사 데이터의 압축을 해제하고 기존 검사 및 시리즈 폴더 구조를 유지한 상태로 아래 경로에 배치합니다.
=> data/samples/brain_ct/
6. 전문의 판독 정답 파일인 reads.csv를 아래 경로에 배치합니다.
=> data/samples/reads.csv

* reads.csv는 모델 성능 검증에만 사용하며 실제 AI 분석 기능을 실행할 때는 필요하지 않습니다.

* PACS에서 AI 분석을 수행하려면 준비한 DICOM 검사 데이터를 영상 등록 기능을 통해 등록해야 합니다.

**AI 모델 검증 방법**
AI 모델 검증 방법
: 모든 명령어는 프로젝트 최상위 폴더에서 실행합니다.

- 사전학습 모델 복원 및 추론 테스트
=> uv run python -u tests/test_cnn_lstm_model.py

- 실제 DICOM 시리즈 추론 테스트
=> uv run python -u tests/test_cnn_lstm_dicom.py

- 전문의 판독 정답 기반 성능 검증
=> uv run python -u tests/test_cnn_lstm_labels.py

**데이터 저장 및 배포**
- 원본 DICOM 파일: 파일 저장 공간
- OpenCV 영상처리 결과 PNG: 파일 저장 공간
- AI 모델 가중치: models/cnn_lstm_ich/best_resnet50.pth
- 환자·검사 정보 및 영상 경로: Cloud Firestore
- AI 분석 결과 및 영상처리 이력: Cloud Firestore

**JCloud 배포 시 유의사항**
- 모델 가중치 파일은 Git 저장소에 포함되지 않으므로 JCloud 배포 시에도 서버의 프로젝트 최상위 폴더를 기준으로 models/cnn_lstm_ich/best_resnet50.pth 경로에 별도로 배치해야 합니다.

- 원본 DICOM 의료영상 및 영상처리 결과 PNG는 JCloud의 영구 저장 공간에 보관하며, 파일 경로와 AI 분석 결과 및 분석 이력은 Cloud Firestore에 저장합니다.

- JCloud 배포가 완료된 이후에는 사용자가 별도로 모델 가중치를 설치할 필요 없이 웹 브라우저를 통해 AI 분석 기능을 이용할 수 있습니다.