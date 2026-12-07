# PACS
초급프로젝트(PBL) 텀프로젝트로 진행하는 교육용 뇌 CT 기반 의료영상 관리 및 영상처리 시스템입니다.

## 1. 프로젝트 소개
Python과 Streamlit을 활용해 의료영상의 등록, 조회, 영상처리 및 검토 기능을 제공하는 웹 기반 PACS 프로토타입을 개발하는 프로젝트입니다.

실제 PACS의 작업 흐름을 참고해 오른쪽 워크리스트에서 검사를 선택, 왼쪽 영상 뷰어에서 영상을 조회하거나 과거 영상과 비교할 수 있도록 구현할 예정입니다.

해당 시스템은 교육용 모의 케이스 전용이며 실제 의료 진단 및 임상적 판단을 목적으로 사용하지 않습니다.

## 2. 주요 구현 기능

### 2-1. 환자 및 검사 관리
- Firebase Authentication 기반 로그인
- 등록 담당자 및 검토 담당자 역할 구분
- 환자 및 검사 등록, 검색, 조회
- 검토 담당자 배전 및 검사 상태 관리
- 사용자 역할 및 배정 검사 기반 접근 권한 관리

### 2-2. 의료영상 조회 및 비교
- PNG, JPEG, DICOM 영상 지원
- 검사별 CT 시리즈 및 슬라이스 탐색
- 영상 썸네일 드래그 앤 드롭
- 현재 영상 및 과거 영상 비교
- 동일 환자 검사 영상 비교 제한
- 영상 확대, 축소, 이동 및 초기화
- DICOM 메타데이터 조회
- HU 기반 Window Width / Window Level 조절

### 2-3. 영상처리 및 ROI 분석
- CLAHE 기반 대비 향상
- Gaussian Blur 기반 노이즈 완화
- Canny Edge Detection 기반 경계 검출
- 원본 및 처리 결과 영상 비교
- ROI 영역 선택
- ROI 통계 및 히스토그램 분석
- 원본 HU 기반 정량 분석
- 영상처리 결과 저장 및 설정 재현

### 2-4. AI 뇌출혈 분석
- CNN-SLTM ResNet50 기반 CT 시리즈 단위 분석
- AI 분석 메뉴 선택 시 자동 분석
- 전체 뇌출혈 및 5개 출혈 유형별 예측 점수 표시
- 모델 캐싱 및 CNN 배치 처리
- 분석 진행률 및 소요 시간 표시
- 동일 시리즈 분석 결과 재사용
- AI 분석 결과 저장 및 조회

### 2-5. 검토 및 판독 관리
- 검토 담당자 배정
- 검사 진행 상태 관리
- 판독 메모 및 요약 리포트
- 영상처리 및 AI 분석 이력 저장
- 기존 영상처리 설정 조회 및 재현

### 2-6. 사용자 인터페이스
- 현재 영상, 과거 영상, 검토 워크리스트 영역 구성
- 영상 뷰어 및 워크리스트 높이 통일 
- 영상처리 및 ROI, AI 분석, 검토 및 판독, 분석 이력 메뉴 구성
- 기능별 Python 모듈 분리
- 영상 조회 및 분석 화면의 사용자 편의성 개선

## 3. 개발 및 실행 환경
| 구분 | 사용 기술 |
| --- | --- |
| Language | Python 3.12 |
| Package Manager | uv |
| Web Framework | Streamlit |
| Image Processing | OpenCV, NumPy |
| DICOM Processing | pydicom |
| AI Framework | PyTorch, torchvision |
| Database | Cloud Firestore |
| Deployment | JCloud |
| Version Control | Git, GitHub |

**초기 개발 환경은 초급프로젝트 Streamlit 실습 코드를 기반으로 구성했습니다.**

## 4. 시스템 구조 및 데이터 관리
사용자 브라우저에서 Streamlit 기반 PACS에 접속하며, Python을 이용해 의료영상 조회, 영상처리 및 AI 분석을 수행합니다.

사용자 인증에는 Firebase Authentication을 사용하며, 검사 정보와 분석 결과 및 업무 이력은 Cloud Firestore에 저장합니다.

JCloud 배포 시 원본 영상 및 영상처리 결과는 영구 저장 공간에 보관하도록 구성할 예정입니다. 영상 파일과 업무 데이터의 저장 위치를 구분하며, 앱 재시작 이후에도 기존 원본 영상, 처리 결과 및 기록을 다시 조회할 수 있도록 합니다.

## 5. 설치 및 로컬 실행 방법

### 5-1. 저장소 클론 및 의존성 설치

git clone https://github.com/awefs-svg/Term_Project_PACS.git

cd Term_Project_PACS

uv sync

### 5-2. Firebase 인증 설정
프로젝트 최상위 폴더에 .streamlit 디렉터리를 생성하고, secrets.toml에 Firebase 연동에 필요한 인증 정보를 설정합니다. 

Firebase Authentication과 Cloud Firestore를 사용할 수 있도록 프로젝트 및 사용자 역할 정보를 구성해야 합니다.

인증 정보 및 서비스 계정 비공개 키는 보안을 위해 Git 저장소에 포함하지 않았습니다.

### 5-3. AI 모델 설치
AI 분석 기능을 이용하려면 8장의 AI 모델 설치 방법에 따라 사전학습 가중치 파일을 준비합니다.

### 5-4. Streamlit 실행
uv run streamlit run app.py
- 로컬 접속 주소 : http://localhost:8501

## 6. 주요 기능 사용 방법

### 6-1. 테스트 계정
| 계정 | 역할 |
| --- | --- |
| uploader@test.com | 등록 담당자 |
| reviewer@test.com | 검토 담당자 |

테스트 계정의 비밀번호는 test1234입니다.

### 6-2. 등록 담당자
1. 등록 담당자 계정으로 로그인합니다.
2. 모의 환자 및 검사 정보를 입력합니다.
3. DICOM 시리즈 또는 일반 영상 파일을 등록합니다.
4. 등록된 검사 및 영상 정보를 확인합니다.

### 6-3. 검토 담당자
1. 검토 담당자 계정으로 로그인합니다.
2. 워크리스트에서 배정된 환자 및 검사를 선택합니다.
3. 영상 썸네일을 현재 또는 과거 영상 뷰어에 드래그합니다.
4. 슬라이스 탐색 및 영상 비교를 수행합니다.
5. 확대, 축소, 이동 및 WW/WL 기능을 이용합니다.
6. 영상처리 및 ROI 메뉴에서 분석을 수행합니다.
7. AI 분석 메뉴에서 CT 시리즈 단위 분석 결과를 확인합니다.
8. 검토 및 판독 메뉴에서 검사 상태와 판독 메모를 관리합니다.
9. 분석 이력 메뉴에서 기존 분석 결과를 조회하거나 영상처리 설정을 재현합니다.

## 7. AI 뇌출혈 분석 모델 설치
해당 프로젝트는 CNN-LSTM ResNEt50 기반 사전학습 모델을 활용해 CT 시리즈 단위 뇌출혈 분류를 수행합니다

### 7-1. 모델 출처
- 모델 구조 및 참고 코드 : https://github.com/vinbigdata-medical/midl2020-cnnlstm-ich

- 사전학습 가중치 : https://www.kaggle.com/datasets/dattran2346/midl2020-cnn-lstm

모델 및 가중치를 사용하기 전에 해당 저장소와 배포 페이지의 이용 조건을 확인해야 합니다.

### 7-2. 설치 방법
1. 위 Kaggle 링크에서 best_resnet50.pth 파일을 다운로드합니다.
2. 프로젝트 최상위 폴더에 models.cnn_lstm_ich/ 디렉터리를 생성합니다.
3. 다운로드한 가중치 파일을 models/cnn_lstm_ich/best_resnet50.pth 경로에 배치합니다.
4. 프로젝트 의존성을 설치합니다 
uv sync
5. PACS를 실행합니다.
uv run streamlit run app.py

### 7-3. AI 분석 항목

| 항목 | 설명 |
| --- | --- |
| any | 전체 뇌출혈 예측 점수 |
| intraparenchymal | 뇌실질내출혈 |
| intraventricular | 뇌실내출혈 |
| subarachnoid | 지주막하출혈 |
| subdural | 경막하출혈 |
| epidural | 경막외출혈 |

분류 기준값은 0.5이며, 표시되는 수치는 모델의 예측점수입니다. 해당 분석 기능은 교육용으로 구현되었으며 실제 의료 진단이나 검증된 임상 성능을 의미하지 않습니다.

## 8. DICOM 의료영상 데이터 준비

### 8-1. 데이터 출처
- 데이터셋 : CQ500
- 제공 기관: Qure.ai
- 다운로드 : https://academictorrents.com/details/47e9d8aab761e75fd0a81982fa62bddf3a173831
- 파일 형식 : DICOM(.dcm)
- 이용 목적 : 교육용 의료영상 조회, 영상처리 및 AI 분석 검증

공개 데이터의 원본 배포처에서 이용 조건을 확인하고 해당 조건을 준수해 사용합니다. 

### 8-2. 데이터 준비 방법
1. 위 다운로드 링크에 접속해 데이터셋의 이용 조건을 확인합니다.
2. Torrent 파일을 다운로드하고 qBittorrent 등의 프로글매을 이용해 필요한 검사 데이터를 다운로드합니다.
3. AI 모델 검증을 재현하는 경우 CQ500-CT-0 ~ CQ500-CT-0까지 총 10개의 검사 데이터와 reads.csv 파일을 준비합니다.
4. 프로젝트 최상위 폴더에 data/samples/brain_ct/ 디렉터리를 생성합니다.
5. 검사 데이터의 압축을 해제하고 기존 검사 및 시리즈 폴더 구조를 유지한 상태로 배치합니다.
6. 전문의 판독 정보 파일인 reads.csv를 data/samples/reads.csv 경로에 배치합니다.

reads.csv는 모델 성능 검증에만 사용하며 일반적인 AI 분석 기능 실행에는 필요하지 않습니다.

PACS에서 AI 분석을 수행하려면 준비한 DICOM 데이터를 영상 등록 기능을 통해 등록해야 합니다.

## 9. 기능 및 AI 모델 검증
모든 명령어는 프로젝트 최상위 폴더에서 실행합니다.

### 9-1. AI 모델 검증
1. 사전학습 모델 복원 및 추론 테스트
uv run python -u tests/test_cnn_lstm_model.py

2. DICOM 시리즈 추론 테스트 
uv run python -u tests/test_cnn_lstm_dicom.py

3. 전문의 판독 정보 기반 성능 검증
uv run python -u tests/test_cnn_lstm_labels.py

### 9-2. 주요 기능 검증 항목
- Firebase 로그인 및 역할별 접근 권ㄴ한
- 환자 및 검사 등록과 조회
- DICOM 영상 등록 및 슬라이스 탐색
- 현재 및 과거 영상 비교
- 확대, 축소, 이동 및 WW/WL 조절
- CLAHE, Gaussian Blur, Canny Edge Detection
- ROI 통계 및 HU 기반 정량 분석
- AI 분석 및 결과 저장
- 판독 메모 및 검사 상태 관리
- 분석 이력 조회 및 설정 재현
- 앱 재시작 이후 저장 데이터 조회

## 10. AI 활용 및 참고 자료
1. 참고 자료
- 초급프로젝트(PBL) 11주차 이미지 처리 및 Streamlit 실습
- 초급프로젝트(PBL) 12주차 인식앱 실패사례와 개선
- 초급프로젝트(PBL) 13주차 PBL DICOM task 이미지 처리

2. AI 활용
- 프로젝트 기능 설계 도움
- 영상처리 및 DICOM 처리 기능 설계 및 제안
- AI 모델 연동 및 추론 최적화
- 기능별 코드 모듈화

**JCloud 배포 시 유의사항**
- 모델 가중치 파일은 Git 저장소에 포함되지 않으므로 JCloud 배포 시에도 서버의 프로젝트 최상위 폴더를 기준으로 models/cnn_lstm_ich/best_resnet50.pth 경로에 별도로 배치해야 합니다.

- 원본 DICOM 의료영상 및 영상처리 결과 PNG는 JCloud의 영구 저장 공간에 보관하며, 파일 경로와 AI 분석 결과 및 분석 이력은 Cloud Firestore에 저장합니다.

- JCloud 배포가 완료된 이후에는 사용자가 별도로 모델 가중치를 설치할 필요 없이 웹 브라우저를 통해 AI 분석 기능을 이용할 수 있습니다.