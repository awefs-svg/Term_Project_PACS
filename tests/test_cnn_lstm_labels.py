import csv
import time
from pathlib import Path
from test_cnn_lstm_model import load_model, LABELS
from test_cnn_lstm_dicom import load_series, analyze_series

BASE_DIR = Path(__file__).resolve().parents[1]
CSV_PATH = (BASE_DIR / "data" / "samples" / "reads.csv")
THRESHOLD = 0.5

# 모델 출력 클래스와 CQ500 정답 클래스 연결
LABEL_MAP = {"any": "ICH",
             "intraparenchymal": "IPH",
             "intraventricular": "IVH",
             "subarachnoid": "SAH",
             "subdural": "SDH",
             "epidural": "EDH",}

# 검사별 평가 대상 시리즈
SERIES_MAP = {"CQ500-CT-0": "CT Plain",
              "CQ500-CT-1": "CT 2.55mm",
              "CQ500-CT-2": "CT 5mm",
              "CQ500-CT-3": "CT Plain",
              "CQ500-CT-4": "CT 5mm",
              "CQ500-CT-5": "CT Plain 3mm",
              "CQ500-CT-6": "CT 3.753.75mm Plain",
              "CQ500-CT-7": "CT Plain",
              "CQ500-CT-8": "CT HELICAL",
              "CQ500-CT-9": "CT 55mm Plain",}

# CQ500 전문의 판독 정답 불러오기
def load_ground_truth():
    ground_truth = {}
    with open(CSV_PATH, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            case_name = row["name"].strip()
            if case_name not in SERIES_MAP:
                continue
            if case_name in ground_truth:
                raise ValueError(f"중복 검사: {case_name}")
            labels = {}
            for label in LABELS:
                cq_label = LABEL_MAP[label]
                # 전문의 3명의 판독 결과
                votes = [row[f"R{i}:{cq_label}"].strip()
                         for i in range(1, 4)]
                # 정답 데이터 유효성 확인
                if any(vote not in ("0","1") for vote in votes):
                    raise ValueError(f"잘못된 판독 값: " f"{case_name}, {label}, {votes}")
                votes = [int(vote) for vote in votes]

                # 3명 중 2명 이상 양성이면 양성
                labels[label] = int(sum(votes) >= 2)
            ground_truth[case_name] = labels
        # 평가 대상 검사 누락 확인
        missing = set(SERIES_MAP) - set(ground_truth)
        if missing:
            raise ValueError(f"정답이 없는 검사: {sorted(missing)}")
        return ground_truth

def main():
    ground_truth = load_ground_truth()
    model = load_model()

    # 출혈 유형별 평가 결과 저장
    results = { label: {"TP":0, "TN":0, "FP":0, "FN":0}
               for label in LABELS }
    start_time = time.perf_counter()

    # 10개 검사 순차 분석
    for case_name, series_name in SERIES_MAP.items():
        print(f"\n검사: {case_name}")
        print("시리즈:", series_name)

        datasets = load_series(case_name, series_name)
        scores, study_scores = analyze_series(model, datasets)

        # 출혈 유형별 예측과 정답 비교
        for label, score in zip(LABELS, study_scores):
            probability = score.item()
            prediction = int(probability >= THRESHOLD)
            truth = ground_truth[case_name][label]

            if prediction == 1 and truth == 1:
                result = "TP"
            elif prediction == 0 and truth == 0:
                result = "TN"
            elif prediction == 1 and truth == 0:
                result = "FP"
            else:
                result = "FN"                
            results[label][result] += 1

            print(f"{label}: {probability:.2%} |"
                  f"예측: {prediction} |"
                  f"정답: {truth} | {result}")
    for label in LABELS:
        tp = results[label]["TP"]
        tn = results[label]["TN"]
        fp = results[label]["FP"]
        fn = results[label]["FN"]
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        recall = tp / (tp + fn) if tp + fn else None
        specificity = tn / (tn + fp) if tn + fp else None

        print(f"\n{label}")
        print(f"TP: {tp}, TN: {tn}, FP: {fp}, FN: {fn}")
        print(f"Accuracy: {accuracy:.2%}")            
        print(f"Recall:", f"{recall:.2%}" if recall is not None else "N/A")
        print("Specificity:", f"{specificity:.2%}" if specificity is not None else "N/A")
    print(f"\n전체 평가 시간: {time.perf_counter() - start_time:.2f}초")

if __name__ == "__main__":
    main()
        
