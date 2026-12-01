from imaging.dicom_reader import read_dicom

# 테스트 데이터
test_cases = [("빈 파일", b"", "비어있습니다"),
              ("잘못된 파일", b"Not a DICOM file", "올바른 DICOM 파일이 아닙니다.")]  

# 예외 처리 테스트
for name, raw, excepted in test_cases:
    print("테스트 항목:", name)
    try:
        read_dicom(raw)
        print("검증 실패: 오류가 발생하지 않았습니다.")
    except ValueError as e:
        print("오류 메시지:", e)
        if excepted in str(e):
            print("검증 성공")
        else:
            print("검증 실패")
    print("-" * 50)