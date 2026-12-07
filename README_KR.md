# 환자 맞춤형 상처 분석 및 장기 추적 데모

## 실행 방법

1. 압축 파일 전체를 원하는 폴더에 풉니다. 폴더 안의 파일만 따로 보내지 마세요.
2. Windows 64비트용 Python 3.12를 설치합니다.
3. `run_app.bat`을 더블 클릭합니다. 처음 실행할 때 인터넷을 통해 CPU용 Python 패키지를 설치하므로 시간이 걸릴 수 있습니다.
4. 브라우저에서 `http://localhost:8501`을 엽니다.
5. 앱을 종료하려면 실행 중인 터미널에서 `Ctrl+C`를 누릅니다.

첫 실행 시 프로젝트 내부에 `.venv`가 자동 생성됩니다. 이 폴더는 배포 압축 파일에 넣지 않았습니다.

## Mac에서 실행

1. macOS용 Python 3.12를 설치합니다.
2. 압축을 풀고 터미널에서 프로젝트 폴더로 이동합니다.
3. `bash run_app_mac.command`를 실행합니다.
4. 설치가 끝나면 브라우저에서 `http://localhost:8501`을 엽니다.

Mac용 스크립트는 Mac에 맞는 PyTorch 패키지를 설치합니다. Windows용 `run_app.bat`과 섞어 실행하지 마세요.

## 화면 구성

- 통합 상처 분석: A Recent Fixed와 B STMF Selective 결과를 함께 표시합니다.
- 장기 추적 분석: T01 GT와 후속 방문의 상처 비율 및 조직 구성을 비교합니다.
- Temporal Memory: 실제 참조한 이전 방문을 화살표로 표시합니다.
- 연구 결과: 비교 모델 및 사전 계산 평가 지표를 확인합니다.

일반 분석 화면의 모델은 A Recent Fixed와 B STMF Selective로 고정되어 있습니다. 통합 분석을 실행하면 A는 저장된 Patient_20 T01 GT Memory에서 시작하고, B는 LUTSeg Patient_20 T01의 GT wound/tissue mask로 Memory를 새로 초기화한 뒤 방문 순서대로 계산합니다. 각 통합 실행은 이전에 저장된 B Memory를 다시 쓰지 않도록 별도 실행 ID를 사용합니다.

## 포함 내용

- A 상처 분할 추론 코드와 체크포인트
- B 조직 분할 및 환자별 Temporal Memory 추론 코드와 체크포인트
- Patient_20 데모 이미지, 사전 계산 결과, 평가 자료
- LUTSeg 데이터의 이미지, wound mask 및 tissue mask
- Windows CPU 및 Mac 실행 환경 설정과 실행 스크립트

기본 데모는 Patient_20입니다. B의 T01 환자 Memory는 LUTSeg의 T01 이미지와 GT wound/tissue mask로 초기화되고, T02 이후에는 A의 예측 wound mask를 사용합니다. 방문 처리는 시간 순서대로 진행하세요.

## LUTSeg 데이터 출처

LUTSeg, ksanchez84, Hugging Face Datasets, CC BY 4.0:
https://huggingface.co/datasets/ksanchez84/LUTSeg

`Masks` 폴더에는 조직 분류 GT, `Wound_Masks` 폴더에는 이진 상처 GT가 있습니다. `Masks_RGB`는 시각화 전용입니다.

## 팀원과 공유하기

웹 링크로 함께 사용하려면 이 폴더를 private GitHub repository에 올리고 Streamlit Community Cloud에 연결합니다. Streamlit 앱도 private으로 설정한 뒤, 팀원과 교수님의 이메일을 viewer로 초대합니다. 초대받은 사람은 브라우저에서 앱 링크로 접속할 수 있습니다.

코드를 수정한 뒤 GitHub에 commit/push하면 Cloud 앱이 자동으로 업데이트됩니다. `B_final_package/models`의 모델 파일은 GitHub 100 MiB 단일 파일 제한 때문에 Git LFS로 관리합니다. 앱을 처음 배포할 때 Python 3.12를 선택하고 `B_final_package/app.py`를 entrypoint로 지정하세요.

LUTSeg 공개 데이터와 데모 결과만 포함합니다. 개인 식별 가능하거나 공개/Cloud 사용 허가가 없는 환자 자료는 repository에 추가하지 마세요.

이 프로젝트는 연구 및 교육용 데모입니다. 새 환자나 이미지를 추가하기 전에 이미지와 마스크의 대응 관계 및 환자별 Memory 저장 경로를 확인하세요.
