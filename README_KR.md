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

- 통합 상처 분석: 사진 업로드, 상처·조직 분석, 이전 사진 및 비율 비교를 제공합니다.
- 장기 추적 분석: 등록 날짜별 상처 비율과 조직 구성 변화를 보여 줍니다.

## 개인 상처 사진을 사용하는 로컬 모드

`run_app.bat`(Windows) 또는 `run_app_mac.command`(Mac)으로 실행하면 로컬 환자 모드가 켜집니다. 통합 상처 분석에서 사용자 ID를 입력해 기존 기록을 불러오거나 새 ID로 등록한 다음, JPG/JPEG/PNG 사진을 올리고 분석을 시작합니다. 사진, 마스크, 분석 결과, 환자별 A/B Memory는 프로젝트 폴더의 `patient_records/`에 저장되며 앱을 다시 실행해도 남습니다.

일반 사용자 화면에서는 ID와 사진만 입력합니다. GT 파일이나 모델 선택은 표시하지 않으며, 사진을 기준으로 상처 영역과 조직 구성을 분석합니다. Windows/Mac 로컬 모드에서는 이전 사진, 비율, 변화 그래프가 이 컴퓨터에 저장됩니다.

## 웹 시연 모드 및 샘플 데이터

`MIP_STORAGE_MODE=local` 없이 실행되는 웹 모드는 실제 이미지 업로드와 분석을 지원합니다. 웹에서 등록한 사진과 방문 기록은 현재 브라우저 세션의 메모리에만 있으며, 앱 재시작이나 세션 종료 후 유지되지 않습니다. 여러 사용자의 기록을 장기간 보관해야 한다면 외부 데이터베이스를 연결해야 합니다. 수업 시연용 이미지는 `sample_data_for_demo.zip`을 사용하세요. 이 예시는 공개 LUTSeg CC BY 4.0 데이터셋에서 가져왔으며 출처 표기를 유지해야 합니다.


ID는 입력만으로 조회되며 PIN이나 별도 인증은 설정하지 않습니다. 따라서 앱과 파일에 접근할 수 있는 사람은 해당 ID의 기록을 볼 수 있으니 신뢰하는 개인 컴퓨터에서만 사용하세요. `patient_records/`는 GitHub에 올라가지 않도록 제외했습니다. 이 로컬 기록은 Cloud와 동기화되지 않으며, Streamlit Community Cloud의 파일 저장소는 영구 보관용으로 보장되지 않습니다.

상처 비율은 사진 픽셀에서 계산한 영상 기반 비율이며, 실제 물리적 상처 면적이나 임상적 회복률을 뜻하지 않습니다.

연구용 모델, GT 및 Temporal Memory 코드는 프로젝트에 유지되지만 일반 사용자 메뉴에는 노출하지 않습니다.

## 포함 내용

- A 상처 분할 추론 코드와 체크포인트
- B 조직 분할 및 환자별 Temporal Memory 추론 코드와 체크포인트
- Patient_20 데모 이미지, 사전 계산 결과 및 연구 평가 자료
- LUTSeg 데이터의 이미지, wound mask 및 tissue mask
- Windows CPU 및 Mac 실행 환경 설정과 실행 스크립트

기본 데모는 Patient_20입니다. B의 T01 환자 Memory는 LUTSeg의 T01 이미지와 GT wound/tissue mask로 초기화되고, T02 이후에는 A의 예측 wound mask를 사용합니다. 방문 처리는 시간 순서대로 진행하세요.

## LUTSeg 데이터 출처

LUTSeg, ksanchez84, Hugging Face Datasets, CC BY 4.0:
https://huggingface.co/datasets/ksanchez84/LUTSeg

`Masks` 폴더에는 조직 분류 GT, `Wound_Masks` 폴더에는 이진 상처 GT가 있습니다. `Masks_RGB`는 시각화 전용입니다.

## 팀원과 공유하기

사전 등록된 연구용 데모를 팀과 공유하려면 private GitHub repository와 Streamlit Community Cloud를 사용할 수 있습니다. 개인 상처 사진 모드는 로컬에서만 사용하고, 그 기록은 Cloud 링크와 공유되지 않습니다. Cloud의 로컬 파일 저장소는 영구 보관용으로 보장되지 않습니다.

코드를 수정한 뒤 GitHub에 commit/push하면 Cloud 앱이 자동으로 업데이트됩니다. `B_final_package/models`의 모델 파일은 GitHub 100 MiB 단일 파일 제한 때문에 Git LFS로 관리합니다. 앱을 처음 배포할 때 Python 3.12를 선택하고 `B_final_package/app.py`를 entrypoint로 지정하세요.

LUTSeg 공개 데이터와 데모 결과만 포함합니다. 개인 식별 가능하거나 공개/Cloud 사용 허가가 없는 환자 자료는 repository에 추가하지 마세요.

이 프로젝트는 연구 및 교육용 데모입니다. 새 환자나 이미지를 추가하기 전에 이미지와 마스크의 대응 관계 및 환자별 Memory 저장 경로를 확인하세요.
