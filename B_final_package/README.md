# B Final Package

## Patient-Adaptive Wound Tissue Segmentation and Longitudinal Monitoring

담당자 B의 최종 조직 분할 및 환자 맞춤형 장기 추적 모델입니다.
추가 학습 없이 추론할 수 있으며 Streamlit UI는 포함하지 않습니다.

## 1. Model Architecture

Multi-scale Tissue Ensemble:

- Original U-Net: 25%
- ROI Focal U-Net: 25%
- Patch U-Net: 50%

세 가지 ResNet34 U-Net의 예측 확률을 결합합니다.
Patch 모델은 overlapping sliding-window 방식으로 추론합니다.

## 2. Available Methods

- Global_MTS: 개인화 없는 기본 모델
- First_Fixed: 최초 방문 특징과 고정 가중치 활용
- First_Adaptive: 최초 방문 특징과 적응형 가중치 활용
- Latest_Memory: 최근 방문의 신뢰도 높은 특징 활용
- STMF_Selective: 적합한 과거 방문 특징의 선택적 활용

Validation에서 선정한 최종 제안 모델은 STMF_Selective입니다.
Test에서 우수했던 First_Fixed도 비교 모델로 제공합니다.

## 3. Installation

Python 3.12 환경에서 검증했습니다.

    pip install -r requirements.txt

GPU 사용을 권장합니다.
PyTorch 및 torchvision은 운영체제와 CUDA 환경에 맞춰 설치하십시오.

## 4. Input Format

RGB image:
- numpy.ndarray
- Shape: (H, W, 3)
- dtype: uint8
- RGB channel order

Wound mask:
- Shape: (H, W)
- Binary values: 0/1 or 0/255
- RGB 영상과 동일한 해상도

최초 방문에는 GT wound mask와 GT tissue mask가 필요합니다.
이후 방문에는 A의 예측 wound mask만 사용합니다.

## 5. Tissue Label Mapping

- 0: Background
- 1: Epithelial tissue
- 2: Slough
- 3: Granulation tissue
- 4: Necrotic tissue
- 5: Other

최초 방문 GT에서 255는 ignore label로 허용됩니다.
예측 마스크는 원본 영상과 동일한 해상도의 uint8 배열입니다.

## 6. Load Model

    from tissue_inference import TissueInference

    engine = TissueInference(device="cuda", seed=42)

CPU 옵션도 제공하지만 전체 재현성은 CUDA 환경에서 검증했습니다.

## 7. Global Prediction

최초 방문 GT가 없는 경우 기본 모델을 사용할 수 있습니다.

    result = engine.predict_global(
        rgb=image,
        wound_mask=A_predicted_wound_mask
    )

    mask = result["mask"]
    ratios = result["ratios"]

## 8. Initialize Patient

    info = engine.initialize_patient(
        patient_id="Patient_1",
        rgb=first_image,
        wound_mask=first_gt_wound,
        tissue_mask=first_gt_tissue
    )

## 9. Sequential Prediction

    result = engine.predict(
        patient_id="Patient_1",
        visit=2,
        rgb=current_image,
        wound_mask=A_predicted_wound_mask
    )

    output = result["methods"]["STMF_Selective"]

    mask = output["mask"]
    ratios = output["ratios"]
    change_previous = output["change_from_previous_pp"]
    change_first = output["change_from_first_pp"]
    alpha = output["alpha"]

predict() 한 번으로 다섯 가지 방법의 결과가 반환됩니다.
Memory는 모든 예측 완료 후 한 번만 업데이트됩니다.

비교 모델 결과:

    global_result = result["methods"]["Global_MTS"]
    fixed_result = result["methods"]["First_Fixed"]

## 10. Memory Save and Load

    engine.save_state("patient_memory.json")

    engine.load_state("patient_memory.json")

    history = engine.get_history("Patient_1")

주의사항:

- 방문은 반드시 시간 순서대로 처리합니다.
- 동일 방문을 중복 추론하지 않습니다.
- Streamlit rerun 시 기존 결과를 재사용합니다.
- 방문 수정 시 이전 상태로 복원하거나 처음부터 다시 처리합니다.
- save_state는 engine의 전체 환자 상태를 저장합니다.
- 웹 사용자의 환자 상태 및 저장 경로를 분리해야 합니다.
- 연구 재현 시 최초 방문 등록 순서와 Query 처리 순서도 유지합니다.

## 11. Visualization

    from tissue_inference import colorize_mask, overlay_mask

    colored_mask = colorize_mask(mask)

    overlay = overlay_mask(
        current_image,
        mask,
        alpha=0.45
    )

## 12. Quantitative Results

ratios:
전체 예측 조직 픽셀 중 각 조직의 구성 비율 (%).

change_from_previous_pp:
직전 방문 대비 조직 구성 비율 변화량 (pp).

change_from_first_pp:
최초 방문 대비 조직 구성 비율 변화량 (pp).

이 값들은 물리적 상처 면적이나 임상적 회복률을 의미하지 않습니다.

## 13. Temporal Memory Configuration

- Feature: Direct CLAHE Lab
- Maximum alpha: 0.7
- Fixed alpha: 0.5
- Query confidence: 0.65
- Update confidence: 0.90
- Minimum pixels: 100
- Maximum samples: 10000
- Maximum feature distance: 3.0
- Prediction reliability factor: 0.5

세 가지 U-Net과 최종 Ensemble의 클래스 예측이 일치하는
신뢰도 높은 픽셀을 이용하여 Memory를 업데이트합니다.

## 14. Evaluation Results

A Recent Fixed + B STMF Selective

Validation:
- Macro Dice: 0.3218
- GT-present Dice: 0.4820
- Tissue Ratio MAE: 12.1579 pp
- Consecutive Change MAE: 12.9718 pp

Test:
- Macro Dice: 0.2507
- GT-present Dice: 0.3281
- Tissue Ratio MAE: 9.9782 pp
- Consecutive Change MAE: 13.4355 pp

Test First Fixed comparison:
- GT-present Dice: 0.3590
- Tissue Ratio MAE: 8.8107 pp
- Consecutive Change MAE: 11.4685 pp

상세 결과는 evaluation 폴더를 참고하십시오.

## 15. Reproduction Verification

- Test patients: 5
- Query images: 25
- Inference methods: 5
- Total mask comparisons: 125
- Full image agreement: 100%
- Wound region agreement: 100%
- Ratio consistency: PASS
- Longitudinal consistency: PASS
- Memory save/load: PASS

100%는 기존 연구 코드와 전달용 추론 모듈의 결과 일치율이며,
조직 분할 정확도가 100%라는 의미가 아닙니다.

## 16. Limitations

- 제한적인 학습 데이터 및 환자 수
- 반복적인 Validation 모델 선택
- 이전 Test 결과 확인 이력으로 인한 탐색적 평가 한계
- 희소 조직과 Other 조직의 낮은 분할 성능
- Temporal Memory의 제한적인 추가 개선 효과
- 환자 특이성의 일관된 우수성 미확인
- 최초 방문 GT 조직 마스크 필요
- 실제 방문 간격 및 물리적 면적 정보 부족

본 모델은 연구 및 교육 목적의 프로토타입이며,
임상적으로 검증된 진단 및 치료 시스템이 아닙니다.

Developer: Park Sunmin
Role: B - Tissue Segmentation and Longitudinal Monitoring
