# mri-preprocess

T1w MRI 전처리 파이프라인 (ANTsPy 기반)

| 단계 | 구현 |
|---|---|
| 1. Bias Field Correction | N4ITK (`ants.n4_bias_field_correction`) |
| 2. Skull Stripping | MNI152 head 템플릿에 SyN 정합 → 템플릿 brain mask를 원래 공간으로 역변환 |
| 3. Intensity Normalization | 뇌 내부 기준 Z-score(기본) 또는 Min-Max(0.5–99.5 퍼센타일), 배경 = 0 |
| 4. Spatial Standardization | 같은 정합으로 MNI152NLin2009cAsym 1mm 격자(193×229×193)로 리샘플링 |

## 설치

```bash
pip install -r requirements.txt
```

## 사용

```bash
python mri_preprocess.py input_T1w.nii.gz -o output/ --norm zscore
```

출력: `<이름>_n4`, `_brainmask`, `_brain`, `_norm`, `_mni` (`.nii.gz`)

MNI 템플릿은 첫 실행 시 TemplateFlow에서 받아 `templates/`에 캐시합니다.

```python
from mri_preprocess import preprocess
r = preprocess("input_T1w.nii.gz", "output/", norm="minmax")  # dict of ANTsImage
```

## 예제 / 테스트

OpenNeuro ds000001 sub-01 T1w를 받아 파이프라인 실행 → 검증 assert → `output/qc.png` 저장:

```bash
python run_example.py
```

결과 (CPU 4코어, 약 1분): 뇌 부피 1229 mL, z-score mean≈0 / std 1.000, MNI 뇌 마스크와 Dice 0.979

![QC](docs/qc.png)

## 한계

- Skull stripping은 아틀라스 기반이라 경계가 HD-BET/SynthStrip 같은 딥러닝 방식보다 1–2mm 덜 정밀할 수 있음.
- 건강한 성인 T1 1건으로만 검증. 병변(종양, 심한 위축)이나 T2/FLAIR는 별도 확인 필요.
