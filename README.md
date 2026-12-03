<div align="center">

# 🧠 MRI-APP

### MRI Automatic Preprocessing Pipeline

**뇌 MRI 딥러닝 연구를 위한 In-house T1w 표준 전처리 파이프라인**

![Python](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![ANTsPy](https://img.shields.io/badge/ANTsPy-0.6.3-1f2a44)
![Template](https://img.shields.io/badge/template-MNI152NLin2009cAsym-8a5cc7)
![Status](https://img.shields.io/badge/status-in--house-e07a2f)

</div>

---

## Overview

MRI는 촬영 장비, 프로토콜, 기관에 따라 밝기 분포, 해상도, 방향, 시야(FOV)가 제각각입니다. 이 차이를 그대로 모델에 넣으면 모델이 뇌의 해부학적 특징 대신 **장비 차이를 학습**하게 됩니다.

**MRI-APP**은 팀 내부 연구에서 쓰는 T1w 전처리를 하나의 표준 절차로 정리한 **In-house 파이프라인**입니다. 원시 T1w NIfTI 한 장을 넣으면 명령 한 줄로 다음 결과를 만듭니다.

- ✅ **Bias field 보정** 완료
- ✅ **Skull stripping** 완료 (뇌 실질만 남김)
- ✅ **밝기 정규화** 완료 (뇌 내부 기준 z-score / min-max)
- ✅ **MNI152 표준 공간** 정렬 (1 mm 등방성, `193 × 229 × 193`)

이렇게 나온 볼륨은 모든 피험자가 같은 격자와 같은 밝기 척도를 공유하므로, 별도 가공 없이 3D CNN과 ViT 학습에 바로 쓸 수 있습니다.

## Pipeline

![MRI-APP pipeline](docs/pipeline.png)

> 정합(SyN registration)은 **한 번만 계산**해서 두 곳에 재사용합니다.
> 역방향 변환은 ② Skull Stripping의 뇌 마스크 생성에, 정방향 변환은 ④ Spatial Standardization에 씁니다.

## Processing Steps

| # | 단계 | 목적 | 구현 |
|:-:|---|---|---|
| ① | **Bias Field Correction** | 자기장 불균일성(B1 inhomogeneity)으로 생기는 저주파 밝기 왜곡 제거 | **N4ITK** (`ants.n4_bias_field_correction`) |
| ② | **Skull Stripping** | 두개골, 근육, 안구 등 비뇌 조직을 제거해 모델이 불필요한 특징을 학습하지 않도록 함 | MNI152 head 템플릿에 **SyN 비선형 정합** → 템플릿 brain mask를 역변환으로 원래 공간에 투영 |
| ③ | **Intensity Normalization** | MRI는 절대 수치가 없는 상대 지표라서 생기는 장비 간 밝기 편차 감소 | 뇌 내부 voxel 기준 **Z-score** (기본) 또는 **Min-Max** (0.5–99.5 퍼센타일), 배경은 0 |
| ④ | **Spatial Standardization** | 피험자마다 다른 위치, 방향, 해상도, 뇌 크기를 공통 좌표계로 통일 | 같은 정합의 정방향 변환으로 **MNI152NLin2009cAsym 1 mm** 격자에 리샘플링 |

<details>
<summary><b>설계 노트</b></summary>

- **정합 1회 재사용**: skull stripping과 공간 표준화가 같은 SyN 변환을 공유합니다. 정합을 두 번 돌리지 않아 처리 시간이 줄고, 두 단계 사이의 기하학적 일관성이 보장됩니다.
- **뇌 내부 기준 정규화**: 평균, 표준편차, 퍼센타일을 배경(0)을 제외한 뇌 voxel에서만 계산합니다. 배경 비율이 바뀌어도 정규화 결과가 흔들리지 않습니다.
- **Min-Max 퍼센타일 클리핑**: 혈관 같은 소수의 고신호 voxel이 범위를 눌러버리지 않도록 0.5–99.5 퍼센타일을 사용합니다.
- **템플릿 자동 관리**: MNI 템플릿과 brain mask는 첫 실행 때 [TemplateFlow](https://www.templateflow.org/)에서 받아 `templates/`에 캐시합니다. 다운로드가 중간에 끊겨도 깨진 파일은 캐시에 남지 않습니다.

</details>

## Quick Start

### 1. 설치

```bash
pip install -r requirements.txt
```

### 2. 실행 (CLI)

```bash
python mri_preprocess.py input_T1w.nii.gz -o output/ --norm zscore
```

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `t1` | (필수) | 입력 T1w NIfTI (`.nii` / `.nii.gz`) |
| `-o, --out` | `output` | 출력 디렉토리 |
| `--norm` | `zscore` | 밝기 정규화 방식 (`zscore` \| `minmax`) |

여러 피험자 일괄 처리:

```bash
for f in data/*/anat/*_T1w.nii.gz; do python mri_preprocess.py "$f" -o output/; done
```

### 3. 실행 (Python API)

```python
from mri_preprocess import preprocess

r = preprocess("input_T1w.nii.gz", "output/", norm="minmax")
x = r["mni"].numpy()   # (193, 229, 193) float32, 모델 입력
```

## Outputs

입력 파일명이 `<name>.nii.gz`일 때 다음 5개 파일이 생성됩니다.

| 파일 | 공간 | 내용 |
|---|---|---|
| `<name>_n4.nii.gz` | Native | ① N4 bias 보정 T1w |
| `<name>_brainmask.nii.gz` | Native | ② 이진 뇌 마스크 |
| `<name>_brain.nii.gz` | Native | ② Skull-stripped T1w |
| `<name>_norm.nii.gz` | Native | ③ 밝기 정규화 결과 |
| `<name>_mni.nii.gz` | **MNI152 1 mm** | ④ **최종 결과 (모델 입력)** |

## Validation

공개 데이터 [OpenNeuro ds000001](https://openneuro.org/datasets/ds000001) `sub-01` T1w (160×192×192, 1×1.33×1.33 mm, 비등방성)로 검증했습니다. `run_example.py`가 데이터 다운로드부터 실행, 자동 검증, QC 그림 생성까지 한 번에 수행합니다.

```bash
python run_example.py
```

| 항목 | 결과 | 통과 기준 (자동 assert) |
|---|---|---|
| 처리 시간 | **≈ 1분** / subject (CPU 4코어) | – |
| 뇌 부피 (skull stripping) | **1,229 mL** | 900 – 2,000 mL |
| Z-score 뇌 내부 평균 / 표준편차 | **≈ 0 / 1.000** | \|μ\| < 1e-3, \|σ − 1\| < 1e-3 |
| Min-Max 범위 | **[0, 1]** | min = 0, max = 1 |
| 출력 격자 | **193×229×193, 1 mm** | 템플릿과 동일 |
| MNI 뇌 마스크와의 Dice | **0.979** | > 0.95 |

<details>
<summary><b>단계별 QC 결과 보기</b></summary>

원본 → N4 → 뇌 마스크(빨강) → Skull strip → Z-score → MNI152 (빨강 = MNI 뇌 마스크 경계)

![QC](docs/qc.png)

</details>

## Repository Structure

```
MRI-APP/
├── mri_preprocess.py    # 파이프라인 본체 (CLI + Python API)
├── run_example.py       # 샘플 다운로드 → 실행 → 자동 검증 → QC 그림
├── requirements.txt
└── docs/
    ├── pipeline.png     # 파이프라인 도식
    └── qc.png           # 샘플 QC 결과
```

`templates/`, `data/`, `output/`은 실행 중에 생기며 git에 포함되지 않습니다.

## Limitations & Roadmap

현재 한계:

- Skull stripping이 **아틀라스 기반**이라 뇌 경계가 딥러닝 기반 방법보다 1–2 mm 덜 정밀할 수 있습니다.
- 건강한 성인 T1w로 검증했습니다. 병변(종양, 심한 위축 등)이 있는 영상이나 T2/FLAIR 등 다른 대조도는 별도 검증이 필요합니다.

로드맵:

- [ ] 딥러닝 skull stripping 옵션 (HD-BET / SynthStrip)
- [ ] 멀티 대조도 (T2, FLAIR) T1w 공동 정합
- [ ] 다중 피험자 병렬 처리

## References

- Tustison NJ, et al. **N4ITK: Improved N3 Bias Correction.** *IEEE Trans Med Imaging*, 29(6):1310–1320, 2010.
- Avants BB, et al. **Symmetric diffeomorphic image registration with cross-correlation.** *Med Image Anal*, 12(1):26–41, 2008.
- Fonov V, et al. **Unbiased average age-appropriate atlases for pediatric studies.** *NeuroImage*, 54(1):313–327, 2011. (MNI152NLin2009cAsym)
- Ciric R, et al. **TemplateFlow: FAIR-sharing of multi-scale, multi-species brain models.** *Nat Methods*, 19:1568–1571, 2022.

---

<div align="center">
<sub>MRI-APP · In-house preprocessing pipeline · 내부 연구용</sub>
</div>
