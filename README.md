# Super Resolution × Person ReID

- 저해상도 보행자 이미지를 Super Resolution 했을 때 ReID 성능이 좋아지는지 검증한 연구
- 위성영상 Super Resolution 연구([rs-sr-detect](https://github.com/mAn-He/sr_rs_detect))와 졸업 논문의 후속
- SR 자체의 성능 비교와 다운스트림 과제(ReID) 성능을 종합적으로 비교함

## 핵심 결과

- **SR이 ReID를 꾸준히 올린다는 근거 없음.** 판정 24건 중 useful 6 · harmful 6 · inconclusive 12, 효과는 대부분 ±0.7%p 안쪽
- **개선이 일관된 조합은 BoT + 생성형 SR뿐.** OSDHuman ×4 +1.55%p, ×3 +0.73%p, PiSA-SR ×4 +0.57%p
- **학습과 test의 화질 조건이 어긋나면 성능 급락.** OSDHuman 이미지로 학습한 BoT에 bicubic test를 넣으면 mAP −74%p
- **화질 지표로 ReID 이득을 미리 고르기 어려움.** query 단위 상관이 대부분 |ρ| < 0.1
- **주의:** seed 1개. 크게 튄 판정 4건(※)은 약하게 수렴한 학습 2개와 겹쳐 SR 효과로 보기 어려움

![Stage 2 주 비교](docs/readme/fig_stage2_main.png)

*학습·test를 모두 SR로 맞췄을 때 bicubic 대비 ΔmAP와 95% CI. ※는 약하게 수렴한 학습이 낀 칸.*

## 결과 이미지

### SR 방법별 출력 (×4)

![SR 방법별 출력](docs/readme/stage1_before_after_x4.jpg)

*왼쪽부터 원본 | bicubic | lanczos | Real-ESRGAN | OSDHuman | SwinIR | HAT | MambaIRv2 | PiSA-SR λ0.0~2.0, 각 줄 아래는 얼굴·상의 확대. 생성형 SR은 얼굴과 옷 질감을 새로 그림. PiSA-SR λ2.0은 노이즈 같은 질감이 뚜렷함.*

### 손해 본 query와 이득 본 query (OSDHuman ×4)

![손해 사례](docs/readme/stage2_case_osdhuman_x4_worst.jpg)

![이득 사례](docs/readme/stage2_case_osdhuman_x4_best.jpg)

*4개 모델 평균 ΔAP 기준 가장 손해 본 query(위)와 가장 이득 본 query(아래). 각 줄은 query(원본 | bicubic | SR), BoT와 KPR+SOLIDER의 bicubic 학습·SR 학습 모델 top-5 순. 초록은 정답, 빨강은 오답. 손해 사례에서는 SR이 체크무늬나 얼굴을 다르게 그린 뒤 옷이 비슷한 다른 사람이 위로 올라옴.*

### 학습·test 조건 불일치

![학습·test 조건 불일치](docs/readme/fig_stage2_mismatch.png)

*bicubic 학습 모델에 SR test만 넣거나(왼쪽) SR 학습 모델에 bicubic test를 넣은(오른쪽) 경우. 손실 크기는 원본에서 벗어난 정도(SwinIR < PiSA-SR < OSDHuman)와 16개 조합 중 15개에서 같은 순서. 이미 배포된 ReID 모델 앞에 SR만 붙이는 방식은 위험함.*

## 실험 설계

| 항목 | 내용 |
|---|---|
| 데이터 | Market-1501. 원본 128×64를 그대로 저해상도로 보고 ×3(384×192), ×4(512×256)로 확대. 합성 축소 없음 |
| Stage 1 | ReID 학습 없이 SR 12종 비교. 정답 고화질 이미지가 없어 모든 지표를 원본 대비로 계산(DINOv3·PersonViT 유사도, A-FINE, FFT) |
| SR 선정 | SwinIR(원본 보존형), PiSA-SR λ0.0(약한 생성형), OSDHuman(강한 생성형, 사람 특화), 기준은 bicubic |
| Stage 2 | ReID 4종(BoT, CLIP-ReID, KPR, KPR+SOLIDER) × 4조건 × 2배율, 학습 32회, seed 42 |
| 판정 | (SR 학습 + SR test) − (bicubic 학습 + bicubic test). 신원 단위 부트스트랩 95% CI(10,000회), 하한 > 0이면 useful, 상한 < 0이면 harmful, 그 밖은 inconclusive |

```mermaid
flowchart LR
    A["Market-1501<br/>128×64"] --> B["Stage 1<br/>SR 12종 비교"]
    B --> C["SR 3종 선정"]
    C --> D["Stage 2<br/>ReID 4종 학습 32회"]
    D --> E["2×2 평가와 판정"]
```

<details>
<summary><b>주 비교 전체 표 (ΔmAP, %p)</b></summary>

| 모델 | 배율 | SwinIR | PiSA-SR λ0.0 | OSDHuman |
|---|---|---|---|---|
| BoT | ×3 | −0.22 | −0.20 | **+0.73 U** |
| BoT | ×4 | −0.28 | **+0.57 U** | **+1.55 U** |
| CLIP-ReID | ×3 | −0.24 H | −0.27 | −0.57 H |
| CLIP-ReID | ×4 | −0.27 H | +0.03 | −0.03 |
| KPR | ×3 | −5.21 H ※ | −0.11 | −0.74 H |
| KPR | ×4 | +0.22 | +0.16 | −0.32 |
| KPR+SOLIDER | ×3 | +4.22 U ※ | +3.79 U ※ | +3.27 U ※ |
| KPR+SOLIDER | ×4 | −0.09 | +0.07 | −0.61 H |

U = useful, H = harmful, 표시 없음 = inconclusive.

- ※ KPR+SOLIDER ×3의 bicubic 기준 모델은 mAP 87.56으로 같은 모델의 다른 조건(90.8~91.8)보다 낮고 최종 학습 손실도 6.42로 다른 학습(5.37~5.52)보다 높음. KPR ×3 SwinIR 모델도 84.77로 다른 조건(89.2~90.0)보다 낮음
- BoT의 이득은 큰 입력에서 bicubic이 잃은 성능을 되찾는 쪽에 가까움. bicubic mAP가 ×3 85.52에서 ×4 83.96으로 떨어지고 OSDHuman ×4(85.51)가 ×3 수준까지 회복
- 표준 입력 공개 가중치를 넘지 못함. 모델별 최고 SR 결과(BoT 86.25, CLIP-ReID 89.68, KPR 90.01)는 공개 기준선(85.95, 89.66, 89.59)과 0.5%p 이내이고 KPR+SOLIDER는 모든 조건(최고 91.80)이 기준선 93.25보다 낮음. 기준선은 저자가 학습한 가중치라 엄밀한 동일 조건 비교는 아님

| 2×2 평가 | bicubic test | SR test |
|---|---|---|
| bicubic 학습 모델 | 기준 | test만 SR |
| SR 학습 모델 | train만 SR | **주 비교** |

</details>

<details>
<summary><b>Stage 1: SR 12종의 성격</b></summary>

| 무리 | 방법 | 원본 보존 (PersonViT 코사인) | A-FINE (×4, 낮을수록 좋음) | ΔE2000 |
|---|---|---|---|---|
| 보간 | bicubic, lanczos | 0.997~1.000 | 48.1 (lanczos) | 0.4~0.5 |
| 원본 보존형 | SwinIR, HAT, MambaIRv2 | 0.991~0.993 | 45~46 | 0.07~0.12 |
| 생성형 | Real-ESRGAN, PiSA-SR, OSDHuman | 0.78~0.90 | 0.04~10.5 | 2.3~6.0 |

- 원본을 덜 바꿀수록 A-FINE이 나쁘고 많이 바꿀수록 좋음. 원본 보존과 화질이 맞바뀌는 관계
- 원본 보존형 3종은 지표 차이가 소수점 셋째 자리라 사실상 동률
- PiSA-SR은 λ가 커질수록 원본에서 멀어지고 색 차이도 커짐(ΔE 2.3 → 6.0)
- 원본과의 유사도는 bicubic이 늘 1등이라 "좋음" 점수가 아니라 "얼마나 바뀌었나"로 해석. 자동 선정 규칙 없이 결과를 보고 직접 선정

자세한 지표와 그림은 [STAGE1_REPORT.md](STAGE1_REPORT.md).

</details>

<details>
<summary><b>설계에서 내린 주요 결정</b></summary>

| 결정 | 이유 |
|---|---|
| 원본 128×64를 저해상도로 사용 | 32×16으로 줄인 합성 LR에서는 SR이 복원보다 생성에 가깝고 사람 ReID에는 실제 LR–HR 쌍이 없음. 그래서 질문을 "입력을 키우는 방식 중 무엇이 ReID에 유리한가"로 한정 |
| train·test를 같은 조건으로 학습 | 고화질 학습 모델에 SR 입력만 넣으면 SR 효과와 도메인 차이가 섞임. 도메인 차이는 2×2의 나머지 칸으로 따로 측정 |
| ×2 제외 | 256×128은 공개 가중치의 표준 입력이라 기준선으로 대신함 |
| Stage 1에서 ReID 학습 대신 SR 결과 자체를 비교 | 12종을 모두 학습하면 약 240 GPU시간, seed 1개로는 순위도 믿기 어려움 |
| Market을 보지 않은 모델로 특징 보존 측정 | 공개 ReID 가중치는 Market train을 이미 학습한 상태. DINOv3(범용)와 PersonViT(LUPerson 사람 이미지) 사용 |
| test 잠금 | 선정과 설정이 test에 맞춰지지 않도록 평가 전까지 `data/locked`에 권한 000으로 격리 |
| 결과가 바뀌는 가속 금지 | 배치 크기, AMP·TF32, torch.compile은 쓰지 않고 동시 실행·캐시만 사용. 학습 32회 벽시계 55시간 |

파이프라인 검증 과정에서 KPR 공식 로더의 데이터 오염 버그(`lru_cache` 배열을 BIPO 증강이 제자리 수정)를 찾아 반환값만 복사하도록 고쳤고 공개 가중치 4종이 논문 수치와 0.1%p 안쪽으로 재현됨을 확인함. 자세한 내용은 [STAGE05_REPORT.md](STAGE05_REPORT.md).

</details>

<details>
<summary><b>한계</b></summary>

- seed 1개라 CI가 학습 변동을 반영하지 못함. 약하게 수렴한 학습 2개(KPR+SOLIDER ×3 bicubic, KPR ×3 SwinIR)가 판정 4건을 좌우
- 다중 비교 보정 없음. 판정 24건이면 귀무가설이 모두 참이어도 약 1.2건은 우연히 유의할 수 있음
- Market-1501 하나로만 검증. 실제 저해상도 감시 영상으로 일반화했는지는 모름
- 정답 고화질 이미지가 없어 "디테일을 맞게 복원했는가"는 원리상 측정 불가
- SR 선정은 결과를 본 연구자 판단. 사전에 등록한 규칙 없음
- KPR·CLIP-ReID는 공식 기본 설정(cudnn.benchmark, fp16)으로 학습해 같은 seed라도 비트 단위 재현 불가(BoT만 결정적)

</details>

<details>
<summary><b>재현</b></summary>

conda env 8개, 구성은 `env/*.yml`, 잠금은 `env/*.lock.txt`. 구버전 PyTorch(1.13·2.0)를 쓰므로 Ampere·Ada GPU(A100, L40S, RTX 4090 등) 필요.

```bash
source /workspace/setup_after_restart.sh       # 재시작 후 환경 복구
cd /workspace/sr-reid
bash stage1/run_a100_check.sh                  # Stage 1 재현성·동시 실행 확인
bash stage1/run_a100.sh                        # Stage 1 생성 → 지표 → 시각화
bash stage2/run_gen.sh                         # Stage 2 train·test 생성 (test는 잠금 해제 필요)
python stage2/train_queue.py                   # 학습 32회 대기열
python stage2/report.py                        # 평가 집계·판정·보고서
```

| 문서 | 내용 |
|---|---|
| [STAGE05_REPORT.md](STAGE05_REPORT.md) | 파이프라인 검증 |
| [STAGE1_REPORT.md](STAGE1_REPORT.md) | SR 12종 비교 |
| [STAGE2_REPORT.md](STAGE2_REPORT.md) | ReID 학습·평가와 판정 |
| [STAGE2_ANALYSIS.md](STAGE2_ANALYSIS.md) | 사후 분석(query 단위 상관, 사례) |

</details>

## 데이터·모델 표기

- **Market-1501:** 연구 목적 외 사용과 재배포 금지. 이미지는 저장소에 넣지 않았고 README의 사례 그림은 결과 설명을 위한 일부 발췌. test 접근 기록은 `logs/test_access.log`
- **DINOv3:** Meta의 DINOv3(DINO Materials, timm 변환 가중치 `vit_large_patch16_dinov3.lvd1689m`) 사용(DINOv3 License 1.b.ii 표기 의무)
- **PersonViT:** `lakeAGI/PersonViT` LUPerson 자기지도 사전학습 가중치(코드 Apache-2.0, 가중치 "cc" 표기)
- **A-FINE:** pyiqa 사본 가중치(CC-BY-NC-SA-4.0)
- **OSDHuman:** 저장소에 LICENSE 없음, 연구 범위에서만 사용
- SR·ReID 가중치 SHA256: `weights/SHA256.csv`, `weights/stage1/SHA256.csv`
