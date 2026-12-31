# Full-Scale Blox + RiskLab Counterfactual Simulator (`simulator/`)

5-Step 통합 ML 모델의 5분 단위 OOF 전체 점수(`integrated_5step_full_scores_5m.parquet`)를 **1,992 GPU (249 × 8-GPU 노드) × 63일 OOF 구간 (18,144 에포크 · 정상상태 137,295 작업 · 1,639 XID)**에 직접 연동하는 Blox 호환 반사실 시뮬레이터입니다.

> **확정 대표 설정**: Single-Stage 비선점 · `Top-50% (996대)` · `ω=0.5 (max-agg)` · `λ_pack=0.001` · `β=0 (보류 OFF)` · `Pure Greedy (2-Opt 제거)`  
> **통일 단위**: 순수 롤백(`GPU초`), 평균 체류시간(`초`), 경합 에포크 풀이 시간(`ms`)

---

## 1. 파일 및 디렉터리 구조

### 실행·분석 스크립트 (`simulator/`)
| 파일 | 역할 |
| :--- | :--- |
| [`run_blox_simulator.py`](run_blox_simulator.py) | 메인 시뮬레이터 (`param_study`, `cutoff_study`, `branch_compare`, `algo_compare` 및 레거시 `smoke / main / tracks / sensitivity / all`) |
| [`single_stage_solvers.py`](single_stage_solvers.py) | Track B용 4종 최적화 솔버 (`greedy` / `sa` / `tabu` / `milp` HiGHS) — 동일 선형 목적함수 공유, 2-Opt 없음 |
| [`analyze_cutoff_and_params.py`](analyze_cutoff_and_params.py) | Task 1·2 집계, 3단계 통계 가설검정(Step 1~3), Plot 3종 생성 |
| [`analyze_branch_divergence.py`](analyze_branch_divergence.py) | Track A `Fusion vs. Branch 1/2` 61일 쌍체 검정, 137,295개 작업 배치 분기 깔때기 및 대표 사례 22건 추출 |
| [`analyze_algo_compare.py`](analyze_algo_compare.py) | Track B 4×3 비교표 및 시나리오별 61일 쌍체 부트스트랩 검정 |
| [`generate_paper_figures.py`](generate_paper_figures.py) | IISE 2027 논문(B안) 영문 Figure 6종 생성 및 최종 베이스라인(`FIFO`/`LAS`/`Tiresias-2Q`) 쌍체 검정 |
| [`build_replay_player.py`](build_replay_player.py) | 1,992-GPU HTML 리플레이 플레이어 생성기 (레거시 `main/all` 용) |

### 보고서 및 아카이브 산출물 (Git 포함 · parquet 없이 바로 열람 가능)
- **HTML 보고서 (`simulator/reports/`)**:
  - [`BLOX_SingleStage_Top50_실험결과_보고서_2026-12-05.html`](reports/BLOX_SingleStage_Top50_실험결과_보고서_2026-12-05.html) (Task 2 파라미터 16런 + Task 1 Top-p% 13구간·61일 검정 27런)
  - [`BLOX_후속실험_브랜치분기_알고리즘비교_보고서.html`](reports/BLOX_후속실험_브랜치분기_알고리즘비교_보고서.html) (Track A 브랜치 분기 6런 + Track B 4×3 알고리즘 비교 14런)
- **요약 CSV·분석 리포트 (`outputs/simulator/`)**:
  - `phase0_audit.json`, `summary_param_study.csv`, `summary_cutoff_study.csv`, `summary_branch_compare.csv`, `summary_algo_compare.csv`, `summary_all_runs.csv`
  - `study_analysis/` (`CUTOFF_AND_PARAM_STUDY_REPORT.md`, `hypothesis_tests.csv`, `ml_vs_sim_top_pct.csv`, PNG 3종)
  - `branch_analysis/` (`BRANCH_DIVERGENCE_REPORT.md`, `case_study_divergent_hits.csv`, `placement_divergence_funnel.csv`, `paired_branch_tests.csv`)
  - `algo_analysis/` (`ALGO_COMPARE_REPORT.md`, `algo_summary_table.csv`, `algo_paired_tests.csv`)
- **논문용 영문 Figure 및 베이스라인 검정 (`outputs/paper_figures/`)**:
  - `fig1_ml_comparison.{png,pdf}`, `fig2_risk_distribution.{png,pdf}`, `fig3_cutoff_elbow.{png,pdf}`, `fig2_3_combined_dist_cutoff.{png,pdf}`, `fig4_algo_comparison.{png,pdf}`, `fig5_baseline_comparison.{png,pdf}` (300 DPI PNG + Vector PDF)
  - `baseline_paired_tests.json`, `risk_dist_cache.npz`

---

## 2. 사전 준비 (환경 + 대용량 로컬 입력 파일 4종)

### ① Python 환경 설치 (Python 3.10+ 권장)
```powershell
cd "<repo-root>"
pip install -r requirements.txt
```
> Track B의 `milp`(HiGHS)와 61일 Wilcoxon 검정에 **`scipy`가 필수**입니다 (`requirements.txt`에 반영됨).

### ② Git 미포함 입력 파일 4종 배치
GitHub 용량 제한으로 대용량 데이터는 저장소에 포함되어 있지 않습니다. 아래 4개 파일을 `ISEE_Project/` 내부 **또는** 바로 상위 폴더에 동일한 상대 경로로 배치하면 자동 탐색됩니다(`--risk-tape <경로>` 직접 지정도 가능).

| 상대 경로 | 크기 | `sha256_head_tail` 지문 | 용도 |
| :--- | ---: | :---: | :--- |
| `outputs/unified_adst/integrated_5step_full_scores_5m.parquet` | ~535 MB | `64451f39ea03c671` | `fused_risk`, `b1_risk`, `b2_risk` 전체 5분 점수 |
| `data/trace_seren.csv` | ~95 MB | `e6b35d642230fa8d` | AcmeTrace 워크로드(Job Tape) |
| `data/xid_onsets_metadata.parquet` | ~20 KB | `4dd70b89d796a908` | XID Onset 장애 기록(Fault Tape) |
| `outputs/branch1/cache/grid_meta.npz` | ~130 KB | `45795413c287bd25` | 1,992 GPU / 249 노드 토폴로지 메타 |

---

## 3. 실험별 재현 명령어 및 기대 핵심 수치

모든 명령은 `ISEE_Project/` 루트에서 실행합니다. 기본 고정 시드는 `--seed 20261119`입니다.

### Step 0. 자가 검증 및 입력 감사 (약 30초)
```powershell
python simulator/run_blox_simulator.py --self-check
python simulator/single_stage_solvers.py
python simulator/run_blox_simulator.py --audit
```
- 기대 결과:
  - `single_stage_solvers.py`: `Objectives: Greedy=160.11000 | SA=0.11750 | Tabu=0.11750 | MILP=0.11750` → `[PASS]`

### Step 1. Task 2 — Single-Stage 파라미터 선정 및 준호 대조 (16런, 약 8분)
```powershell
python simulator/run_blox_simulator.py --mode param_study
```
- 기대 체크포인트 (순수 롤백 `GPU초`):
  - `PS_B0_Tiresias_OFF`: `2,838,600` (피격 102)
  - `PS_B1_Junho_NonPreempt`: `893,700` (피격 26)
  - `PS_B2_Junho_Preempt`: `778,500` (피격 25)
  - `PS_B000_NoDefer (β=0, mean)`: `819,600` (피격 21)

### Step 2. Task 1 — 상위 p% 컷오프 13구간 탐색 및 3단계 가설검정 (27런, 약 15분)
```powershell
python simulator/run_blox_simulator.py --mode cutoff_study --beta-risk 0.0 --omega 0.5 --lambda-pack 0.001 --node-agg max
python simulator/analyze_cutoff_and_params.py --metric rollback --margin-pct 3.0
```
- 기대 체크포인트 (순수 롤백 `GPU초`):
  - `Top-0% (OFF)`: `2,838,600`
  - `Top-50% (996대)`: `753,600` (−73.5%, 피격 16, 평균 체류 `1,717.204초`)
  - `Top-100% (1,992대)`: `1,233,600` (피격 26)

### Step 3. Track A — `Fusion vs. Branch 1/2` 동일 스케줄러 비교 및 배치 분기 사례 (6런, 약 4분)
```powershell
python simulator/run_blox_simulator.py --mode branch_compare --beta-risk 0.0 --omega 0.5 --lambda-pack 0.001 --node-agg max
python simulator/analyze_branch_divergence.py --self-check
python simulator/analyze_branch_divergence.py
```
- 기대 체크포인트 (순수 롤백 `GPU초` / 피격):
  - `BC_OFF`: `2,838,600` / 102건
  - `BC_B1_p50`: `778,800` / 24건 (`BC_B1_p100`: `792,600` / 13건)
  - `BC_B2_p50`: `2,927,700` / 49건
  - `BC_FUSION_p50`: `753,600` / 16건 (`BC_FUSION_p100`: `1,233,600` / 26건)
  - 분기 사례 22건 (`Fusion` 승 16건 vs `Branch 1` 승 6건, `Job 7036762` 128-GPU 경고 희석 −192,000)

### Step 4. Track B — 4종 최적화 알고리즘 × 3개 시나리오 비교 (14런, 약 1시간 30분)
> ※ `MILP` 3런(HiGHS `time_limit=0.25s`, 경합 3,781~6,913 에포크)이 전체 시간의 약 85%를 차지합니다.

```powershell
python simulator/run_blox_simulator.py --mode algo_compare --beta-risk 0.0 --omega 0.5 --lambda-pack 0.001 --node-agg max
python simulator/analyze_algo_compare.py
```
- 기대 체크포인트 (순수 롤백 `GPU초` / 평균 풀이시간):
  - `S1 (Top-50%, 1.0x)`: `Greedy=756,000 (3.2ms)` | `SA=704,400` | `Tabu=702,000` | `MILP=803,100 (255ms)`
  - `S2 (Top-50%, 2.5x)`: `OFF=7,722,600` | `Greedy=4,805,700 (5.1ms)` | `SA=5,738,400` | `Tabu=6,105,900` | `MILP=5,899,500 (366ms)`
  - `S3 (Top-100%, 1.0x)`: `Greedy=1,231,200 (2.2ms)` | `SA=1,268,400` | `Tabu=1,220,400` | `MILP=1,735,200 (203ms, Tabu 대비 +514,800, p=0.0186)`

### Step 5. 논문용 영문 Figure 6종 및 최종 베이스라인 비교 생성 (약 1분)
```powershell
python simulator/generate_paper_figures.py
```
- 산출물: `outputs/paper_figures/` 아래 300 DPI PNG + Vector PDF 6종 및 `baseline_paired_tests.json`
- 기대 체크포인트 (`Proposed = AC_S1_p50_1x_greedy: 756,000 GPU초` 대비 61일 쌍체 부트스트랩):
  - `BL_FIFO_OFF`: `3,067,500 GPU초` (`−75.4%`, `p = 1.23e-05`)
  - `BL_LAS_OFF`: `2,805,000 GPU초` (`−73.0%`, `p = 1.06e-05`)
  - `AC_S1_1x_OFF` (`Tiresias-2Q`): `2,838,600 GPU초` (`−73.4%`, `p = 1.06e-05`)

### 참고: 기존 레거시 모드 (2-Stage PM/Drain 비교 및 HTML 플레이어)
```powershell
python simulator/run_blox_simulator.py --mode smoke       # 24시간 스모크
python simulator/run_blox_simulator.py --mode main        # 63일 레거시 본 벤치마크
python simulator/run_blox_simulator.py --mode tracks      # Track 2/3 (XID 차등·노드 상관)
python simulator/run_blox_simulator.py --mode sensitivity # K·체크포인트·부하 민감도
python simulator/run_blox_simulator.py --mode all         # 레거시 일괄 실행
```

---

## 4. 재현성 검증 방법

각 실행마다 `outputs/simulator/runs/<run_id>/manifest.json`이 생성되며, 아래 두 항목을 아카이브 결과와 대조할 수 있습니다.
1. `input_fingerprints.<file>.sha256_head_tail`: 위 2절의 표와 동일한 입력 파일 지문인지 확인
2. `summary`: `checkpoint_rollback_gpu_s`, `active_xid_job_interruptions`, `mean_jct_s`, `solver_ms_mean` 대조 (`milp`의 `time_limit=0.25s` 특성상 CPU 속도에 따라 수렴·폴백 횟수에는 소폭 차이가 있을 수 있음)
