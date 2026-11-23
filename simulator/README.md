# Full-Scale Blox + RiskLab Counterfactual Simulator (`simulator/`)

5-step 통합 ML 모델의 5분 단위 OOF Top-100 Risk Tape(`outputs/unified_adst/integrated_5step_risk_tape_5m.parquet`)를 임의 가공 없이 전체 **1,992 GPU (249 × 8-GPU 노드) × 63일 OOF 구간**에 직접 연동하는 Blox 호환 시뮬레이터입니다.

## 간결한 2-파일 구조
- [`run_blox_simulator.py`](run_blox_simulator.py): **핵심 단일 자립형 스크립트** (Phase 0 감사, 4-Feed 로더, Blox 스케줄러 브리지, 3-Zone Slack-Aware Top-$K$ PM/Drain, 취약도 가중 + 2-Opt 배치, 5분 에포크 엔진, 7대 분리 원장, 6종 정책·Track 1/2/3·손익분기 민감도 스위프, 리포트/차트 6종, 7대 불변식 `--self-check` 전부 내장)
- [`build_replay_player.py`](build_replay_player.py): 1,992 GPU(249-노드 히트맵 + Top-16 핫스팟 8-GPU 줌인) 독립형 HTML 리플레이 플레이어 생성기

## 실행 방법

```powershell
cd "C:\Users\jehan\Desktop\IISE 컨퍼런스\ISEE_Project"

# 1. 내장 7대 불변식 자가 검증 (약 1초)
python simulator/run_blox_simulator.py --self-check

# 2. Phase 0: 실제 integrated_5step_risk_tape_5m.parquet / XID / trace_seren 감사
python simulator/run_blox_simulator.py --audit

# 3. 24시간 빠른 스모크 테스트 (실측 3-Tape, 6종 정책)
python simulator/run_blox_simulator.py --mode smoke

# 4. Track 1 본 벤치마크 (63일 전체, 6종 정책 + 2종 Ablation + Sanity + 리포트/차트/HTML 플레이어)
python simulator/run_blox_simulator.py --mode main

# 5. Track 2 (Hard XID 31+ vs Soft XID 43 rho_43) + Track 3 (노드 상관 장애)
python simulator/run_blox_simulator.py --mode tracks

# 6. 손익분기 경계면(Break-Even) 및 파라미터 민감도 스위프 (K, checkpoint, restart, load, drain, preemption)
python simulator/run_blox_simulator.py --mode sensitivity

# 7. 전체 일괄 실행 + 종합 리포트 + 6종 논문 차트 + HTML 리플레이 플레이어
python simulator/run_blox_simulator.py --mode all
```

## 주요 산출물 (`outputs/simulator/`)
- `phase0_audit.json`: 입력 스키마 및 실측 부하 감사 결과
- `summary_all_runs.csv`: 전 실험의 분리 원장 요약표 (`Tiresias-Default` 대비 절감량·ROI 포함)
- `runs/<run_id>/manifest.json`, `daily_timeline.csv`, `jcts.npz`: SHA-256 재현성 매니페스트 및 원시 결과
- `SIMULATION_REPORT.md` & `figures/fig1~fig6.png`: IISE 논문용 표 및 고해상도 차트 6종
- `blox_replay_player.html`: 1,992-GPU 1:1 비교 리플레이 플레이어
