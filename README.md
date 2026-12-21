# 단일 노드 고성능 데이터 파이프라인 설계 및 성능 검증

> **3줄 요약**
> - MovieLens 32M(32,000,204건, 836.45MB) 원본을 축소 없이 단일 노드(12 논리 스레드)에서 스캔·집계한 개인 프로젝트 (2026.11 1주차 ~ 2026.12 2주차)
> - Parquet 변환 및 선택 스캔으로 용량 **75.67% 절감**, I/O **35.95배 가속**, 단일 스레드 대비 **최대 상대 오차 0.0** 검증
> - Apache Spark(Map-side Combiner)·GPU 계층 구조로 확장 가능한 Lock-Free Privatization 및 Cache Tiling 구현

- **환경:** Intel Core i5-1335U (12 Threads, AVX2, L3 12MB) / RAM 16GB
- **기술 스택:** Python 3.12, PyArrow (Parquet, Snappy), Numba (LLVM JIT, OpenMP), NumPy, Matplotlib

## 1. 핵심 구조 (2-Stage Pipeline)
- **Stage 1 (`data_builder.py`)** — 멀티스레드 CSV 파싱, 타입 경량화(`int32`/`float32`), Snappy 압축 Parquet 변환(`203.47MB`)
- **Stage 2 (`hpc_pipeline.py`)** — Pruning/Predicate Pushdown 선택 스캔 + Numba/OpenMP 병렬 커널 3종(Reduction, L3-Tiled 3-Phase Prefix Scan, AoS Privatized GroupBy)

## 2. 성능 벤치마크
![Benchmark Dashboard](assets/hpc_benchmark_dashboard.png)

| 평가 항목 | Before (CSV / 1 Thread) | After (Parquet / 12 Threads) | 개선 |
| :--- | :--- | :--- | :--- |
| **스토리지 용량** | 836.45 MB | 203.47 MB | **-75.67%** |
| **선택 스캔 (I/O)** | 3.3601 s | 0.0935 s | **35.95x** |
| **SIMD/OpenMP Reduction** | 10.616 ms | 3.699 ms | **2.87x** |
| **AoS Privatized GroupBy** | 34.957 ms | 17.430 ms | **2.01x** |
| **L3-Tiled Prefix Scan** | 20.820 ms | 14.283 ms | **1.46x** |

## 3. 데이터 안내
원본 MovieLens 32M 데이터(`836.45MB`)와 생성된 Parquet 파일은 용량 문제로 저장소에 포함하지 않았습니다.