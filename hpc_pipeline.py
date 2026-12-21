from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


def configure_console_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def print_clean_error(title: str, reason: str, action: str | None = None) -> None:
    stream = sys.stderr or sys.stdout
    if stream is None:
        return
    line = "=" * 62
    print(f"\n{line}", file=stream)
    print(f" [오류] {title}", file=stream)
    print("-" * 62, file=stream)
    print(f" - 원인 : {reason}", file=stream)
    if action:
        print(f" - 조치 : {action}", file=stream)
    print(f"{line}\n", file=stream)


try:
    # GUI 창 대기 없이 파일 저장만 수행하도록 Headless 백엔드 선제 지정
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    import numba
    import numpy as np
    import pyarrow as pa
    import pyarrow.csv as pv
    import pyarrow.parquet as pq
    from numba import njit, prange
except ImportError as exc:
    configure_console_streams()
    missing_pkg = exc.name or "필수 패키지"
    print_clean_error(
        title=f"필수 라이브러리({missing_pkg})가 설치되지 않았습니다",
        reason=f"현재 파이썬 환경에 '{missing_pkg}' 패키지가 없습니다.",
        action="터미널에서 아래 명령어를 실행한 뒤 다시 시작하세요.\n"
        "          py -m pip install numpy numba pyarrow matplotlib",
    )
    sys.exit(1)

RATINGS_PARQUET_NAME = "ratings_32m.parquet"
MOVIES_PARQUET_NAME = "movies_32m.parquet"
RESULTS_JSON_NAME = "benchmark_results.json"
DASHBOARD_PNG_NAME = "hpc_benchmark_dashboard.png"

DEFAULT_MIN_REVIEWS = 5_000
DEFAULT_PREFIX_SUPERBLOCK = 524_288  # ratings 2 MB + out 4 MB = 6 MB (L3 캐시 상주)
GROUPBY_MERGE_TILE = 1_024  # 1024 * 16 B = 16 KB (L1 캐시 상주)
VALID_TS_MIN = 0  # 1970-01-01T00:00:00Z
VALID_TS_MAX = 4_102_444_800  # 2100-01-01T00:00:00Z


class PipelineError(Exception):
    """사용자에게 간결한 원인과 해결 방법을 전달하기 위한 벤치마크 전용 예외."""

    def __init__(self, title: str, reason: str, action: str | None = None) -> None:
        super().__init__(title)
        self.title = title
        self.reason = reason
        self.action = action


@dataclass(frozen=True)
class LoadedRatings:
    movie_ids: np.ndarray
    ratings: np.ndarray
    timestamps: np.ndarray
    total_rows: int
    max_movie_id: int
    load_sec: float


@dataclass(frozen=True)
class ReductionBenchmark:
    serial_ms: float
    parallel_ms: float
    serial_median_ms: float
    parallel_median_ms: float
    speedup_x: float
    throughput_mrows_sec: float
    bandwidth_gbs: float
    mean_rating: float
    std_rating: float
    high_rating_count: int
    high_rating_ratio_pct: float


@dataclass(frozen=True)
class PrefixScanBenchmark:
    serial_ms: float
    parallel_ms: float
    serial_median_ms: float
    parallel_median_ms: float
    speedup_x: float
    bandwidth_gbs: float
    max_rel_error: float


@dataclass(frozen=True)
class GroupByBenchmark:
    serial_ms: float
    parallel_ms: float
    serial_median_ms: float
    parallel_median_ms: float
    speedup_x: float
    bandwidth_gbs: float


def configure_matplotlib_fonts() -> None:
    """Windows/macOS/Linux 환경에서 한글 깨짐 없이 차트를 렌더링하도록 폰트를 설정합니다."""
    preferred_fonts = ("Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans")
    available = {f.name for f in fm.fontManager.ttflist}
    for font_name in preferred_fonts:
        if font_name in available:
            plt.rcParams["font.family"] = font_name
            break
    plt.rcParams["axes.unicode_minus"] = False


def atomic_write_bytes(data: bytes, target_path: Path) -> None:
    tmp_path = target_path.with_name(f"{target_path.name}.{os.getpid()}.tmp")
    try:
        if tmp_path.exists():
            tmp_path.unlink()
        with open(tmp_path, "wb") as f:
            f.write(data)
        for attempt in range(4):
            try:
                os.replace(tmp_path, target_path)
                break
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.25)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


# ==============================================================================
# Numba HPC 커널 정의 (Single-Thread 기준선 vs 캐시 최적화 Multi-Core 병렬 커널)
# ==============================================================================


@njit(parallel=False, fastmath=True, cache=True)
def kernel_reduction_serial(ratings: np.ndarray) -> tuple[float, float, int]:
    """단일 스레드 순차 리덕션 (float64 누산기로 정밀도 손실 방지)."""
    n = ratings.shape[0]
    threshold = np.float32(4.0)
    total_sum = 0.0
    total_sq_sum = 0.0
    high_count = 0
    for i in range(n):
        raw = ratings[i]
        val = float(raw)
        total_sum += val
        total_sq_sum += val * val
        if raw >= threshold:
            high_count += 1
    return total_sum, total_sq_sum, high_count


@njit(parallel=True, fastmath=True, cache=True)
def kernel_reduction_parallel(ratings: np.ndarray) -> tuple[float, float, int]:
    """OpenMP 스타일 멀티스레드 + SIMD 벡터화 병렬 리덕션."""
    n = ratings.shape[0]
    threshold = np.float32(4.0)
    total_sum = 0.0
    total_sq_sum = 0.0
    high_count = 0
    for i in prange(n):
        raw = ratings[i]
        val = float(raw)
        total_sum += val
        total_sq_sum += val * val
        if raw >= threshold:
            high_count += 1
    return total_sum, total_sq_sum, high_count


@njit(parallel=False, fastmath=True, cache=True)
def kernel_prefix_sum_serial(ratings: np.ndarray, out: np.ndarray) -> None:
    """단일 스레드 순차 누적합 (Sequential Prefix Scan)."""
    n = ratings.shape[0]
    acc = 0.0
    for i in range(n):
        acc += float(ratings[i])
        out[i] = acc


@njit(parallel=True, fastmath=True, cache=True)
def kernel_prefix_sum_parallel_tiled(
    ratings: np.ndarray,
    out: np.ndarray,
    num_blocks: int,
    superblock_size: int,
) -> None:
    """
    L3-Cache Superblock Tiled 3-Phase Work-Efficient Parallel Prefix Scan.
    입력을 L3 캐시 크기 단위의 Superblock으로 분할해 Phase 1에서 로드한 ratings 슬라이스가
    캐시에 상주한 상태에서 Phase 3를 수행함으로써 중복 DRAM 읽기를 제거합니다.
    """
    n = ratings.shape[0]
    if n == 0:
        return

    sb_size = superblock_size if superblock_size > 0 else n
    blocks_cfg = num_blocks if num_blocks > 0 else 1
    block_sums = np.empty(blocks_cfg, dtype=np.float64)
    offsets = np.empty(blocks_cfg, dtype=np.float64)

    running_offset = 0.0
    sb_start = 0
    while sb_start < n:
        sb_end = sb_start + sb_size
        if sb_end > n:
            sb_end = n
        sb_len = sb_end - sb_start

        blocks = blocks_cfg if sb_len >= blocks_cfg else sb_len
        chunk_size = (sb_len + blocks - 1) // blocks
        blocks = (sb_len + chunk_size - 1) // chunk_size

        # Phase 1: Parallel Local Reduction (ratings 슬라이스를 L2/L3 캐시로 로드)
        for b in prange(blocks):
            start = sb_start + b * chunk_size
            end = start + chunk_size
            if end > sb_end:
                end = sb_end
            local_sum = 0.0
            for i in range(start, end):
                local_sum += float(ratings[i])
            block_sums[b] = local_sum

        # Phase 2: Sequential Spine Scan (O(P) 초소형 배열)
        acc_offset = running_offset
        for b in range(blocks):
            offsets[b] = acc_offset
            acc_offset += block_sums[b]
        running_offset = acc_offset

        # Phase 3: Parallel Local Scan (L2/L3 캐시 상주 슬라이스 재활용)
        for b in prange(blocks):
            start = sb_start + b * chunk_size
            end = start + chunk_size
            if end > sb_end:
                end = sb_end
            acc = offsets[b]
            for i in range(start, end):
                acc += float(ratings[i])
                out[i] = acc

        sb_start = sb_end


@njit(parallel=False, fastmath=True, cache=True)
def kernel_groupby_serial(
    movie_ids: np.ndarray,
    ratings: np.ndarray,
    sums: np.ndarray,
    counts: np.ndarray,
) -> None:
    """단일 스레드 영화별 평점 합계 및 건수 집계."""
    n = ratings.shape[0]
    max_idx = sums.shape[0] - 1
    if counts.shape[0] - 1 < max_idx:
        max_idx = counts.shape[0] - 1
    if max_idx < 0:
        return
    for i in range(n):
        mid = movie_ids[i]
        if 0 <= mid <= max_idx:
            sums[mid] += float(ratings[i])
            counts[mid] += 1


@njit(parallel=True, cache=True)
def kernel_zero_local_agg(local_agg: np.ndarray) -> None:
    """스레드별 로컬 버퍼를 병렬로 0 초기화하여 First-Touch 메모리 지역성을 확보합니다."""
    num_slots = local_agg.shape[0]
    num_ids = local_agg.shape[1]
    for tid in prange(num_slots):
        for m in range(num_ids):
            local_agg[tid, m, 0] = 0.0
            local_agg[tid, m, 1] = 0.0


@njit(parallel=True, fastmath=True, cache=True)
def kernel_groupby_privatized(
    movie_ids: np.ndarray,
    ratings: np.ndarray,
    local_agg: np.ndarray,
    global_sums: np.ndarray,
    global_counts: np.ndarray,
) -> None:
    """
    Thread-Local Privatization 기반 무잠금(Lock-Free) 병렬 GroupBy.
    - Explicit static chunking으로 3,200만 회 get_thread_id() 호출 오버헤드 제거
    - AoS 배치(local_agg[tid, mid, 0/1])로 sum·count를 동일 64B 캐시 라인에 공존시켜 미스 반감
    - Stage 2를 1,024-ID 타일 단위 Unit-Stride AVX2 리덕션으로 최적화
    """
    n = ratings.shape[0]
    num_slots = local_agg.shape[0]
    num_ids = local_agg.shape[1]
    if num_slots <= 0 or num_ids <= 0:
        return

    max_idx = num_ids - 1
    if global_sums.shape[0] - 1 < max_idx:
        max_idx = global_sums.shape[0] - 1
    if global_counts.shape[0] - 1 < max_idx:
        max_idx = global_counts.shape[0] - 1
    if max_idx < 0:
        return
    eff_ids = max_idx + 1

    # Stage 1: 스레드별 정적 구간을 전용 AoS 버퍼에 무잠금 누산
    chunk_size = (n + num_slots - 1) // num_slots if n > 0 else 0
    for tid in prange(num_slots):
        start = tid * chunk_size
        end = start + chunk_size
        if end > n:
            end = n
        for i in range(start, end):
            mid = movie_ids[i]
            if 0 <= mid <= max_idx:
                local_agg[tid, mid, 0] += float(ratings[i])
                local_agg[tid, mid, 1] += 1.0

    # Stage 2: L1 상주 타일 단위 Unit-Stride 병렬 병합
    tile_size = GROUPBY_MERGE_TILE
    num_tiles = (eff_ids + tile_size - 1) // tile_size
    for tile in prange(num_tiles):
        m_start = tile * tile_size
        m_end = m_start + tile_size
        if m_end > eff_ids:
            m_end = eff_ids

        for t in range(1, num_slots):
            for m in range(m_start, m_end):
                local_agg[0, m, 0] += local_agg[t, m, 0]
                local_agg[0, m, 1] += local_agg[t, m, 1]

        for m in range(m_start, m_end):
            global_sums[m] = local_agg[0, m, 0]
            global_counts[m] = np.int64(local_agg[0, m, 1])


@njit(parallel=True, fastmath=True, cache=True)
def kernel_yearly_hist_parallel(
    timestamps: np.ndarray,
    ratings: np.ndarray,
    year_starts: np.ndarray,
    year_ends: np.ndarray,
    local_agg: np.ndarray,
    global_sums: np.ndarray,
    global_counts: np.ndarray,
) -> None:
    """연도별 평점 분포 병렬 집계 (정렬 데이터 O(1) 힌트 + 이진 탐색 폴백 + AoS 버퍼)."""
    n = timestamps.shape[0]
    num_years = year_starts.shape[0]
    num_slots = local_agg.shape[0]
    if num_slots <= 0 or num_years <= 0 or local_agg.shape[1] < num_years:
        return

    chunk_size = (n + num_slots - 1) // num_slots if n > 0 else 0
    for tid in prange(num_slots):
        start = tid * chunk_size
        end = start + chunk_size
        if end > n:
            end = n
        last_idx = 0
        for i in range(start, end):
            ts = timestamps[i]
            found = -1
            if year_starts[last_idx] <= ts < year_ends[last_idx]:
                found = last_idx
            elif last_idx + 1 < num_years and year_starts[last_idx + 1] <= ts < year_ends[last_idx + 1]:
                found = last_idx + 1
                last_idx = found
            else:
                lo = 0
                hi = num_years - 1
                while lo <= hi:
                    mid = (lo + hi) // 2
                    if ts < year_starts[mid]:
                        hi = mid - 1
                    elif ts >= year_ends[mid]:
                        lo = mid + 1
                    else:
                        found = mid
                        last_idx = mid
                        break

            if found >= 0:
                local_agg[tid, found, 0] += float(ratings[i])
                local_agg[tid, found, 1] += 1.0

    for y in prange(num_years):
        s = 0.0
        c = 0.0
        for t in range(num_slots):
            s += local_agg[t, y, 0]
            c += local_agg[t, y, 1]
        global_sums[y] = s
        global_counts[y] = np.int64(c)


def warmup_jit_kernels(num_threads: int) -> float:
    """벤치마크 시간에서 LLVM 컴파일 오버헤드를 분리하기 위해 더미 데이터로 사전 컴파일합니다."""
    t0 = time.perf_counter()
    num_slots = max(1, int(num_threads))
    dummy_r = np.array([3.5, 4.0, 4.5, 5.0], dtype=np.float32)
    dummy_m = np.array([1, 2, 1, 3], dtype=np.int32)
    dummy_t = np.array([1_000_000_000, 1_100_000_000, 1_200_000_000, 1_300_000_000], dtype=np.int64)
    dummy_out = np.zeros(4, dtype=np.float64)

    kernel_reduction_serial(dummy_r)
    kernel_reduction_parallel(dummy_r)
    kernel_prefix_sum_serial(dummy_r, dummy_out)
    kernel_prefix_sum_parallel_tiled(dummy_r, dummy_out, num_slots, DEFAULT_PREFIX_SUPERBLOCK)

    s_arr = np.zeros(4, dtype=np.float64)
    c_arr = np.zeros(4, dtype=np.int64)
    kernel_groupby_serial(dummy_m, dummy_r, s_arr, c_arr)

    local_agg = np.zeros((num_slots, 4, 2), dtype=np.float64)
    kernel_zero_local_agg(local_agg)
    kernel_groupby_privatized(dummy_m, dummy_r, local_agg, s_arr, c_arr)

    ys = np.array([900_000_000], dtype=np.int64)
    ye = np.array([1_500_000_000], dtype=np.int64)
    ylocal = np.zeros((num_slots, 4, 2), dtype=np.float64)
    ygs = np.zeros(1, dtype=np.float64)
    ygc = np.zeros(1, dtype=np.int64)
    kernel_yearly_hist_parallel(dummy_t, dummy_r, ys, ye, ylocal, ygs, ygc)

    return time.perf_counter() - t0


# ==============================================================================
# 스키마 검증, I/O 벤치마크 및 데이터 로딩
# ==============================================================================


def locate_raw_csv(base_dir: Path) -> Path | None:
    for candidate in (base_dir / "ml-32m" / "ratings.csv", base_dir / "ratings.csv"):
        if candidate.exists() and candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def validate_ratings_parquet_schema(ratings_parquet: Path) -> None:
    """벤치마크 실행 전 ratings Parquet 파일의 필수 컬럼과 타입을 검증합니다."""
    schema = pq.read_schema(ratings_parquet)
    required = ("movieId", "rating", "timestamp")
    missing = [col for col in required if col not in schema.names]
    if missing:
        raise PipelineError(
            title="Parquet 스키마가 올바르지 않습니다",
            reason=f"'{ratings_parquet.name}'에 필수 컬럼({', '.join(missing)})이 누락되었습니다.",
            action="'py data_builder.py'로 Parquet 파일을 다시 생성하세요.",
        )

    mid_type = schema.field("movieId").type
    rat_type = schema.field("rating").type
    ts_type = schema.field("timestamp").type
    if not pa.types.is_integer(mid_type):
        raise PipelineError(
            title="movieId 컬럼 타입 오류",
            reason=f"movieId는 정수형이어야 합니다 (현재 타입: {mid_type}).",
            action="'py data_builder.py'로 Parquet 파일을 다시 생성하세요.",
        )
    if not (pa.types.is_floating(rat_type) or pa.types.is_integer(rat_type)):
        raise PipelineError(
            title="rating 컬럼 타입 오류",
            reason=f"rating은 숫자형이어야 합니다 (현재 타입: {rat_type}).",
            action="'py data_builder.py'로 Parquet 파일을 다시 생성하세요.",
        )
    if not (pa.types.is_integer(ts_type) or pa.types.is_timestamp(ts_type)):
        raise PipelineError(
            title="timestamp 컬럼 타입 오류",
            reason=f"timestamp는 정수형 또는 타임스탬프형이어야 합니다 (현재 타입: {ts_type}).",
            action="'py data_builder.py'로 Parquet 파일을 다시 생성하세요.",
        )


def benchmark_storage_and_io(base_dir: Path, ratings_parquet: Path, skip_csv_read: bool = False) -> dict:
    """1단계: CSV vs Parquet 용량 절감 및 Column Pruning + Predicate Pushdown I/O 비교."""
    parquet_mb = ratings_parquet.stat().st_size / (1024 * 1024)
    raw_csv = locate_raw_csv(base_dir)

    if raw_csv is not None:
        csv_mb = raw_csv.stat().st_size / (1024 * 1024)
        if skip_csv_read:
            csv_read_sec: float | None = None
        else:
            t0 = time.perf_counter()
            csv_tbl = pv.read_csv(
                raw_csv,
                read_options=pv.ReadOptions(use_threads=False),
                convert_options=pv.ConvertOptions(
                    column_types={
                        "userId": pa.int32(),
                        "movieId": pa.int32(),
                        "rating": pa.float32(),
                        "timestamp": pa.int64(),
                    }
                ),
            )
            csv_read_sec = time.perf_counter() - t0
            del csv_tbl
            gc.collect()
    else:
        # 원본 CSV를 디스크 절약을 위해 삭제한 경우에도 정상 실행되도록 기준 용량(ML-32M) 적용
        csv_mb = 836.45
        csv_read_sec = None

    # Parquet 전체 컬럼 로딩
    t1 = time.perf_counter()
    full_table = pq.read_table(ratings_parquet, use_threads=True)
    parquet_full_sec = time.perf_counter() - t1
    del full_table
    gc.collect()

    # Parquet Column Pruning (2컬럼만) + Predicate Pushdown (rating >= 4.0)
    t2 = time.perf_counter()
    filtered_table = pq.read_table(
        ratings_parquet,
        columns=["movieId", "rating"],
        filters=[("rating", ">=", 4.0)],
        use_threads=True,
    )
    filtered_rows = filtered_table.num_rows
    parquet_pruned_sec = time.perf_counter() - t2
    del filtered_table
    gc.collect()

    size_reduction_pct = (1.0 - parquet_mb / max(csv_mb, 1e-9)) * 100.0
    io_speedup = (
        (csv_read_sec / max(parquet_pruned_sec, 1e-9))
        if csv_read_sec is not None
        else (parquet_full_sec / max(parquet_pruned_sec, 1e-9))
    )

    return {
        "csv_size_mb": round(csv_mb, 2),
        "csv_size_estimated": raw_csv is None,
        "parquet_size_mb": round(parquet_mb, 2),
        "size_reduction_pct": round(size_reduction_pct, 2),
        "csv_single_read_sec": round(csv_read_sec, 4) if csv_read_sec is not None else None,
        "parquet_full_read_sec": round(parquet_full_sec, 4),
        "parquet_pruned_pushdown_sec": round(parquet_pruned_sec, 4),
        "filtered_high_rating_rows": int(filtered_rows),
        "io_speedup_x": round(io_speedup, 2),
    }


def load_ratings_arrays(ratings_parquet: Path) -> LoadedRatings:
    """Parquet에서 필수 3개 컬럼을 연속 NumPy 배열로 적재하고 결측치·범위를 검증합니다."""
    t_load = time.perf_counter()
    table = pq.read_table(ratings_parquet, columns=["movieId", "rating", "timestamp"], use_threads=True)

    for col in ("movieId", "rating", "timestamp"):
        if table[col].null_count > 0:
            raise PipelineError(
                title=f"'{col}' 컬럼에 결측치(NULL)가 존재합니다",
                reason=f"'{col}' 컬럼에 {table[col].null_count:,}건의 결측치가 포함되어 있습니다.",
                action="결측치를 제거한 뒤 'py data_builder.py'로 Parquet 파일을 다시 생성하세요.",
            )

    total_rows = int(table.num_rows)
    if total_rows == 0:
        raise PipelineError(
            title="평점 데이터가 비어 있습니다",
            reason=f"'{ratings_parquet.name}' 파일에 0개의 행만 존재합니다.",
            action="유효한 MovieLens 데이터로 Parquet 파일을 다시 생성하세요.",
        )

    movie_ids_raw = table["movieId"].to_numpy(zero_copy_only=False)
    min_movie_id = int(np.min(movie_ids_raw))
    max_movie_id = int(np.max(movie_ids_raw))
    if min_movie_id < 0:
        raise PipelineError(
            title="유효하지 않은 movieId 분포",
            reason=f"음수 movieId가 포함되어 있습니다 (최솟값: {min_movie_id}).",
            action="입력 데이터의 movieId를 0 이상의 정수로 정규화한 뒤 다시 생성하세요.",
        )
    if max_movie_id > np.iinfo(np.int32).max:
        raise PipelineError(
            title="movieId 값이 int32 범위를 초과했습니다",
            reason=f"movieId 범위 [{min_movie_id}, {max_movie_id}]가 int32 한계를 벗어납니다.",
            action="movieId를 0 이상의 32비트 정수 범위로 정규화하세요.",
        )

    movie_ids = np.ascontiguousarray(movie_ids_raw, dtype=np.int32)
    ratings = np.ascontiguousarray(table["rating"].to_numpy(zero_copy_only=False), dtype=np.float32)

    ts_field = table.schema.field("timestamp")
    if pa.types.is_timestamp(ts_field.type):
        ts_col = table["timestamp"].cast(pa.timestamp("s", tz=ts_field.type.tz), safe=False).cast(pa.int64())
    else:
        ts_col = table["timestamp"]
    timestamps = np.ascontiguousarray(ts_col.to_numpy(zero_copy_only=False), dtype=np.int64)

    del table, movie_ids_raw, ts_col
    gc.collect()

    return LoadedRatings(
        movie_ids=movie_ids,
        ratings=ratings,
        timestamps=timestamps,
        total_rows=total_rows,
        max_movie_id=max_movie_id,
        load_sec=time.perf_counter() - t_load,
    )


# ==============================================================================
# 3대 핵심 병렬 연산 벤치마크 모듈
# ==============================================================================


def benchmark_reduction(ratings: np.ndarray, repeats: int) -> ReductionBenchmark:
    total_rows = int(ratings.shape[0])
    serial_runs: list[float] = []
    s_sum = s_sq = 0.0
    s_hi = 0
    for _ in range(repeats):
        t0 = time.perf_counter()
        s_sum, s_sq, s_hi = kernel_reduction_serial(ratings)
        serial_runs.append(time.perf_counter() - t0)

    parallel_runs: list[float] = []
    p_sum = p_sq = 0.0
    p_hi = 0
    for _ in range(repeats):
        t0 = time.perf_counter()
        p_sum, p_sq, p_hi = kernel_reduction_parallel(ratings)
        parallel_runs.append(time.perf_counter() - t0)

    if (
        not (np.isfinite(s_sum) and np.isfinite(p_sum) and np.isfinite(s_sq) and np.isfinite(p_sq))
        or abs(s_sum - p_sum) / max(abs(s_sum), 1.0) > 1e-7
        or abs(s_sq - p_sq) / max(abs(s_sq), 1.0) > 1e-7
        or s_hi != p_hi
    ):
        raise PipelineError(
            title="병렬 Reduction 수치 검증 실패",
            reason=(
                f"단일 스레드 결과(sum={s_sum}, sq={s_sq}, hi={s_hi})와 "
                f"병렬 결과(sum={p_sum}, sq={p_sq}, hi={p_hi})가 일치하지 않습니다."
            ),
            action="데이터 파일 무결성(NaN/Inf 여부 포함)을 확인한 뒤 다시 실행하세요.",
        )

    best_ser = min(serial_runs)
    best_par = min(parallel_runs)
    mean_rating = p_sum / total_rows
    std_rating = float(np.sqrt(max(0.0, (p_sq / total_rows) - (mean_rating * mean_rating))))
    bytes_read = total_rows * 4  # float32 ratings

    return ReductionBenchmark(
        serial_ms=round(best_ser * 1000.0, 3),
        parallel_ms=round(best_par * 1000.0, 3),
        serial_median_ms=round(statistics.median(serial_runs) * 1000.0, 3),
        parallel_median_ms=round(statistics.median(parallel_runs) * 1000.0, 3),
        speedup_x=round(best_ser / max(best_par, 1e-9), 2),
        throughput_mrows_sec=round((total_rows / 1_000_000.0) / max(best_par, 1e-9), 1),
        bandwidth_gbs=round((bytes_read / 1e9) / max(best_par, 1e-9), 2),
        mean_rating=round(mean_rating, 4),
        std_rating=round(std_rating, 4),
        high_rating_count=int(p_hi),
        high_rating_ratio_pct=round((p_hi / total_rows) * 100.0, 2),
    )


def benchmark_prefix_scan(
    ratings: np.ndarray,
    num_threads: int,
    repeats: int,
    superblock_size: int = DEFAULT_PREFIX_SUPERBLOCK,
) -> PrefixScanBenchmark:
    total_rows = int(ratings.shape[0])
    serial_out = np.empty(total_rows, dtype=np.float64)
    parallel_out = np.empty(total_rows, dtype=np.float64)

    serial_runs: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        kernel_prefix_sum_serial(ratings, serial_out)
        serial_runs.append(time.perf_counter() - t0)

    parallel_runs: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        kernel_prefix_sum_parallel_tiled(ratings, parallel_out, num_threads, superblock_size)
        parallel_runs.append(time.perf_counter() - t0)

    # 임시 대용량 배열 추가 할당 없이 인플레이스 오차 검증 (피크 RAM 512MB 절감)
    final_val = float(serial_out[-1])
    np.subtract(serial_out, parallel_out, out=serial_out)
    np.abs(serial_out, out=serial_out)
    max_abs_err = float(np.max(serial_out))
    max_rel_err = max_abs_err / max(abs(final_val), 1.0)

    del serial_out, parallel_out
    gc.collect()

    if not (np.isfinite(final_val) and np.isfinite(max_abs_err) and np.isfinite(max_rel_err)) or max_rel_err > 1e-7:
        raise PipelineError(
            title="병렬 Prefix Scan 수치 검증 실패",
            reason=f"누적합 상대 오차가 허용치를 초과했습니다 ({max_rel_err:.2e}).",
            action="다시 실행하여 데이터 및 하드웨어 연산 상태를 확인하세요.",
        )

    best_ser = min(serial_runs)
    best_par = min(parallel_runs)
    logical_bytes = total_rows * (4 + 8)  # float32 read + float64 write

    return PrefixScanBenchmark(
        serial_ms=round(best_ser * 1000.0, 3),
        parallel_ms=round(best_par * 1000.0, 3),
        serial_median_ms=round(statistics.median(serial_runs) * 1000.0, 3),
        parallel_median_ms=round(statistics.median(parallel_runs) * 1000.0, 3),
        speedup_x=round(best_ser / max(best_par, 1e-9), 2),
        bandwidth_gbs=round((logical_bytes / 1e9) / max(best_par, 1e-9), 2),
        max_rel_error=max_rel_err,
    )


def benchmark_groupby(
    movie_ids: np.ndarray,
    ratings: np.ndarray,
    max_movie_id: int,
    num_threads: int,
    repeats: int,
) -> tuple[GroupByBenchmark, np.ndarray, np.ndarray]:
    total_rows = int(ratings.shape[0])
    num_ids = max_movie_id + 1

    ser_sums = np.zeros(num_ids, dtype=np.float64)
    ser_counts = np.zeros(num_ids, dtype=np.int64)
    serial_runs: list[float] = []
    for _ in range(repeats):
        ser_sums.fill(0.0)
        ser_counts.fill(0)
        t0 = time.perf_counter()
        kernel_groupby_serial(movie_ids, ratings, ser_sums, ser_counts)
        serial_runs.append(time.perf_counter() - t0)

    local_agg = np.empty((num_threads, num_ids, 2), dtype=np.float64)
    par_sums = np.zeros(num_ids, dtype=np.float64)
    par_counts = np.zeros(num_ids, dtype=np.int64)
    parallel_runs: list[float] = []
    for _ in range(repeats):
        kernel_zero_local_agg(local_agg)
        t0 = time.perf_counter()
        kernel_groupby_privatized(movie_ids, ratings, local_agg, par_sums, par_counts)
        parallel_runs.append(time.perf_counter() - t0)

    if (
        not np.array_equal(ser_counts, par_counts)
        or not np.all(np.isfinite(par_sums))
        or not np.allclose(ser_sums, par_sums, rtol=1e-7, atol=1e-5)
    ):
        raise PipelineError(
            title="병렬 GroupBy 수치 검증 실패",
            reason="단일 스레드 집계 결과와 Privatized 병렬 집계 결과가 일치하지 않습니다.",
            action="다시 실행하여 검증을 재수행하세요.",
        )

    del ser_sums, ser_counts, local_agg
    gc.collect()

    best_ser = min(serial_runs)
    best_par = min(parallel_runs)
    input_bytes = total_rows * (4 + 4)  # int32 movieId + float32 rating

    metrics = GroupByBenchmark(
        serial_ms=round(best_ser * 1000.0, 3),
        parallel_ms=round(best_par * 1000.0, 3),
        serial_median_ms=round(statistics.median(serial_runs) * 1000.0, 3),
        parallel_median_ms=round(statistics.median(parallel_runs) * 1000.0, 3),
        speedup_x=round(best_ser / max(best_par, 1e-9), 2),
        bandwidth_gbs=round((input_bytes / 1e9) / max(best_par, 1e-9), 2),
    )
    return metrics, par_sums, par_counts


# ==============================================================================
# 실데이터 인사이트 추출 및 시각화
# ==============================================================================


def extract_top10_movies(
    movies_parquet: Path,
    global_sums: np.ndarray,
    global_counts: np.ndarray,
    min_reviews: int = DEFAULT_MIN_REVIEWS,
) -> list[dict]:
    """집계된 영화별 합계·건수 배열을 movies_32m.parquet과 조인해 명작 Top-10을 추출합니다."""
    valid_ids = np.where(global_counts >= min_reviews)[0]
    if valid_ids.size == 0:
        return []

    means = global_sums[valid_ids] / global_counts[valid_ids]
    # 평균 평점 내림차순, 동점 시 리뷰 수 내림차순 정렬
    order = np.lexsort((-global_counts[valid_ids], -means))
    top_ids = valid_ids[order[:10]]

    title_map: dict[int, tuple[str, str]] = {}
    if movies_parquet.exists() and movies_parquet.stat().st_size > 0:
        m_schema_names = set(pq.read_schema(movies_parquet).names)
        if {"movieId", "title", "genres"}.issubset(m_schema_names):
            m_tbl = pq.read_table(movies_parquet, columns=["movieId", "title", "genres"])
            for mid, title, genres in zip(
                m_tbl["movieId"].to_pylist(),
                m_tbl["title"].to_pylist(),
                m_tbl["genres"].to_pylist(),
            ):
                if mid is None:
                    continue
                mid_int = int(mid)
                title_map[mid_int] = (
                    str(title) if title is not None else f"Movie #{mid_int}",
                    str(genres) if genres is not None else "Unknown",
                )

    results: list[dict] = []
    for rank, mid_np in enumerate(top_ids, start=1):
        mid = int(mid_np)
        cnt = int(global_counts[mid])
        avg = float(global_sums[mid] / cnt)
        title, genres = title_map.get(mid, (f"Movie #{mid}", "Unknown"))
        results.append(
            {
                "rank": rank,
                "movieId": mid,
                "title": title,
                "genres": genres,
                "avg_rating": round(avg, 4),
                "review_count": cnt,
            }
        )
    return results


def compute_yearly_trends(timestamps: np.ndarray, ratings: np.ndarray, num_threads: int) -> list[dict]:
    """연도별 평점 건수와 평균 추세를 병렬 히스토그램으로 산출합니다."""
    if timestamps.size == 0:
        return []

    ts_min = int(np.min(timestamps))
    ts_max = int(np.max(timestamps))
    if ts_min < VALID_TS_MIN or ts_max >= VALID_TS_MAX:
        valid_ts = timestamps[(timestamps >= VALID_TS_MIN) & (timestamps < VALID_TS_MAX)]
        if valid_ts.size == 0:
            return []
        ts_min = int(np.min(valid_ts))
        ts_max = int(np.max(valid_ts))

    start_year = datetime.fromtimestamp(ts_min, tz=timezone.utc).year
    end_year = datetime.fromtimestamp(ts_max, tz=timezone.utc).year
    years = np.arange(start_year, end_year + 1, dtype=np.int32)
    year_starts = np.array(
        [int(datetime(int(y), 1, 1, tzinfo=timezone.utc).timestamp()) for y in years],
        dtype=np.int64,
    )
    year_ends = np.array(
        [int(datetime(int(y) + 1, 1, 1, tzinfo=timezone.utc).timestamp()) for y in years],
        dtype=np.int64,
    )

    num_years = int(years.shape[0])
    num_slots = max(1, int(num_threads))
    # 64바이트 캐시 라인(16바이트 엔트리 4개) 경계 정렬로 스레드 간 False Sharing 방지
    padded_years = ((num_years + 3) // 4) * 4

    local_agg = np.zeros((num_slots, padded_years, 2), dtype=np.float64)
    global_sums = np.zeros(num_years, dtype=np.float64)
    global_counts = np.zeros(num_years, dtype=np.int64)

    kernel_yearly_hist_parallel(
        timestamps,
        ratings,
        year_starts,
        year_ends,
        local_agg,
        global_sums,
        global_counts,
    )

    trends: list[dict] = []
    for idx, y in enumerate(years):
        cnt = int(global_counts[idx])
        if cnt > 0:
            trends.append(
                {
                    "year": int(y),
                    "count": cnt,
                    "avg_rating": round(float(global_sums[idx] / cnt), 4),
                }
            )
    return trends


def generate_dashboard_chart(results: dict, output_png: Path) -> None:
    """발표 자료에 즉시 삽입할 수 있는 300 DPI 4분할 성능·인사이트 대시보드를 생성합니다."""
    configure_matplotlib_fonts()

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        f"MovieLens 32M ({results['dataset']['total_rows']:,} Rows) — Big Data Storage & HPC Parallel Benchmark",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )

    # 1. [좌상] 스토리지 포맷 용량 절감 (CSV vs Parquet)
    ax1 = axes[0, 0]
    io_res = results["storage_io"]
    csv_label = (
        "기준 CSV (참고치)\n(Row-Oriented Text)"
        if io_res.get("csv_size_estimated")
        else "원본 CSV\n(Row-Oriented Text)"
    )
    labels_s = [csv_label, "최적화 Parquet\n(Columnar + Snappy)"]
    sizes_s = [io_res["csv_size_mb"], io_res["parquet_size_mb"]]
    max_size = max(max(sizes_s), 1e-6)
    red_pct = io_res["size_reduction_pct"]
    pct_label = f"-{red_pct:.1f}% 절감" if red_pct >= 0 else f"+{abs(red_pct):.1f}% 증가"

    bars1 = ax1.bar(labels_s, sizes_s, color=["#94A3B8", "#2563EB"], width=0.48, edgecolor="none")
    ax1.set_title(f"1. 스토리지 포맷 용량 비교 ({pct_label})", fontweight="bold", pad=10)
    ax1.set_ylabel("디스크 점유 용량 (MB)")
    ax1.set_ylim(0, max_size * 1.22)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars1, sizes_s):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + max_size * 0.03,
            f"{val:,.1f} MB",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    # 2. [우상] 디스크 I/O 스캔 지연 시간 비교
    ax2 = axes[0, 1]
    io_labels: list[str] = []
    io_times: list[float] = []
    io_colors: list[str] = []
    if io_res["csv_single_read_sec"] is not None:
        io_labels.append("CSV 전체 읽기\n(Single-Thread)")
        io_times.append(io_res["csv_single_read_sec"])
        io_colors.append("#94A3B8")
    io_labels.extend(["Parquet 전체 읽기\n(All Columns)", "Parquet 선택 스캔\n(Pruning + Pushdown)"])
    io_times.extend([io_res["parquet_full_read_sec"], io_res["parquet_pruned_pushdown_sec"]])
    io_colors.extend(["#3B82F6", "#10B981"])
    max_io_time = max(max(io_times), 1e-6)

    bars2 = ax2.bar(io_labels, io_times, color=io_colors, width=0.5)
    ax2.set_title(f"2. I/O 스캔 소요 시간 (최대 {io_res['io_speedup_x']:.1f}x 가속)", fontweight="bold", pad=10)
    ax2.set_ylabel("소요 시간 (초, 낮을수록 우수)")
    ax2.set_ylim(0, max_io_time * 1.25)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars2, io_times):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + max_io_time * 0.03,
            f"{val:.3f}s",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    # 3. [좌하] 연산 커널별 단일 스레드 vs 멀티코어 병렬 성능
    ax3 = axes[1, 0]
    comp = results["compute_benchmarks"]
    tasks = ["SIMD/OpenMP\nReduction", "L3-Tiled 3-Phase\nPrefix Scan", "AoS Privatized\nGroupBy (Skew)"]
    serial_ms = [
        comp["reduction"]["serial_ms"],
        comp["prefix_scan"]["serial_ms"],
        comp["groupby"]["serial_ms"],
    ]
    parallel_ms = [
        comp["reduction"]["parallel_ms"],
        comp["prefix_scan"]["parallel_ms"],
        comp["groupby"]["parallel_ms"],
    ]
    speedups = [
        comp["reduction"]["speedup_x"],
        comp["prefix_scan"]["speedup_x"],
        comp["groupby"]["speedup_x"],
    ]
    max_comp_ms = max(max(serial_ms), max(parallel_ms), 1e-6)

    x = np.arange(len(tasks))
    w = 0.35
    b_ser = ax3.bar(x - w / 2, serial_ms, width=w, label="Single-Thread (1 Core)", color="#CBD5E1")
    b_par = ax3.bar(
        x + w / 2,
        parallel_ms,
        width=w,
        label=f"OpenMP Parallel ({results['hardware']['numba_threads']} Threads)",
        color="#2563EB",
    )
    ax3.set_title("3. 병렬 커널 실행 시간 (ms) 및 가속 배율", fontweight="bold", pad=10)
    ax3.set_ylabel("실행 시간 (ms, 낮을수록 우수)")
    ax3.set_xticks(x)
    ax3.set_xticklabels(tasks)
    ax3.set_ylim(0, max_comp_ms * 1.32)
    ax3.legend(loc="upper right", frameon=True, framealpha=0.9)
    ax3.grid(axis="y", linestyle="--", alpha=0.4)

    for idx_b in range(len(tasks)):
        s_val = serial_ms[idx_b]
        p_val = parallel_ms[idx_b]
        sp = speedups[idx_b]
        ax3.text(
            b_ser[idx_b].get_x() + w / 2,
            s_val + max_comp_ms * 0.02,
            f"{s_val:.1f}ms",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#475569",
        )
        ax3.text(
            b_par[idx_b].get_x() + w / 2,
            p_val + max_comp_ms * 0.02,
            f"{p_val:.1f}ms\n({sp:.2f}x)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1D4ED8" if sp >= 1.0 else "#DC2626",
        )

    # 4. [우하] 연도별 평점 참여량 및 평균 평점 시계열 추이
    ax4 = axes[1, 1]
    trends = results["yearly_trends"]
    if trends:
        yrs = [t["year"] for t in trends]
        cnts_m = [t["count"] / 1_000_000 for t in trends]
        avgs = [t["avg_rating"] for t in trends]
        yr_range = f"{yrs[0]}" if yrs[0] == yrs[-1] else f"{yrs[0]}–{yrs[-1]}"

        ax4.bar(yrs, cnts_m, color="#93C5FD", alpha=0.85, label="연간 평점 수 (백만 건)")
        ax4.set_title(f"4. MovieLens 32M 연도별 평점 추세 ({yr_range})", fontweight="bold", pad=10)
        ax4.set_xlabel("연도 (Year)")
        ax4.set_ylabel("평점 건수 (백만 건)", color="#1D4ED8")
        ax4.set_ylim(0, max(cnts_m) * 1.22)
        ax4.grid(axis="y", linestyle="--", alpha=0.35)

        ax4_twin = ax4.twinx()
        ax4_twin.plot(yrs, avgs, color="#DC2626", marker="o", markersize=3.5, linewidth=1.8, label="연평균 평점")
        ax4_twin.set_ylabel("평균 평점 (0.5 ~ 5.0)", color="#DC2626")
        y_lo = max(0.0, min(2.8, min(avgs) - 0.25))
        y_hi = min(5.2, max(4.5, max(avgs) + 0.35))
        ax4_twin.set_ylim(y_lo, y_hi)

        h1, l1 = ax4.get_legend_handles_labels()
        h2, l2 = ax4_twin.get_legend_handles_labels()
        ax4.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.88, fontsize=8.5)
    else:
        ax4.set_title("4. 연도별 평점 추세", fontweight="bold", pad=10)
        ax4.text(0.5, 0.5, "표시할 연도별 추세 데이터가 없습니다", ha="center", va="center", color="#64748B")
        ax4.set_axis_off()

    plt.tight_layout(rect=[0, 0, 1, 0.94])

    tmp_png = output_png.with_name(f"{output_png.stem}.{os.getpid()}.tmp.png")
    try:
        if tmp_png.exists():
            tmp_png.unlink()
        fig.savefig(tmp_png, dpi=300)
        plt.close(fig)
        for attempt in range(4):
            try:
                os.replace(tmp_png, output_png)
                break
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.25)
    finally:
        plt.close("all")
        if tmp_png.exists():
            try:
                tmp_png.unlink()
            except OSError:
                pass


def print_benchmark_summary(
    red: ReductionBenchmark,
    scan: PrefixScanBenchmark,
    gb: GroupByBenchmark,
    top10_movies: list[dict],
    min_reviews: int,
    results_json: Path,
    dashboard_png: Path,
) -> None:
    print("\n" + "=" * 72)
    print("  [DONE] HPC 병렬 연산 벤치마크 및 실데이터 분석 완료")
    print("=" * 72)
    print(
        f"  전체 평균 평점 : {red.mean_rating:.4f} ± {red.std_rating:.4f} "
        f"(4.0점 이상 비율: {red.high_rating_ratio_pct:.1f}%)"
    )
    print("-" * 72)
    print(
        f"  1. SIMD/OpenMP Reduction : {red.serial_ms:7.2f} ms -> {red.parallel_ms:6.2f} ms "
        f"({red.speedup_x:5.2f}x | {red.throughput_mrows_sec:,.1f} M rows/s | {red.bandwidth_gbs:5.1f} GB/s)"
    )
    print(
        f"  2. L3-Tiled Prefix Scan  : {scan.serial_ms:7.2f} ms -> {scan.parallel_ms:6.2f} ms "
        f"({scan.speedup_x:5.2f}x | {scan.bandwidth_gbs:5.1f} GB/s | 수치 검증 PASS)"
    )
    print(
        f"  3. AoS Privatized GroupBy: {gb.serial_ms:7.2f} ms -> {gb.parallel_ms:6.2f} ms "
        f"({gb.speedup_x:5.2f}x | {gb.bandwidth_gbs:5.1f} GB/s | 수치 검증 PASS)"
    )
    print("-" * 72)
    print(f"  [MovieLens 32M 명작 Top-5 미리보기 (리뷰 {min_reviews:,}건 이상)]")
    if top10_movies:
        for item in top10_movies[:5]:
            print(
                f"   #{item['rank']}  {item['title'][:42]:<42} | "
                f"평점 {item['avg_rating']:.3f} ({item['review_count']:,}건)"
            )
    else:
        print("   (기준 리뷰 수를 충족하는 영화가 없습니다)")
    print("-" * 72)
    print(f"  저장된 산출물 : {results_json.name}, {dashboard_png.name}")
    print("=" * 72)


def configure_numba_threads(requested_threads: int | None) -> int:
    max_threads = int(numba.config.NUMBA_NUM_THREADS)
    if requested_threads is not None:
        if requested_threads < 1 or requested_threads > max_threads:
            raise PipelineError(
                title="잘못된 스레드 수 옵션",
                reason=f"--threads 값은 1 이상 {max_threads} 이하이어야 합니다 (입력값: {requested_threads}).",
                action=f"--threads {min(6, max_threads)} 형태로 유효한 스레드 수를 지정하세요.",
            )
        numba.set_num_threads(requested_threads)
    return max(1, int(numba.get_num_threads()))


def run_benchmark_pipeline(
    base_dir: Path,
    repeats: int = 3,
    threads: int | None = None,
    min_reviews: int = DEFAULT_MIN_REVIEWS,
    skip_io: bool = False,
) -> None:
    if not base_dir.is_dir():
        raise PipelineError(
            title="데이터 폴더를 찾을 수 없습니다",
            reason=f"지정한 경로가 존재하지 않거나 폴더가 아닙니다: '{base_dir}'",
            action="--data-dir 옵션에 올바른 폴더 경로를 지정하세요.",
        )

    ratings_parquet = base_dir / RATINGS_PARQUET_NAME
    movies_parquet = base_dir / MOVIES_PARQUET_NAME
    results_json = base_dir / RESULTS_JSON_NAME
    dashboard_png = base_dir / DASHBOARD_PNG_NAME

    if not ratings_parquet.exists() or ratings_parquet.stat().st_size == 0:
        raise PipelineError(
            title="전처리된 Parquet 파일을 찾을 수 없습니다",
            reason=f"'{RATINGS_PARQUET_NAME}' 파일이 현재 폴더에 없습니다.",
            action="먼저 'py data_builder.py'를 실행하여 Parquet 파일을 생성한 뒤 다시 실행하세요.",
        )

    validate_ratings_parquet_schema(ratings_parquet)
    num_threads = configure_numba_threads(threads)
    cpu_logical = os.cpu_count() or num_threads

    print("=" * 72)
    print("  DCCS 410 — MovieLens 32M HPC 병렬 처리 벤치마크 파이프라인")
    print("=" * 72)
    print(f"  하드웨어 환경 : 논리 코어 {cpu_logical}개 / Numba OpenMP 스레드 {num_threads}개")

    # 1. Numba JIT 사전 컴파일 (순수 실행 시간 측정을 위한 Warm-up 분리)
    print("\n[STEP 1/5] LLVM JIT 병렬 커널 사전 컴파일(Warm-up) 중...")
    jit_sec = warmup_jit_kernels(num_threads)
    print(f"           사전 컴파일 완료 ({jit_sec:.2f}초)")

    # 2. 스토리지 및 디스크 I/O 벤치마크
    print("[STEP 2/5] 스토리지 압축률 및 Columnar I/O (Pruning/Pushdown) 측정 중...")
    io_metrics = benchmark_storage_and_io(base_dir, ratings_parquet, skip_csv_read=skip_io)
    red_pct = io_metrics["size_reduction_pct"]
    pct_str = f"-{red_pct}%" if red_pct >= 0 else f"+{abs(red_pct)}%"
    print(
        f"           용량 절감: {io_metrics['csv_size_mb']} MB -> {io_metrics['parquet_size_mb']} MB ({pct_str})"
    )
    print(
        f"           선택 스캔: {io_metrics['parquet_pruned_pushdown_sec']:.3f}초 "
        f"(고평점 필터 결과 {io_metrics['filtered_high_rating_rows']:,}건, {io_metrics['io_speedup_x']}x 가속)"
    )

    # 3. 인메모리 NumPy 배열 로딩
    print("[STEP 3/5] 3,200만 건 컬럼 데이터 메모리 로딩 중...")
    loaded = load_ratings_arrays(ratings_parquet)
    print(
        f"           메모리 적재 완료: {loaded.total_rows:,}행, "
        f"최대 movieId={loaded.max_movie_id:,} ({loaded.load_sec:.2f}초)"
    )

    # 4. 3대 핵심 병렬 알고리즘 벤치마크
    print(f"[STEP 4/5] {loaded.total_rows:,}건 병렬 연산 벤치마크 수행 중 (각 {repeats}회 반복 측정)...")
    red_metrics = benchmark_reduction(loaded.ratings, repeats=repeats)
    scan_metrics = benchmark_prefix_scan(loaded.ratings, num_threads=num_threads, repeats=repeats)
    gb_metrics, par_sums, par_counts = benchmark_groupby(
        loaded.movie_ids,
        loaded.ratings,
        max_movie_id=loaded.max_movie_id,
        num_threads=num_threads,
        repeats=repeats,
    )

    # 5. 실제 명작 Top-10 조인, 연도별 추세 분석, 결과 및 차트 저장
    print("[STEP 5/5] 명작 영화 Top-10 추출 및 300 DPI 발표 대시보드 생성 중...")
    top10_movies = extract_top10_movies(movies_parquet, par_sums, par_counts, min_reviews=min_reviews)
    yearly_trends = compute_yearly_trends(loaded.timestamps, loaded.ratings, num_threads=num_threads)

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "logical_cores": int(cpu_logical),
            "numba_threads": int(num_threads),
            "jit_warmup_sec": round(jit_sec, 4),
        },
        "dataset": {
            "name": "MovieLens-32M",
            "total_rows": loaded.total_rows,
            "max_movie_id": loaded.max_movie_id,
            "global_mean_rating": red_metrics.mean_rating,
            "global_std_rating": red_metrics.std_rating,
            "high_rating_count": red_metrics.high_rating_count,
            "high_rating_ratio_pct": red_metrics.high_rating_ratio_pct,
        },
        "storage_io": io_metrics,
        "compute_benchmarks": {
            "reduction": {
                "serial_ms": red_metrics.serial_ms,
                "parallel_ms": red_metrics.parallel_ms,
                "serial_median_ms": red_metrics.serial_median_ms,
                "parallel_median_ms": red_metrics.parallel_median_ms,
                "speedup_x": red_metrics.speedup_x,
                "throughput_mrows_sec": red_metrics.throughput_mrows_sec,
                "bandwidth_gbs": red_metrics.bandwidth_gbs,
            },
            "prefix_scan": asdict(scan_metrics),
            "groupby": asdict(gb_metrics),
        },
        "top10_movies": top10_movies,
        "yearly_trends": yearly_trends,
    }

    atomic_write_bytes(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"),
        results_json,
    )
    generate_dashboard_chart(results, dashboard_png)
    print_benchmark_summary(
        red=red_metrics,
        scan=scan_metrics,
        gb=gb_metrics,
        top10_movies=top10_movies,
        min_reviews=min_reviews,
        results_json=results_json,
        dashboard_png=dashboard_png,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MovieLens 32M Parquet에 대해 HPC 병렬 연산 벤치마크와 시각화를 수행합니다."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="ratings_32m.parquet이 위치한 폴더 경로 (기본값: 현재 스크립트 폴더)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="각 벤치마크 커널의 반복 측정 횟수 (기본값: 3)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Numba OpenMP 병렬 스레드 수 지정 (미지정 시 시스템 기본값 사용)",
    )
    parser.add_argument(
        "--min-reviews",
        type=int,
        default=DEFAULT_MIN_REVIEWS,
        help=f"명작 Top-10 후보 최소 리뷰 수 기준 (기본값: {DEFAULT_MIN_REVIEWS:,})",
    )
    parser.add_argument(
        "--skip-io",
        action="store_true",
        help="원본 CSV 전체 읽기 측정을 생략하고 커널 벤치마크를 빠르게 실행",
    )
    return parser.parse_args()


def main() -> int:
    configure_console_streams()
    try:
        args = parse_args()
        if args.repeats < 1:
            raise PipelineError(
                title="잘못된 반복 횟수 옵션",
                reason=f"--repeats 값은 1 이상이어야 합니다 (입력값: {args.repeats}).",
                action="--repeats 3 과 같이 1 이상의 정수를 지정하세요.",
            )
        if args.min_reviews < 1:
            raise PipelineError(
                title="잘못된 최소 리뷰 수 옵션",
                reason=f"--min-reviews 값은 1 이상이어야 합니다 (입력값: {args.min_reviews}).",
                action="--min-reviews 5000 과 같이 1 이상의 정수를 지정하세요.",
            )
        run_benchmark_pipeline(
            args.data_dir.resolve(),
            repeats=args.repeats,
            threads=args.threads,
            min_reviews=args.min_reviews,
            skip_io=args.skip_io,
        )
        return 0
    except PipelineError as exc:
        print_clean_error(exc.title, exc.reason, exc.action)
        return 1
    except KeyboardInterrupt:
        print_clean_error(
            title="사용자 작업 중단",
            reason="Ctrl+C 입력으로 벤치마크가 중단되었습니다.",
            action="필요 시 'py hpc_pipeline.py'를 다시 실행하세요.",
        )
        return 130
    except MemoryError:
        print_clean_error(
            title="메모리 부족 (Out of Memory)",
            reason="3,200만 건 배열 또는 스레드별 로컬 버퍼를 할당할 메모리가 부족합니다.",
            action="불필요한 프로그램을 종료하거나 '--threads 6' 옵션으로 스레드 수를 줄여 실행하세요.",
        )
        return 1
    except PermissionError as exc:
        print_clean_error(
            title="파일 접근 권한 거부",
            reason=f"다른 프로그램이 파일을 열고 있습니다 ({exc.filename}).",
            action="열려 있는 이미지나 JSON 파일을 닫고 다시 실행하세요.",
        )
        return 1
    except OSError as exc:
        print_clean_error(
            title="디스크 입출력(I/O) 오류",
            reason=str(exc),
            action="디스크 여유 공간과 경로를 확인한 뒤 다시 실행하세요.",
        )
        return 1
    except Exception as exc:
        print_clean_error(
            title=f"예기치 않은 오류 ({type(exc).__name__})",
            reason=str(exc),
            action="입력 파일과 패키지 설치 상태를 확인한 뒤 다시 실행하세요.",
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())