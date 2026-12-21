from __future__ import annotations

import argparse
import gc
import os
import shutil
import sys
import time
import zipfile
import zlib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path


def configure_console_streams() -> None:
    """Windows 콘솔 환경에서 UTF-8 출력 오류가 발생하지 않도록 스트림을 안전하게 설정합니다."""
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


try:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as pv
    import pyarrow.parquet as pq
except ImportError as exc:
    configure_console_streams()
    missing_pkg = exc.name or "pyarrow"
    print(
        f"\n[ERROR] 필수 라이브러리({missing_pkg})가 설치되지 않았습니다.\n"
        "        터미널에서 'py -m pip install pyarrow'를 실행한 뒤 다시 시도하세요.",
        file=sys.stderr,
    )
    sys.exit(1)

REQUIRED_RATING_COLS = ("userId", "movieId", "rating", "timestamp")
REQUIRED_MOVIE_COLS = ("movieId", "title", "genres")

RATING_COLUMN_TYPES: dict[str, pa.DataType] = {
    "userId": pa.int32(),
    "movieId": pa.int32(),
    "rating": pa.float32(),
    "timestamp": pa.int64(),
}
MOVIE_COLUMN_TYPES: dict[str, pa.DataType] = {
    "movieId": pa.int32(),
    "title": pa.string(),
    "genres": pa.string(),
}

RATINGS_REQUIRED_META_KEYS = (
    b"dataset_name",
    b"sorted_by",
    b"min_movie_id",
    b"max_movie_id",
    b"min_timestamp",
    b"max_timestamp",
)

# 고카디널리티 timestamp의 딕셔너리 생성/폴백 낭비를 막고 압축률과 읽기 속도를 균형 최적화
RATINGS_DICT_COLS = ["userId", "movieId", "rating"]
MOVIES_DICT_COLS = ["genres"]

RATINGS_PARQUET_NAME = "ratings_32m.parquet"
MOVIES_PARQUET_NAME = "movies_32m.parquet"

DEFAULT_RATINGS_ROW_GROUP_SIZE = 2_000_000
MOVIES_ROW_GROUP_SIZE = 100_000
DEFAULT_CSV_BLOCK_SIZE_MB = 16
DEFAULT_COMPRESSION = "snappy"
SUPPORTED_COMPRESSIONS = ("snappy", "zstd", "gzip", "lz4", "none")

STREAM_BUFFER_BYTES = 1024 * 1024  # 1 MB
SORT_CHECK_PROBE_ROWS = 10_000
SORT_CHECK_CHUNK_ROWS = 500_000

MIN_VALID_RATING = 0.0
MAX_VALID_RATING = 5.0


class DataBuildError(Exception):
    """사용자에게 명확한 원인 및 해결 가이드를 전달하기 위한 전처리 전용 예외."""


@dataclass(frozen=True)
class BuildConfig:
    base_dir: Path
    compression: str = DEFAULT_COMPRESSION
    row_group_size: int = DEFAULT_RATINGS_ROW_GROUP_SIZE
    csv_block_size_mb: int = DEFAULT_CSV_BLOCK_SIZE_MB
    force_extract: bool = False


@dataclass(frozen=True)
class RawDatasetPaths:
    ratings_csv: Path
    movies_csv: Path | None
    extract_sec: float = 0.0


@dataclass(frozen=True)
class RatingStats:
    num_rows: int
    min_movie_id: int
    max_movie_id: int
    min_ts: int
    max_ts: int


@dataclass(frozen=True)
class BuildMetrics:
    csv_size_mb: float
    parquet_size_mb: float
    reduction_pct: float
    row_groups: int
    movie_count: int
    extract_sec: float
    read_sec: float
    sort_sec: float
    write_ratings_sec: float
    write_movies_sec: float
    verify_sec: float
    total_wall_sec: float


def format_utc_date(ts_seconds: int) -> str:
    """Windows 음수 타임스탬프 OSError 및 극단 int64 OverflowError를 방어하며 UTC 날짜로 변환합니다."""
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    try:
        return (epoch + timedelta(seconds=ts_seconds)).strftime("%Y-%m-%d")
    except (OverflowError, ValueError, OSError):
        return f"ts={ts_seconds}"


def unlink_quietly(path: Path) -> None:
    """임시 파일을 예외 없이 안전하게 삭제합니다."""
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def make_pid_temp_path(target_path: Path) -> Path:
    """동시 실행 시 충돌을 막기 위해 PID를 포함한 임시 파일 경로를 생성합니다."""
    return target_path.with_name(f"{target_path.name}.{os.getpid()}.tmp")


def atomic_replace_with_retry(src_tmp: Path, target_path: Path, retries: int = 4) -> None:
    """Windows 환경의 일시적 파일 잠금(PermissionError)을 재시도하며 원자적으로 교체합니다."""
    for attempt in range(retries):
        try:
            os.replace(src_tmp, target_path)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(0.25)


def atomic_write_parquet(
    table: pa.Table,
    target_path: Path,
    compression: str = DEFAULT_COMPRESSION,
    row_group_size: int = DEFAULT_RATINGS_ROW_GROUP_SIZE,
    use_dictionary: bool | list[str] = True,
) -> None:
    """임시 파일에 먼저 기록한 뒤 원자적으로 교체하여 중단 시 파일 손상을 방지합니다."""
    tmp_path = make_pid_temp_path(target_path)
    unlink_quietly(tmp_path)
    arrow_compression = None if compression.lower() == "none" else compression
    try:
        pq.write_table(
            table,
            tmp_path,
            compression=arrow_compression,
            row_group_size=row_group_size,
            use_dictionary=use_dictionary,
            write_statistics=True,
        )
        atomic_replace_with_retry(tmp_path, target_path)
    finally:
        unlink_quietly(tmp_path)


# ==============================================================================
# STEP 1: 원본 CSV 탐색 및 오프라인 ZIP 추출
# ==============================================================================


def _find_zip_member(zf: zipfile.ZipFile, target_filename: str) -> zipfile.ZipInfo | None:
    """ZIP 내부에서 숨김/메타데이터 경로(__MACOSX 등)를 제외하고 대상 CSV 엔트리를 찾습니다."""
    matches: list[zipfile.ZipInfo] = []
    for info in zf.infolist():
        if info.is_dir():
            continue
        parts = Path(info.filename).parts
        if any(part == "__MACOSX" or part.startswith(".") for part in parts):
            continue
        if parts and parts[-1] == target_filename:
            matches.append(info)

    if not matches:
        return None
    matches.sort(key=lambda item: (len(Path(item.filename).parts), item.filename))
    return matches[0]


def _extract_member_atomic(zf: zipfile.ZipFile, info: zipfile.ZipInfo, dest_path: Path) -> None:
    """ZIP 내부 단일 파일을 PID 임시 파일 경유 스트리밍으로 안전하게 추출합니다."""
    if info.file_size == 0:
        raise DataBuildError(f"압축 파일 내부의 '{info.filename}' 파일이 비어 있습니다(0 Bytes).")

    tmp_path = make_pid_temp_path(dest_path)
    unlink_quietly(tmp_path)
    try:
        with zf.open(info) as src, open(tmp_path, "wb") as dst:
            shutil.copyfileobj(src, dst, length=STREAM_BUFFER_BYTES)
        atomic_replace_with_retry(tmp_path, dest_path)
    finally:
        unlink_quietly(tmp_path)


def extract_from_zip(zip_path: Path, extract_dir: Path) -> RawDatasetPaths:
    """ZIP 아카이브에서 ratings.csv와 movies.csv를 오프라인으로 추출합니다."""
    if zip_path.stat().st_size == 0:
        raise DataBuildError(f"압축 파일이 비어 있습니다(0 Bytes): {zip_path}")

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            rating_info = _find_zip_member(zf, "ratings.csv")
            movie_info = _find_zip_member(zf, "movies.csv")

            if rating_info is None:
                raise DataBuildError(
                    f"압축 파일({zip_path.name}) 내부에 'ratings.csv'가 존재하지 않습니다.\n"
                    "        올바른 MovieLens 32M 배포 파일(ml-32m.zip)인지 확인해 주세요."
                )

            extract_dir.mkdir(parents=True, exist_ok=True)
            out_ratings = extract_dir / "ratings.csv"
            out_movies: Path | None = None

            print(f"[STEP 1/5] 로컬 압축 파일({zip_path.name})에서 원본 CSV 추출 중...")
            t0 = time.perf_counter()
            _extract_member_atomic(zf, rating_info, out_ratings)

            if movie_info is not None:
                out_movies = extract_dir / "movies.csv"
                _extract_member_atomic(zf, movie_info, out_movies)

            extract_sec = time.perf_counter() - t0
            print(f"           추출 완료 ({extract_sec:.2f}초)")
            return RawDatasetPaths(
                ratings_csv=out_ratings,
                movies_csv=out_movies,
                extract_sec=extract_sec,
            )

    except (zipfile.BadZipFile, zlib.error, EOFError) as exc:
        raise DataBuildError(
            f"압축 파일이 손상되었거나 다운로드가 불완전합니다: {zip_path}\n"
            "        파일을 다시 다운로드한 뒤 실행해 주세요."
        ) from exc


def locate_raw_files(base_dir: Path, force_extract: bool = False) -> RawDatasetPaths:
    """로컬 폴더에서 ratings.csv를 찾고, 없거나 강제 재추출 옵션 시 ml-32m.zip에서 추출합니다."""
    if not base_dir.exists() or not base_dir.is_dir():
        raise DataBuildError(f"지정한 작업 경로가 존재하지 않습니다: {base_dir}")

    zip_path = base_dir / "ml-32m.zip"
    if force_extract:
        if not zip_path.exists():
            raise DataBuildError(
                f"--force-extract 옵션이 지정되었으나 '{zip_path.name}' 파일이 없습니다: {base_dir}"
            )
        if not zip_path.is_file():
            raise DataBuildError(f"대상 경로가 일반 파일이 아닙니다: {zip_path}")
        return extract_from_zip(zip_path, base_dir / "ml-32m")

    candidates = (
        base_dir / "ml-32m" / "ratings.csv",
        base_dir / "ratings.csv",
    )
    for path in candidates:
        if path.exists():
            if not path.is_file():
                raise DataBuildError(f"대상 경로가 일반 파일이 아닙니다: {path}")
            if path.stat().st_size == 0:
                raise DataBuildError(f"원본 파일이 비어 있습니다(0 Bytes): {path}")

            movies_path = path.parent / "movies.csv"
            valid_movies: Path | None = None
            if movies_path.exists():
                if not movies_path.is_file() or movies_path.stat().st_size == 0:
                    print(
                        f"  [WARN] '{movies_path}' 파일이 비어 있거나 일반 파일이 아니어서 "
                        "영화 메타데이터 변환을 건너뜁니다.",
                        file=sys.stderr,
                    )
                else:
                    valid_movies = movies_path

            print("[STEP 1/5] 로컬 원본 CSV 파일 확인 완료")
            return RawDatasetPaths(ratings_csv=path, movies_csv=valid_movies, extract_sec=0.0)

    if zip_path.exists():
        if not zip_path.is_file():
            raise DataBuildError(f"대상 경로가 일반 파일이 아닙니다: {zip_path}")
        return extract_from_zip(zip_path, base_dir / "ml-32m")

    raise DataBuildError(
        "원본 데이터셋(ratings.csv 또는 ml-32m.zip)을 찾을 수 없습니다.\n"
        f"        - 탐색한 경로: {base_dir}\n"
        "        - 해결 방법  : GroupLens(https://grouplens.org/datasets/movielens/32m/)에서\n"
        "                       'ml-32m.zip'을 내려받아 위 폴더에 넣은 뒤 다시 실행하세요."
    )


# ==============================================================================
# STEP 2~3: CSV 로딩, 무결성 검증, 시계열 정렬 및 메타데이터 주입
# ==============================================================================


def validate_and_summarize_ratings(table: pa.Table) -> RatingStats:
    """변환 전 스키마, 결측치, NaN/Inf 및 값 범위를 검증하고 핵심 경계값을 반환합니다."""
    missing = [col for col in REQUIRED_RATING_COLS if col not in table.column_names]
    if missing:
        raise DataBuildError(f"ratings.csv에 필수 컬럼이 누락되었습니다: {missing}")

    if table.num_rows == 0:
        raise DataBuildError("ratings.csv에 데이터 행이 없습니다.")

    for col in REQUIRED_RATING_COLS:
        nulls = table[col].null_count
        if nulls > 0:
            raise DataBuildError(f"'{col}' 컬럼에 결측치({nulls:,}건)가 포함되어 있습니다.")

    # 반전 배열 할당 없이 단일 패스로 NaN/Inf 여부 검증
    all_finite = bool(pc.all(pc.is_finite(table["rating"])).as_py())
    if not all_finite:
        raise DataBuildError("'rating' 컬럼에 NaN 또는 무한대(Inf) 값이 포함되어 있습니다.")

    rating_bounds = pc.min_max(table["rating"]).as_py()
    min_r, max_r = rating_bounds["min"], rating_bounds["max"]
    if min_r < MIN_VALID_RATING or max_r > MAX_VALID_RATING:
        raise DataBuildError(
            f"비정상적인 평점 범위가 감지되었습니다: min={min_r}, max={max_r} "
            f"(허용 범위: {MIN_VALID_RATING} ~ {MAX_VALID_RATING})"
        )

    user_bounds = pc.min_max(table["userId"]).as_py()
    if int(user_bounds["min"]) < 1:
        raise DataBuildError(f"비정상적인 userId가 감지되었습니다: min={user_bounds['min']} (1 이상이어야 함)")

    movie_bounds = pc.min_max(table["movieId"]).as_py()
    min_movie_id = int(movie_bounds["min"])
    max_movie_id = int(movie_bounds["max"])
    if min_movie_id < 1:
        raise DataBuildError(f"비정상적인 movieId가 감지되었습니다: min={min_movie_id} (1 이상이어야 함)")

    ts_bounds = pc.min_max(table["timestamp"]).as_py()
    min_ts = int(ts_bounds["min"])
    max_ts = int(ts_bounds["max"])

    return RatingStats(
        num_rows=int(table.num_rows),
        min_movie_id=min_movie_id,
        max_movie_id=max_movie_id,
        min_ts=min_ts,
        max_ts=max_ts,
    )


def load_ratings_csv(ratings_csv: Path, block_size_mb: int) -> tuple[pa.Table, RatingStats, float]:
    """PyArrow 멀티스레드 파서로 ratings.csv를 다운캐스팅 로딩하고 무결성을 검증합니다."""
    t0 = time.perf_counter()
    try:
        read_opts = pv.ReadOptions(
            use_threads=True,
            block_size=block_size_mb * 1024 * 1024,
        )
        convert_opts = pv.ConvertOptions(
            column_types=RATING_COLUMN_TYPES,
            include_columns=list(REQUIRED_RATING_COLS),
            strings_can_be_null=False,
        )
        table = pv.read_csv(ratings_csv, read_options=read_opts, convert_options=convert_opts)
    except pa.ArrowException as exc:
        raise DataBuildError(f"ratings.csv 파싱 실패 (컬럼 누락 또는 형식 손상): {exc}") from exc

    stats = validate_and_summarize_ratings(table)
    return table, stats, time.perf_counter() - t0


def is_timestamp_sorted(
    ts_col: pa.ChunkedArray,
    chunk_rows: int = SORT_CHECK_CHUNK_ROWS,
) -> bool:
    """
    대용량 임시 배열 할당과 int64 뺄셈 오버플로 없이 윈도우 단위 비교(Early-Exit)로
    오름차순 정렬 여부를 판별합니다.
    """
    n = len(ts_col)
    if n <= 1:
        return True

    probe_n = min(SORT_CHECK_PROBE_ROWS, n)
    head = ts_col.slice(0, probe_n)
    if not bool(pc.all(pc.greater_equal(head.slice(1), head.slice(0, probe_n - 1))).as_py()):
        return False
    if probe_n == n:
        return True

    offset = probe_n - 1
    while offset < n - 1:
        length = min(chunk_rows + 1, n - offset)
        window = ts_col.slice(offset, length)
        if not bool(pc.all(pc.greater_equal(window.slice(1), window.slice(0, length - 1))).as_py()):
            return False
        offset += length - 1
    return True


def ensure_timestamp_sorted(table: pa.Table) -> tuple[pa.Table, bool, float]:
    """이미 정렬되어 있으면 재정렬을 생략하고, 미정렬 시 timestamp 오름차순으로 정렬합니다."""
    t0 = time.perf_counter()
    if is_timestamp_sorted(table["timestamp"]):
        return table, False, time.perf_counter() - t0

    sorted_table = table.sort_by([("timestamp", "ascending")])
    del table
    gc.collect()
    return sorted_table, True, time.perf_counter() - t0


def attach_dataset_metadata(table: pa.Table, stats: RatingStats) -> pa.Table:
    """후속 HPC 파이프라인이 메타데이터만으로 경계값을 파악할 수 있도록 커스텀 메타데이터를 주입합니다."""
    existing_meta = table.schema.metadata or {}
    custom_meta = {
        **existing_meta,
        b"dataset_name": b"MovieLens-32M",
        b"sorted_by": b"timestamp:asc",
        b"num_rows": str(stats.num_rows).encode("utf-8"),
        b"min_movie_id": str(stats.min_movie_id).encode("utf-8"),
        b"max_movie_id": str(stats.max_movie_id).encode("utf-8"),
        b"min_timestamp": str(stats.min_ts).encode("utf-8"),
        b"max_timestamp": str(stats.max_ts).encode("utf-8"),
    }
    return table.replace_schema_metadata(custom_meta)


# ==============================================================================
# STEP 4~5: Parquet 저장 및 사후 스키마·메타데이터 교차 검증
# ==============================================================================


def build_movies_parquet(movies_csv: Path, output_path: Path, compression: str) -> tuple[int, float]:
    """영화 제목 및 장르 메타데이터(movies.csv)를 엄격 검증 후 Parquet으로 변환합니다."""
    t0 = time.perf_counter()
    try:
        read_opts = pv.ReadOptions(use_threads=True)
        convert_opts = pv.ConvertOptions(
            column_types=MOVIE_COLUMN_TYPES,
            include_columns=list(REQUIRED_MOVIE_COLS),
            strings_can_be_null=False,
        )
        movies_table = pv.read_csv(movies_csv, read_options=read_opts, convert_options=convert_opts)
    except pa.ArrowException as exc:
        raise DataBuildError(f"movies.csv 파싱 중 오류가 발생했습니다: {exc}") from exc

    if movies_table.num_rows == 0:
        raise DataBuildError("movies.csv에 데이터 행이 없습니다.")

    for col in REQUIRED_MOVIE_COLS:
        nulls = movies_table[col].null_count
        if nulls > 0:
            raise DataBuildError(f"movies.csv의 '{col}' 컬럼에 결측치({nulls:,}건)가 포함되어 있습니다.")

    movie_bounds = pc.min_max(movies_table["movieId"]).as_py()
    if int(movie_bounds["min"]) < 1:
        raise DataBuildError(f"movies.csv에 비정상적인 movieId가 포함되어 있습니다: min={movie_bounds['min']}")

    unique_movies = int(pc.count_distinct(movies_table["movieId"]).as_py())
    if unique_movies != movies_table.num_rows:
        raise DataBuildError(
            f"movies.csv에 중복된 movieId가 존재합니다 (전체 {movies_table.num_rows:,}행 중 고유 {unique_movies:,}건)."
        )

    atomic_write_parquet(
        movies_table,
        output_path,
        compression=compression,
        row_group_size=MOVIES_ROW_GROUP_SIZE,
        use_dictionary=MOVIES_DICT_COLS,
    )
    return int(movies_table.num_rows), time.perf_counter() - t0


def verify_written_parquet(
    parquet_path: Path,
    expected_rows: int,
    expected_cols: tuple[str, ...],
    expected_types: dict[str, pa.DataType],
    required_meta_keys: tuple[bytes, ...] = (),
) -> pq.FileMetaData:
    """디스크에 기록된 Parquet의 크기, 행 수, 컬럼명, 데이터 타입, 커스텀 메타데이터를 사후 검증합니다."""
    if not parquet_path.exists() or parquet_path.stat().st_size == 0:
        raise DataBuildError(f"출력 파일이 정상적으로 생성되지 않았습니다: {parquet_path}")

    try:
        meta = pq.read_metadata(parquet_path)
        schema = pq.read_schema(parquet_path)
    except pa.ArrowException as exc:
        raise DataBuildError(f"생성된 Parquet 메타데이터 검증 실패 ({parquet_path.name}): {exc}") from exc

    if meta.num_rows != expected_rows:
        raise DataBuildError(
            f"{parquet_path.name} 행 수 불일치 감지 (예상: {expected_rows:,}, 실제: {meta.num_rows:,})"
        )

    if tuple(schema.names) != expected_cols:
        raise DataBuildError(
            f"{parquet_path.name} 컬럼 스키마 불일치 감지 (예상: {expected_cols}, 실제: {tuple(schema.names)})"
        )

    for col, expected_type in expected_types.items():
        actual_type = schema.field(col).type
        if actual_type != expected_type:
            raise DataBuildError(
                f"{parquet_path.name} '{col}' 타입 불일치 감지 (예상: {expected_type}, 실제: {actual_type})"
            )

    if required_meta_keys:
        schema_meta = schema.metadata or {}
        missing_meta = [key.decode("utf-8") for key in required_meta_keys if key not in schema_meta]
        if missing_meta:
            raise DataBuildError(
                f"{parquet_path.name} 필수 커스텀 메타데이터 누락: {missing_meta}"
            )

    return meta


def print_build_summary(
    stats: RatingStats,
    metrics: BuildMetrics,
    config: BuildConfig,
    movies_parquet_name: str,
) -> None:
    start_date = format_utc_date(stats.min_ts)
    end_date = format_utc_date(stats.max_ts)

    print("\n" + "=" * 66)
    print("  [DONE] MovieLens 32M Parquet 변환 및 검증 완료")
    print("=" * 66)
    print(f"  총 평점 레코드 : {stats.num_rows:,}건 (Row Groups: {metrics.row_groups}개, 압축: {config.compression})")
    if metrics.movie_count > 0:
        print(f"  영화 메타데이터: {metrics.movie_count:,}편 -> {movies_parquet_name}")
    print(f"  movieId 범위   : {stats.min_movie_id:,} ~ {stats.max_movie_id:,}")
    print(f"  시계열 범위    : {start_date} ~ {end_date}")
    print(f"  원본 CSV 용량  : {metrics.csv_size_mb:,.1f} MB")
    print(f"  Parquet 용량   : {metrics.parquet_size_mb:,.1f} MB (용량 {metrics.reduction_pct:.1f}% 절감)")

    stage_parts = []
    if metrics.extract_sec > 0.0:
        stage_parts.append(f"추출 {metrics.extract_sec:.2f}s")
    stage_parts.extend(
        [
            f"읽기 {metrics.read_sec:.2f}s",
            f"정렬 {metrics.sort_sec:.2f}s",
            f"쓰기 {metrics.write_ratings_sec + metrics.write_movies_sec:.2f}s",
            f"검증 {metrics.verify_sec:.2f}s",
        ]
    )
    print(f"  총 벽시계 시간 : {metrics.total_wall_sec:.2f}초 ({' / '.join(stage_parts)})")
    print("=" * 66)


def run_pipeline(config: BuildConfig) -> None:
    t_wall_start = time.perf_counter()
    ratings_parquet = config.base_dir / RATINGS_PARQUET_NAME
    movies_parquet = config.base_dir / MOVIES_PARQUET_NAME

    # 1. 원본 CSV 탐색 또는 ZIP 추출
    raw_paths = locate_raw_files(config.base_dir, force_extract=config.force_extract)
    csv_size_mb = raw_paths.ratings_csv.stat().st_size / (1024 * 1024)
    print(f"           대상 파일: {raw_paths.ratings_csv} ({csv_size_mb:.1f} MB)")

    # 2. 멀티스레드 CSV 로딩 및 무결성 검증
    print(
        f"[STEP 2/5] PyArrow 멀티스레드 엔진으로 CSV 로딩 및 무결성 검증 중 "
        f"(block={config.csv_block_size_mb} MB)..."
    )
    table, stats, read_sec = load_ratings_csv(raw_paths.ratings_csv, config.csv_block_size_mb)
    throughput_mbps = csv_size_mb / max(read_sec, 1e-6)
    print(f"           로딩 및 검증 완료: {stats.num_rows:,}행 ({read_sec:.2f}초, {throughput_mbps:.1f} MB/s)")

    # 3. 시계열 정렬 여부 확인 및 조건부 오름차순 정렬
    print("[STEP 3/5] 시계열 분석을 위한 timestamp 정렬 상태 확인 중...")
    table, did_sort, sort_sec = ensure_timestamp_sorted(table)
    if did_sort:
        print(f"           timestamp 오름차순 정렬 완료 ({sort_sec:.2f}초)")
    else:
        print(f"           이미 timestamp 오름차순 정렬됨 -> 재정렬 생략 ({sort_sec:.2f}초)")

    table = attach_dataset_metadata(table, stats)

    # 4. Columnar Parquet 변환 저장
    print(
        f"[STEP 4/5] Columnar Parquet 저장 중 -> {ratings_parquet.name} "
        f"(compression={config.compression}, row_group={config.row_group_size:,})..."
    )
    t_write = time.perf_counter()
    atomic_write_parquet(
        table,
        ratings_parquet,
        compression=config.compression,
        row_group_size=config.row_group_size,
        use_dictionary=RATINGS_DICT_COLS,
    )
    del table
    gc.collect()
    write_ratings_sec = time.perf_counter() - t_write

    movie_count = 0
    write_movies_sec = 0.0
    if raw_paths.movies_csv is not None:
        movie_count, write_movies_sec = build_movies_parquet(
            raw_paths.movies_csv,
            movies_parquet,
            compression=config.compression,
        )
    elif movies_parquet.exists():
        print(
            f"  [WARN] movies.csv를 찾지 못해 기존 '{movies_parquet.name}'을 갱신하지 않았습니다.",
            file=sys.stderr,
        )

    # 5. 저장된 Parquet 파일 사후 무결성 교차 검증
    print("[STEP 5/5] 출력 파일 스키마·타입·메타데이터 교차 검증 중...")
    t_verify = time.perf_counter()
    written_meta = verify_written_parquet(
        ratings_parquet,
        expected_rows=stats.num_rows,
        expected_cols=REQUIRED_RATING_COLS,
        expected_types=RATING_COLUMN_TYPES,
        required_meta_keys=RATINGS_REQUIRED_META_KEYS,
    )
    if movie_count > 0:
        verify_written_parquet(
            movies_parquet,
            expected_rows=movie_count,
            expected_cols=REQUIRED_MOVIE_COLS,
            expected_types=MOVIE_COLUMN_TYPES,
        )
    verify_sec = time.perf_counter() - t_verify

    parquet_size_mb = ratings_parquet.stat().st_size / (1024 * 1024)
    reduction_pct = (1.0 - parquet_size_mb / max(csv_size_mb, 1e-6)) * 100.0

    metrics = BuildMetrics(
        csv_size_mb=csv_size_mb,
        parquet_size_mb=parquet_size_mb,
        reduction_pct=reduction_pct,
        row_groups=int(written_meta.num_row_groups),
        movie_count=movie_count,
        extract_sec=raw_paths.extract_sec,
        read_sec=read_sec,
        sort_sec=sort_sec,
        write_ratings_sec=write_ratings_sec,
        write_movies_sec=write_movies_sec,
        verify_sec=verify_sec,
        total_wall_sec=time.perf_counter() - t_wall_start,
    )
    print_build_summary(stats, metrics, config, MOVIES_PARQUET_NAME)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MovieLens 32M 원본 CSV를 시계열 정렬된 Columnar Parquet으로 변환합니다."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="ml-32m.zip 또는 ratings.csv가 위치한 폴더 경로 (기본값: 현재 스크립트 폴더)",
    )
    parser.add_argument(
        "--compression",
        type=str.lower,
        choices=SUPPORTED_COMPRESSIONS,
        default=DEFAULT_COMPRESSION,
        help=f"Parquet 압축 코덱 선택 (기본값: {DEFAULT_COMPRESSION})",
    )
    parser.add_argument(
        "--row-group-size",
        type=int,
        default=DEFAULT_RATINGS_ROW_GROUP_SIZE,
        help=f"ratings Parquet Row Group 행 수 (기본값: {DEFAULT_RATINGS_ROW_GROUP_SIZE:,})",
    )
    parser.add_argument(
        "--csv-block-size-mb",
        type=int,
        default=DEFAULT_CSV_BLOCK_SIZE_MB,
        help=f"PyArrow 멀티스레드 CSV 파싱 블록 크기(MB) (기본값: {DEFAULT_CSV_BLOCK_SIZE_MB})",
    )
    parser.add_argument(
        "--force-extract",
        action="store_true",
        help="로컬 CSV가 있더라도 ml-32m.zip에서 강제로 다시 추출",
    )
    return parser.parse_args()


def main() -> int:
    configure_console_streams()
    try:
        args = parse_args()
        if args.row_group_size < 1:
            raise DataBuildError(f"--row-group-size는 1 이상이어야 합니다 (입력값: {args.row_group_size}).")
        if args.csv_block_size_mb < 1:
            raise DataBuildError(f"--csv-block-size-mb는 1 이상이어야 합니다 (입력값: {args.csv_block_size_mb}).")

        config = BuildConfig(
            base_dir=args.data_dir.resolve(),
            compression=args.compression,
            row_group_size=args.row_group_size,
            csv_block_size_mb=args.csv_block_size_mb,
            force_extract=args.force_extract,
        )
        run_pipeline(config)
        return 0
    except DataBuildError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[ABORTED] 사용자에 의해 작업이 중단되었습니다. 임시 파일은 정리되었습니다.", file=sys.stderr)
        return 130
    except PermissionError as exc:
        print(
            "\n[ERROR] 파일 접근 권한이 거부되었습니다. 다른 프로그램에서 파일을 닫은 후 다시 시도하세요.\n"
            f"        상세 원인: {exc}",
            file=sys.stderr,
        )
        return 1
    except OSError as exc:
        print(
            "\n[ERROR] 디스크 입출력(I/O) 오류가 발생했습니다. 남은 디스크 용량과 경로를 확인하세요.\n"
            f"        상세 원인: {exc}",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:
        print(f"\n[ERROR] 예기치 않은 오류가 발생했습니다 ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())