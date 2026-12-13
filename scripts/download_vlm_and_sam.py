"""Download official checkpoints for SAM 2.1 (Segment Anything 2.1).

- SAM 2.1 weights are placed in `weights/sam2/` (mặc định tải `sam2.1_l.pt` ~428 MB).
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MIN_FREE_GIB = 2

# Official Checkpoint Sources (Ultralytics v8.3.0 & Meta)
SAM_URLS = {
    "sam2.1_l": "https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2.1_l.pt",
    "sam2.1_b": "https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2.1_b.pt",
    "sam2.1_t": "https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2.1_t.pt",
    "sam2_b": "https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2_b.pt",
    "sam2_t": "https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2_t.pt",
    # Meta official research checkpoints
    "meta_sam2.1_base_plus": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt",
    "meta_sam2.1_tiny": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt",
}


def configure_console() -> None:
    """Ensure utf-8 console output for Windows/Linux."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tải tự động checkpoint chính thức cho SAM 2.1 (mặc định: sam2.1_l.pt ~428 MB)."
    )
    parser.add_argument(
        "--sam-variant",
        choices=["default", "large-only", "base-only", "tiny-only", "all-ultralytics", "meta-official", "skip"],
        default="default",
        help="Lựa chọn biến thể SAM 2.1 cần tải (default: sam2.1_l.pt ~428 MB).",
    )
    parser.add_argument(
        "--sam-dir",
        type=Path,
        default=ROOT / "weights" / "sam2",
        help="Thư mục đích lưu trọng số SAM 2.1 (mặc định: weights/sam2/).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ in kế hoạch tải và kiểm tra dung lượng ổ đĩa, không tải file.",
    )
    parser.add_argument(
        "--force-low-disk",
        action="store_true",
        help=f"Bỏ qua cảnh báo dung lượng đĩa trống dưới {MIN_FREE_GIB} GiB.",
    )
    return parser.parse_args()


def download_file_with_progress(url: str, dest_path: Path) -> None:
    """Download a file with streaming progress display."""
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        print(f"  [ĐÃ CÓ] {dest_path.name} ({dest_path.stat().st_size / 1024**2:.1f} MB), bỏ qua.")
        return

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")

    print(f"  [ĐANG TẢI] {url} -> {dest_path.name}")
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (YoFaSoShop-VTON Downloader)"},
        )
        with urllib.request.urlopen(req, timeout=60) as response, open(temp_path, "wb") as out_file:
            total_size = int(response.info().get("Content-Length", 0))
            downloaded = 0
            chunk_size = 1024 * 1024  # 1MB chunk

            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                out_file.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    percent = downloaded / total_size * 100
                    mb_down = downloaded / 1024**2
                    mb_total = total_size / 1024**2
                    sys.stdout.write(f"\r    Tiến trình: {percent:5.1f}% ({mb_down:6.1f} / {mb_total:6.1f} MB)")
                    sys.stdout.flush()
                else:
                    sys.stdout.write(f"\r    Đã tải: {downloaded / 1024**2:6.1f} MB")
                    sys.stdout.flush()
            sys.stdout.write("\n")

        temp_path.replace(dest_path)
        print(f"  [HOÀN THÀNH] Đã lưu vào {dest_path}")
    except Exception as exc:
        if temp_path.is_file():
            temp_path.unlink()
        raise RuntimeError(f"Lỗi khi tải {url}: {exc}") from exc


def main() -> int:
    configure_console()
    args = parse_args()

    sam_dir = args.sam_dir.expanduser().resolve()

    print("=" * 76)
    print("YoFaSoShop_AIService · Trình tải tự động SAM 2.1 Large")
    print(f"SAM 2.1 Target: {sam_dir}")
    print("=" * 76)

    # 1. Kiểm tra dung lượng đĩa
    free_gib = shutil.disk_usage(ROOT).free / 1024**3
    print(f"Dung lượng đĩa trống khả dụng: {free_gib:.1f} GiB (Yêu cầu tối thiểu: {MIN_FREE_GIB} GiB)")
    if free_gib < MIN_FREE_GIB and not args.force_low_disk and not args.dry_run:
        print(
            f"[LỖI] Ổ đĩa chỉ còn {free_gib:.1f} GiB trống. Thêm --force-low-disk để bỏ qua.",
            file=sys.stderr,
        )
        return 2

    # 2. Xác định danh sách file SAM 2.1 cần tải
    sam_targets: list[tuple[str, Path]] = []
    if args.sam_variant in ("default", "large-only"):
        sam_targets = [(SAM_URLS["sam2.1_l"], sam_dir / "sam2.1_l.pt")]
    elif args.sam_variant == "base-only":
        sam_targets = [(SAM_URLS["sam2.1_b"], sam_dir / "sam2.1_b.pt")]
    elif args.sam_variant == "tiny-only":
        sam_targets = [(SAM_URLS["sam2.1_t"], sam_dir / "sam2.1_t.pt")]
    elif args.sam_variant == "all-ultralytics":
        sam_targets = [
            (SAM_URLS["sam2.1_l"], sam_dir / "sam2.1_l.pt"),
            (SAM_URLS["sam2.1_b"], sam_dir / "sam2.1_b.pt"),
            (SAM_URLS["sam2.1_t"], sam_dir / "sam2.1_t.pt"),
        ]
    elif args.sam_variant == "meta-official":
        sam_targets = [
            (SAM_URLS["meta_sam2.1_base_plus"], sam_dir / "sam2.1_hiera_base_plus.pt"),
            (SAM_URLS["meta_sam2.1_tiny"], sam_dir / "sam2.1_hiera_tiny.pt"),
        ]

    # In kế hoạch
    print("\n[KẾ HOẠCH TẢI]:")
    if sam_targets:
        print("  1. SAM 2.1 Checkpoints:")
        for url, p in sam_targets:
            print(f"     - {p.name} từ {url}")
    else:
        print("  1. SAM 2.1: Bỏ qua (skip).")

    if args.dry_run:
        print("\n[DRY-RUN] Kiểm tra thành công. Không có file nào được tải xuống.")
        return 0

    # Thực thi tải SAM 2.1
    if sam_targets:
        print("\n===> BẮT ĐẦU TẢI SAM 2.1 CHECKPOINTS...")
        for url, dest in sam_targets:
            download_file_with_progress(url, dest)

    print("\n" + "=" * 76)
    print("HOÀN TẤT TẢI SAM 2.1!")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    sys.exit(main())
