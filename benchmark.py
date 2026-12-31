"""Run reproducible K-means color quantization experiments from the command line."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from statistics import median

from color_quantization import EXPERIMENT_K, MEASUREMENT_COLUMNS, compress_image, load_image, measurement


ASSETS = Path(__file__).resolve().parent / "assets"
DEFAULT_IMAGES = (
    ASSETS / "ho-mua-thu.png", ASSETS / "mang-mau.png", ASSETS / "ho-mua-thu-q75.jpg",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="*", help="Tệp ảnh. Mặc định dùng ba tệp trong assets.")
    parser.add_argument("--repeats", type=int, default=3, help="Số lần đo mỗi trường hợp (mặc định 3).")
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmark.csv"), help="Đường dẫn CSV.")
    parser.add_argument("--save-png", type=Path, metavar="FOLDER", help="Lưu ảnh đã nén vào thư mục này.")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats phải lớn hơn 0")

    rows = []
    if args.save_png:
        args.save_png.mkdir(parents=True, exist_ok=True)
    for path in args.images or DEFAULT_IMAGES:
        try:
            source = load_image(path.read_bytes())
        except (OSError, ValueError) as error:
            parser.exit(1, f"{path}: {error}\n")
        for k in EXPERIMENT_K:
            runs = [compress_image(source, k) for _ in range(args.repeats)]
            result = replace(runs[0], processing_ms=median(run.processing_ms for run in runs))
            rows.append(measurement(path.name, source, result, args.repeats))
            if args.save_png:
                (args.save_png / f"{path.name}-k{k}.png").write_bytes(result.png)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=MEASUREMENT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Đã ghi {len(rows)} phép so sánh vào {args.output}")


if __name__ == "__main__":
    main()

