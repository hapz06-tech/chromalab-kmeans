"""RGB color quantization and indexed PNG compression using K-means."""

from dataclasses import dataclass
from io import BytesIO
from math import inf, log10
from threading import Lock
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin
from threadpoolctl import threadpool_limits


EXPERIMENT_K = (8, 16, 32, 64)
SEED = 42
MAX_SAMPLE = 24_000
MAX_PIXELS = 4096 * 2160
MAX_SIDE = 4096
MAX_FILE_BYTES = 25 * 1024 * 1024
ASSIGNMENT_BATCH = 65_536
FORMATS = {"PNG", "JPEG", "WEBP", "BMP", "AVIF"}
MEASUREMENT_COLUMNS = (
    "filename", "width", "height", "k", "effective_colors", "mse", "psnr_db",
    "original_bytes", "png_bytes", "compression_ratio", "processing_ms", "repetitions",
)

# threadpool_limits changes native thread pools for the entire Python process.
_COMPRESSION_LOCK = Lock()


@dataclass(frozen=True)
class SourceImage:
    rgb: np.ndarray
    original_bytes: int

    @property
    def width(self) -> int:
        return self.rgb.shape[1]

    @property
    def height(self) -> int:
        return self.rgb.shape[0]


@dataclass(frozen=True)
class CompressionResult:
    k: int
    palette: np.ndarray
    png: bytes
    mse: float
    psnr_db: float
    compression_ratio: float
    processing_ms: float


def load_image(payload: bytes) -> SourceImage:
    """Decode an image as RGB, with EXIF orientation and a white matte."""
    if len(payload) > MAX_FILE_BYTES:
        raise ValueError("Ảnh vượt quá giới hạn 25 MiB.")
    try:
        with Image.open(BytesIO(payload)) as image:
            if image.format not in FORMATS:
                raise ValueError("Định dạng được hỗ trợ gồm PNG, JPEG, WebP, BMP và AVIF.")
            if image.width * image.height > MAX_PIXELS or max(image.size) > MAX_SIDE:
                raise ValueError("Ảnh cần có tối đa 8.847.360 pixel và mỗi cạnh tối đa 4.096 pixel.")
            oriented = ImageOps.exif_transpose(image)
            rgba = oriented.convert("RGBA")
            white = Image.new("RGBA", rgba.size, "white")
            rgb = np.array(Image.alpha_composite(white, rgba).convert("RGB"))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("Không đọc được tệp ảnh.") from error
    return SourceImage(rgb, len(payload))


def _learn_palette(pixels: np.ndarray, k: int) -> np.ndarray:
    if len(pixels) > MAX_SAMPLE:
        generator = np.random.default_rng(SEED)
        indices = generator.choice(len(pixels), MAX_SAMPLE, replace=False)
        pixels = pixels[indices]

    colors, counts = np.unique(pixels, axis=0, return_counts=True)
    if len(colors) <= k:
        return colors

    model = KMeans(
        n_clusters=k, init="k-means++", n_init=3, max_iter=60, tol=1e-4,
        algorithm="lloyd", random_state=SEED,
    )
    model.fit(colors.astype(np.float32), sample_weight=counts.astype(np.float32))
    return np.unique(np.rint(model.cluster_centers_).clip(0, 255).astype(np.uint8), axis=0)


def _assign_pixels(pixels: np.ndarray, palette: np.ndarray) -> tuple[np.ndarray, float]:
    indices = np.empty(len(pixels), dtype=np.uint8)
    candidates = palette.astype(np.float32)
    squared_error = 0
    for start in range(0, len(pixels), ASSIGNMENT_BATCH):
        stop = start + ASSIGNMENT_BATCH
        batch = pixels[start:stop]
        nearest = pairwise_distances_argmin(batch.astype(np.float32), candidates)
        indices[start:stop] = nearest
        difference = batch.astype(np.int32) - palette[nearest]
        squared_error += int(np.sum(difference ** 2, dtype=np.int64))
    return indices, squared_error / pixels.size


def _indexed_png(source: SourceImage, indices: np.ndarray, palette: np.ndarray) -> bytes:
    count = len(palette)
    bits = 1 if count <= 2 else 2 if count <= 4 else 4 if count <= 16 else 8
    image = Image.frombytes("P", (source.width, source.height), indices.tobytes())
    image.putpalette(palette.tobytes())
    with BytesIO() as buffer:
        image.save(buffer, format="PNG", bits=bits, compress_level=6)
        return buffer.getvalue()


def compress_image(source: SourceImage, k: int) -> CompressionResult:
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or not 2 <= k <= 256:
        raise ValueError("K phải là số nguyên trong khoảng 2 đến 256.")

    pixels = source.rgb.reshape(-1, 3)
    with _COMPRESSION_LOCK, threadpool_limits(limits=1):
        start = perf_counter()
        palette = _learn_palette(pixels, k)
        indices, mse = _assign_pixels(pixels, palette)
        used = np.bincount(indices, minlength=len(palette)) > 0
        if not used.all():
            remap = (np.cumsum(used) - 1).astype(np.uint8)
            indices = remap[indices]
            palette = palette[used]
        png = _indexed_png(source, indices, palette)
        processing_ms = (perf_counter() - start) * 1000

    psnr_db = inf if mse == 0 else 10 * log10(255**2 / mse)
    return CompressionResult(k, palette, png, mse, psnr_db, source.original_bytes / len(png), processing_ms)


def measurement(
    filename: str, source: SourceImage, result: CompressionResult, repetitions: int = 1
) -> dict[str, int | float | str]:
    return {
        "filename": filename,
        "width": source.width,
        "height": source.height,
        "k": result.k,
        "effective_colors": len(result.palette),
        "mse": result.mse,
        "psnr_db": result.psnr_db,
        "original_bytes": source.original_bytes,
        "png_bytes": len(result.png),
        "compression_ratio": result.compression_ratio,
        "processing_ms": result.processing_ms,
        "repetitions": repetitions,
    }
