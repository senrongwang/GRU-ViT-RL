"""Generate a lightweight synthetic GeoTIFF dataset for raw-data-free smoke testing.

Creates all 8 expected EPSG:3857 GeoTIFFs matching the Stage-1 schema so users and
reviewers without access to the full ~1.9 GB raster archive can immediately test
`scripts/train.py`, `scripts/evaluate.py`, and `scripts/predict.py`.

Usage:
    python scripts/generate_synthetic_demo.py
    python scripts/train.py --config configs/demo_synthetic.yaml
    python scripts/evaluate.py --config configs/demo_synthetic.yaml --splits val test --daily-r2
    python scripts/predict.py --config configs/demo_synthetic.yaml --splits val test
"""

from __future__ import annotations

import argparse
import datetime
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _write_tif(
    path: Path,
    array: np.ndarray,
    transform,
    crs: str,
    dtype: str,
    band_descriptions: list[str] | None = None,
) -> None:
    arr = array[np.newaxis, ...] if array.ndim == 2 else array
    bands, height, width = arr.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=bands,
        dtype=dtype,
        crs=crs,
        transform=transform,
        compress="lzw",
    ) as dst:
        dst.write(arr.astype(dtype))
        if band_descriptions is not None:
            for idx, desc in enumerate(band_descriptions, start=1):
                dst.set_band_description(idx, desc)


def generate_synthetic_dataset(
    output_dir: Path,
    timesteps: int = 36,
    height: int = 40,
    width: int = 48,
    start_date: str = "2017-01-01",
    seed: int = 42,
) -> None:
    rng = np.random.default_rng(seed)
    crs = "EPSG:3857"
    pixel_size = 9000.0
    origin_x, origin_y = 11223000.0, 5139000.0
    transform = from_origin(origin_x, origin_y, pixel_size, pixel_size)

    cols, rows = np.meshgrid(np.arange(width), np.arange(height))
    xs = origin_x + (cols + 0.5) * pixel_size
    ys = origin_y - (rows + 0.5) * pixel_size
    transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(xs, ys)
    lon = lon.astype(np.float32)
    lat = lat.astype(np.float32)

    base = datetime.date.fromisoformat(start_date)
    dates = [(base + datetime.timedelta(days=t)).strftime("%Y%m%d") for t in range(timesteps)]
    t_axis = np.arange(timesteps, dtype=np.float32)[:, None, None]
    seasonal = np.sin(2.0 * np.pi * t_axis / max(timesteps, 1))

    # Static terrain & landcover
    yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    dem = (800.0 + 1800.0 * (1.0 - yy) + 300.0 * xx + rng.normal(0.0, 40.0, (height, width))).astype(np.float32)
    slope = np.clip(np.abs(rng.normal(1.2, 0.8, (height, width))), 0.0, 15.0).astype(np.float32)
    aspect = rng.uniform(0.0, 359.0, (height, width)).astype(np.float32)
    dsa = np.stack([dem, slope, aspect], axis=0)

    lc_classes = np.array([20, 30, 40, 50, 60, 111], dtype=np.uint8)
    landcover = rng.choice(lc_classes, size=(1, height, width)).astype(np.uint8)

    # Dynamic covariates
    pet = np.clip(4.0 + 2.0 * seasonal + 0.5 * yy[None, :, :] + rng.normal(0.0, 0.4, (timesteps, height, width)), 0.3, 11.0).astype(np.float32)
    ndvi = np.clip(0.25 + 0.20 * seasonal + 0.10 * (1.0 - yy[None, :, :]) + rng.normal(0.0, 0.04, (timesteps, height, width)), -0.1, 0.9).astype(np.float32)
    precip = np.clip(rng.gamma(shape=0.6, scale=3.0, size=(timesteps, height, width)) * (1.0 + 0.4 * seasonal), 0.0, 80.0).astype(np.float32)

    # Synthetic soil moisture target driven by covariates + mild noise
    sm = (
        0.14
        + 0.015 * np.tanh(precip / 5.0)
        + 0.08 * ndvi
        - 0.012 * pet
        + 0.03 * yy[None, :, :]
        + rng.normal(0.0, 0.01, (timesteps, height, width))
    )
    sm = np.clip(sm, 0.03, 0.55).astype(np.float32)

    # Inject small realistic NaN fractions to exercise missing-value handling & masked loss
    pet[rng.random(pet.shape) < 0.05] = np.nan
    ndvi[rng.random(ndvi.shape) < 0.02] = np.nan
    sm[rng.random(sm.shape) < 0.01] = np.nan

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_tif(output_dir / "PET_1723_9km.tif", pet, transform, crs, "float32", [f"{d}_PET" for d in dates])
    _write_tif(output_dir / "NDVI_1723_9km.tif", ndvi, transform, crs, "float32", [f"{d}_NDVI" for d in dates])
    _write_tif(output_dir / "CHIRPS_Precip_1723_9km.tif", precip, transform, crs, "float32", [f"{d}_precipitation" for d in dates])
    _write_tif(output_dir / "SMAP_SM_1723_9km.tif", sm, transform, crs, "float32", [f"{d}_sm_surface" for d in dates])
    _write_tif(output_dir / "Landcover_2019_9km.tif", landcover, transform, crs, "uint8", ["discrete_classification"])
    _write_tif(output_dir / "DEM_Slope_Aspect_9km.tif", dsa, transform, crs, "float32", ["DEM", "Slope", "Aspect"])
    _write_tif(output_dir / "lon.tif", lon, transform, crs, "float32", ["longitude"])
    _write_tif(output_dir / "lat.tif", lat, transform, crs, "float32", ["latitude"])

    print(
        f"Generated 8 synthetic GeoTIFFs in {output_dir} "
        f"(shape=({timesteps}, {height}, {width}), CRS={crs}, pixel_size={pixel_size} m)."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic GeoTIFF demo data for smoke-testing Stage-1.")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "data" / "synthetic_demo"))
    parser.add_argument("--timesteps", type=int, default=36)
    parser.add_argument("--height", type=int, default=40)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--start-date", type=str, default="2017-01-01")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    generate_synthetic_dataset(
        output_dir=out_dir,
        timesteps=args.timesteps,
        height=args.height,
        width=args.width,
        start_date=args.start_date,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
