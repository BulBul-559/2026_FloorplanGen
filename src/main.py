from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw
import yaml


SUPPORTED_INPUTS = {".glb", ".gltf", ".obj", ".ply", ".stl"}
DEFAULT_RESOLUTION = 0.0125
DEFAULT_STEP = 0.2
DEFAULT_BOTTOM_Z = 0.0
DEFAULT_BIN_SIZE = 0.05
MIN_SAMPLE_POINTS = 100_000
MAX_SAMPLE_POINTS = 1_000_000
DEFAULT_SAMPLE_DENSITY_SCALE = 1.6
DEFAULT_PREVIEW_TILE_SIZE = 360
FIXED_ORIGIN_XY = np.array([0.0, 0.0], dtype=np.float64)


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def create_timestamped_run_dir(base_output_dir: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base_output_dir / timestamp
    suffix = 1
    while run_dir.exists():
        run_dir = base_output_dir / f"{timestamp}_{suffix:02d}"
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def parse_args() -> argparse.Namespace:
    root = project_root()
    parser = argparse.ArgumentParser(
        description="Idea4: generate top-down cumulative projection stacks by sweeping down the vertical axis."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=root / "config" / "default.yaml",
        help="Path to YAML config.",
    )
    return parser.parse_args()


def load_config(config_path: Path) -> dict[str, object]:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    if not isinstance(data, dict):
        raise RuntimeError("Config root must be a mapping")
    return data


def get_section(config: dict[str, object], key: str) -> dict[str, object]:
    section = config.get(key, {})
    if not isinstance(section, dict):
        raise RuntimeError(f"Config section '{key}' must be a mapping")
    return section


def resolve_project_path(root: Path, value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    return (root / candidate).resolve()


def main() -> int:
    root = project_root()
    args = parse_args()
    config_path = args.config if args.config.is_absolute() else (root / args.config)
    config = load_config(config_path.resolve())

    pipeline_cfg = get_section(config, "pipeline")
    projection_cfg = get_section(config, "projection")
    preview_cfg = get_section(config, "preview")

    input_dir = resolve_project_path(root, str(pipeline_cfg.get("input_dir", "data")))
    output_base_dir = resolve_project_path(root, str(pipeline_cfg.get("output_dir", "results")))
    resolution = float(projection_cfg.get("resolution_m_per_pixel", DEFAULT_RESOLUTION))
    step = float(projection_cfg.get("step_m", DEFAULT_STEP))
    top_z_cfg = projection_cfg.get("top_z_m")
    manual_top_z = float(top_z_cfg) if top_z_cfg is not None else None
    bottom_z = float(projection_cfg.get("bottom_z_m", DEFAULT_BOTTOM_Z))
    sample_density_scale = float(projection_cfg.get("sample_density_scale", DEFAULT_SAMPLE_DENSITY_SCALE))
    preview_tile_size = int(preview_cfg.get("tile_size_px", DEFAULT_PREVIEW_TILE_SIZE))

    output_base_dir.mkdir(parents=True, exist_ok=True)
    run_output_dir = create_timestamped_run_dir(output_base_dir)
    preview_dir = run_output_dir / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    side_view_dir = run_output_dir / "side_view"
    side_view_dir.mkdir(parents=True, exist_ok=True)

    inputs = sorted(
        path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_INPUTS
    )
    if not inputs:
        raise SystemExit(f"No supported inputs found under {input_dir}")

    summary: list[dict[str, object]] = []
    for input_path in inputs:
        scene_output = run_output_dir / input_path.stem
        scene_output.mkdir(parents=True, exist_ok=True)
        record = process_scene(
            input_path=input_path,
            output_dir=scene_output,
            resolution=resolution,
            step=step,
            manual_top_z=manual_top_z,
            bottom_z=bottom_z,
            sample_density_scale=sample_density_scale,
            preview_output_path=preview_dir / f"{input_path.stem}.png",
            side_view_output_path=side_view_dir / f"{input_path.stem}.png",
            preview_tile_size=preview_tile_size,
        )
        summary.append(record)
        print(f"Processed {input_path.name} -> {scene_output}")

    summary_json = json.dumps(summary, ensure_ascii=False, indent=2)
    (run_output_dir / "summary.json").write_text(summary_json, encoding="utf-8")
    (run_output_dir / "_batch_summary.json").write_text(summary_json, encoding="utf-8")
    return 0


def process_scene(
    input_path: Path,
    output_dir: Path,
    resolution: float,
    step: float,
    manual_top_z: float | None,
    bottom_z: float,
    sample_density_scale: float,
    preview_output_path: Path,
    side_view_output_path: Path,
    preview_tile_size: int,
) -> dict[str, object]:
    mesh_path, conversion_meta = prepare_mesh_path(input_path, output_dir)
    mesh = load_as_mesh(mesh_path)

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    vertical_axis = int(np.argmin(np.ptp(vertices, axis=0)))
    reorder = [axis for axis in range(3) if axis != vertical_axis] + [vertical_axis]
    oriented_vertices = vertices[:, reorder]
    oriented_mesh = trimesh.Trimesh(vertices=oriented_vertices, faces=mesh.faces, process=False)

    sampled_points, sample_meta = sample_surface_points(oriented_mesh, resolution, sample_density_scale)
    all_points = np.vstack([oriented_vertices, sampled_points]).astype(np.float32, copy=False)

    effective_bottom, effective_top, hist_meta = detect_effective_height_range(
        z_values=all_points[:, 2],
        bin_size=min(DEFAULT_BIN_SIZE, max(0.02, step / 2.0)),
    )

    shifted_vertices = oriented_vertices.copy()
    shifted_vertices[:, 2] -= effective_bottom
    shifted_points = all_points.copy()
    shifted_points[:, 2] -= effective_bottom

    xy_min, xy_max, origin_clipping_warning = compute_projection_bounds(
        points_xy=shifted_vertices[:, :2],
        resolution=resolution,
        scene_name=input_path.name,
    )
    width = int(np.ceil((xy_max[0] - xy_min[0]) / resolution)) + 1
    height = int(np.ceil((xy_max[1] - xy_min[1]) / resolution)) + 1
    shape = (height, width)

    detected_top_z = max(0.0, float(effective_top - effective_bottom))
    scan_top = float(manual_top_z) if manual_top_z is not None else detected_top_z
    scan_top = max(scan_top, bottom_z)
    z_levels = build_z_levels(top_z=scan_top, bottom_z=bottom_z, step=step)

    side_view = render_side_projection(
        points=shifted_points,
        resolution=resolution,
        x_min=float(xy_min[0]),
        x_max=float(xy_max[0]),
        z_min=0.0,
        z_max=float(max(scan_top, float(shifted_points[:, 2].max()))),
    )
    side_view.save(side_view_output_path)

    pixel_min_z = build_pixel_min_height_map(
        points=shifted_points,
        origin_xy=xy_min,
        resolution=resolution,
        shape=shape,
        paint_radius_px=1,
    )
    valid_projection = np.isfinite(pixel_min_z)

    stack = np.zeros((len(z_levels), height, width), dtype=np.uint8)
    projection_stats: list[dict[str, object]] = []

    for index, level in enumerate(z_levels):
        mask = valid_projection & (pixel_min_z <= level)
        stack[index] = mask.astype(np.uint8)
        projection_stats.append(
            {
                "index": index,
                "z_level_m": float(level),
                "occupied_pixels": int(mask.sum()),
            }
        )

    rows, cols, z_vals = rasterize_points(
        points=shifted_points,
        origin_xy=xy_min,
        resolution=resolution,
        shape=shape,
    )
    soft_plain_images_by_index = render_soft_projection_stack(
        rows=rows,
        cols=cols,
        z_vals=z_vals,
        z_levels=z_levels,
        output_dir=output_dir,
        max_alpha=0.90,
        foreground_color=(40, 40, 40),
    )
    soft_plain_panels = [
        (f"z<={level:.2f}", soft_plain_images_by_index[index])
        for index, level in enumerate(z_levels)
    ]

    np.savez_compressed(
        output_dir / "stack.npz",
        stack=stack,
        z_levels_m=np.asarray(z_levels, dtype=np.float32),
        resolution_m_per_pixel=np.asarray([resolution], dtype=np.float32),
        origin_xy_m=np.asarray([float(xy_min[0]), float(xy_min[1])], dtype=np.float32),
        pixel_min_z_m=np.where(valid_projection, pixel_min_z, -1.0).astype(np.float32),
    )

    soft_plain_preview = build_contact_sheet(
        soft_plain_panels,
        title=f"scene: {input_path.name}",
        tile_size=preview_tile_size,
    )
    soft_plain_preview.save(preview_output_path)

    meta = {
        "approach": "idea4_height_sweep_projection",
        "source": str(input_path.resolve()),
        "prepared_mesh": str(mesh_path.resolve()),
        "resolution_m_per_pixel": resolution,
        "patch_size_px_for_1m": int(round(1.0 / resolution)),
        "vertical_axis_original": axis_name(vertical_axis),
        "grid_shape": [int(height), int(width)],
        "origin_xy_m": [float(xy_min[0]), float(xy_min[1])],
        "extent_xy_m": [float(xy_max[0] - xy_min[0]), float(xy_max[1] - xy_min[1])],
        "effective_ground_m_original_units": float(effective_bottom),
        "effective_top_m_original_units": float(effective_top),
        "detected_top_z_m": float(detected_top_z),
        "scan_top_z_m": float(scan_top),
        "scan_bottom_z_m": float(bottom_z),
        "step_m": float(step),
        "num_levels": len(z_levels),
        "z_levels_m": [float(level) for level in z_levels],
        "origin_clipping_warning": origin_clipping_warning,
        "height_histogram": hist_meta,
        "sampling": sample_meta,
        "conversion": conversion_meta,
        "projection_stats": projection_stats,
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "scene": input_path.stem,
        "source": str(input_path),
        "output_dir": str(output_dir),
        "num_levels": len(z_levels),
        "top_z_m": float(scan_top),
        "bottom_z_m": float(bottom_z),
        "step_m": float(step),
    }


def prepare_mesh_path(input_path: Path, _output_dir: Path) -> tuple[Path, dict[str, object]]:
    suffix = input_path.suffix.lower()
    return input_path, {"source_type": suffix.lstrip("."), "conversion": "none"}


def compute_projection_bounds(
    points_xy: np.ndarray,
    resolution: float,
    scene_name: str,
) -> tuple[np.ndarray, np.ndarray, bool]:
    data_xy_min = points_xy.min(axis=0)
    data_xy_max = points_xy.max(axis=0)
    xy_min = FIXED_ORIGIN_XY.copy()
    origin_clipping_warning = bool(np.any(data_xy_min < xy_min))

    if origin_clipping_warning:
        print(
            f"[warn] {scene_name}: fixed projection origin ({xy_min[0]:.3f}, {xy_min[1]:.3f}) is above "
            f"mesh min ({data_xy_min[0]:.3f}, {data_xy_min[1]:.3f}); lower/left area will be clipped."
        )

    # Keep the grid valid even for degenerate extents.
    xy_max = np.maximum(data_xy_max, xy_min + resolution)
    return xy_min, xy_max, origin_clipping_warning


def load_as_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="scene")
    if isinstance(loaded, trimesh.Scene):
        meshes = [geom for geom in loaded.geometry.values() if isinstance(geom, trimesh.Trimesh)]
        if not meshes:
            raise RuntimeError(f"No mesh geometry found in {path.name}.")
        mesh = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0].copy()
    else:
        mesh = loaded
    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(f"Could not convert {path.name} to a single mesh.")
    if len(mesh.vertices) == 0:
        raise RuntimeError(f"Mesh {path.name} is empty.")
    return mesh


def sample_surface_points(
    mesh: trimesh.Trimesh,
    resolution: float,
    density_scale: float,
) -> tuple[np.ndarray, dict[str, object]]:
    if density_scale <= 0:
        raise ValueError("sample_density_scale must be positive.")
    estimated = int(mesh.area / max(resolution * resolution, 1e-6) * 0.35 * density_scale)
    sample_count = int(np.clip(estimated, MIN_SAMPLE_POINTS, MAX_SAMPLE_POINTS))
    samples, _ = trimesh.sample.sample_surface(mesh, sample_count)
    return samples.astype(np.float32, copy=False), {
        "surface_area_m2": float(mesh.area),
        "density_scale": float(density_scale),
        "num_points": sample_count,
    }


def detect_effective_height_range(z_values: np.ndarray, bin_size: float) -> tuple[float, float, dict[str, object]]:
    z_min = float(z_values.min())
    z_max = float(z_values.max())
    if z_max <= z_min:
        return z_min, z_max, {
            "bin_size_m": float(bin_size),
            "count_threshold": 0,
            "effective_bin_count": 1,
        }

    edges = np.arange(z_min, z_max + bin_size, bin_size, dtype=np.float32)
    if edges.size < 2:
        edges = np.asarray([z_min, z_max], dtype=np.float32)
    hist, edges = np.histogram(z_values, bins=edges)
    count_threshold = max(24, int(math.ceil(hist.max() * 0.01)))
    valid_bins = np.flatnonzero(hist >= count_threshold)

    if valid_bins.size == 0:
        effective_bottom = float(np.quantile(z_values, 0.005))
        effective_top = float(np.quantile(z_values, 0.995))
        effective_bin_count = 0
    else:
        effective_bottom = float(edges[valid_bins[0]])
        effective_top = float(edges[valid_bins[-1] + 1])
        effective_bin_count = int(valid_bins.size)

    return effective_bottom, effective_top, {
        "bin_size_m": float(bin_size),
        "count_threshold": int(count_threshold),
        "effective_bin_count": effective_bin_count,
        "raw_min_z": z_min,
        "raw_max_z": z_max,
    }


def build_z_levels(top_z: float, bottom_z: float, step: float) -> list[float]:
    if step <= 0:
        raise ValueError("step must be positive.")
    if top_z < bottom_z:
        top_z = bottom_z

    levels: list[float] = []
    current = float(top_z)
    while current > bottom_z + 1e-9:
        levels.append(round(current, 6))
        current -= step
    if not levels or abs(levels[-1] - bottom_z) > 1e-6:
        levels.append(round(bottom_z, 6))
    return levels


def build_pixel_min_height_map(
    points: np.ndarray,
    origin_xy: np.ndarray,
    resolution: float,
    shape: tuple[int, int],
    paint_radius_px: int,
) -> np.ndarray:
    pixel_min_z = np.full(shape, np.inf, dtype=np.float32)
    cols = np.floor((points[:, 0] - origin_xy[0]) / resolution).astype(np.int32)
    rows = np.floor((points[:, 1] - origin_xy[1]) / resolution).astype(np.int32)
    z_values = points[:, 2].astype(np.float32, copy=False)

    for dy in range(-paint_radius_px, paint_radius_px + 1):
        for dx in range(-paint_radius_px, paint_radius_px + 1):
            rr = rows + dy
            cc = cols + dx
            valid = (
                (rr >= 0)
                & (rr < shape[0])
                & (cc >= 0)
                & (cc < shape[1])
            )
            if not np.any(valid):
                continue
            np.minimum.at(pixel_min_z, (rr[valid], cc[valid]), z_values[valid])
    return pixel_min_z


def rasterize_points(
    points: np.ndarray,
    origin_xy: np.ndarray,
    resolution: float,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cols = np.floor((points[:, 0] - origin_xy[0]) / resolution).astype(np.int32)
    rows = np.floor((points[:, 1] - origin_xy[1]) / resolution).astype(np.int32)
    valid = (
        (rows >= 0)
        & (rows < shape[0])
        & (cols >= 0)
        & (cols < shape[1])
    )
    return rows[valid], cols[valid], points[valid, 2].astype(np.float32, copy=False)


def render_soft_projection_stack(
    rows: np.ndarray,
    cols: np.ndarray,
    z_vals: np.ndarray,
    z_levels: list[float],
    output_dir: Path,
    max_alpha: float = 0.52,
    foreground_color: tuple[int, int, int] | None = None,
) -> dict[int, Image.Image]:
    if rows.size == 0:
        empty = render_density_projection(np.zeros((1, 1), dtype=np.float32), max_alpha=max_alpha, foreground_color=foreground_color)
        return {index: empty.copy() for index in range(len(z_levels))}

    order = np.argsort(z_vals, kind="mergesort")
    rows_sorted = rows[order]
    cols_sorted = cols[order]
    z_sorted = z_vals[order]
    height = int(rows.max()) + 1
    width = int(cols.max()) + 1
    density = np.zeros((height, width), dtype=np.float32)
    cursor = 0
    images_by_index: dict[int, Image.Image] = {}

    ascending_levels = sorted((float(level), index) for index, level in enumerate(z_levels))
    for level, original_index in ascending_levels:
        next_cursor = int(np.searchsorted(z_sorted, level, side="right"))
        if next_cursor > cursor:
            np.add.at(density, (rows_sorted[cursor:next_cursor], cols_sorted[cursor:next_cursor]), 1.0)
            cursor = next_cursor
        image = render_density_projection(density, max_alpha=max_alpha, foreground_color=foreground_color)
        image.save(output_dir / f"{original_index:03d}_z_{level:.2f}.png")
        images_by_index[original_index] = image
    return images_by_index


def render_side_projection(
    points: np.ndarray,
    resolution: float,
    x_min: float,
    x_max: float,
    z_min: float,
    z_max: float,
    max_alpha: float = 0.90,
    foreground_color: tuple[int, int, int] | None = None,
) -> Image.Image:
    if resolution <= 0:
        raise ValueError("resolution must be positive.")

    if x_max <= x_min:
        x_max = x_min + resolution
    if z_max <= z_min:
        z_max = z_min + resolution

    width = int(np.ceil((x_max - x_min) / resolution)) + 1
    height = int(np.ceil((z_max - z_min) / resolution)) + 1
    width = max(width, 1)
    height = max(height, 1)

    cols = np.floor((points[:, 0] - x_min) / resolution).astype(np.int32)
    rows = np.floor((points[:, 2] - z_min) / resolution).astype(np.int32)
    valid = (
        (rows >= 0)
        & (rows < height)
        & (cols >= 0)
        & (cols < width)
    )

    density = np.zeros((height, width), dtype=np.float32)
    if np.any(valid):
        np.add.at(density, (rows[valid], cols[valid]), 1.0)

    return render_density_projection(
        density=density,
        max_alpha=max_alpha,
        foreground_color=foreground_color if foreground_color is not None else (40, 40, 40),
    )


def render_density_projection(density: np.ndarray, max_alpha: float = 0.52, foreground_color: tuple[int, int, int] | None = None) -> Image.Image:
    fill_blur = density.astype(np.float32, copy=False)
    positive = fill_blur[fill_blur > 0]
    background = np.full(fill_blur.shape + (3,), 255, dtype=np.uint8)
    if positive.size == 0:
        return Image.fromarray(np.flipud(background), mode="RGB")

    upper = float(np.quantile(positive, 0.992))
    upper = max(upper, float(positive.max()), 1.0)
    normalized = np.clip(np.log1p(fill_blur) / math.log1p(upper), 0.0, 1.0)

    fg = foreground_color if foreground_color is not None else (150, 150, 150)
    foreground = np.array(fg, dtype=np.float32)
    background_f = background.astype(np.float32)
    fill_alpha = np.power(normalized, 1.05) * max_alpha
    canvas = background_f * (1.0 - fill_alpha[..., None]) + foreground * fill_alpha[..., None]
    return Image.fromarray(np.flipud(canvas.astype(np.uint8)), mode="RGB")


def build_contact_sheet(
    panels: list[tuple[str, Image.Image]],
    title: str | None = None,
    tile_size: int = 260,
) -> Image.Image:
    if not panels:
        return Image.new("RGB", (256, 256), (255, 255, 255))

    if tile_size <= 0:
        raise ValueError("preview tile size must be positive.")

    thumb_w = max(160, int(tile_size))
    thumb_h = max(160, int(tile_size))
    label_h = 24
    title_h = 32 if title else 0
    cols = 4
    rows = (len(panels) + cols - 1) // cols
    sheet = Image.new(
        "RGB",
        (cols * thumb_w, title_h + rows * (thumb_h + label_h)),
        (248, 248, 248),
    )
    draw = ImageDraw.Draw(sheet)

    if title:
        draw.text((10, 8), title, fill=(20, 20, 20))

    for index, (name, image) in enumerate(panels):
        col = index % cols
        row = index // cols
        x = col * thumb_w
        y = title_h + row * (thumb_h + label_h)

        thumb = image.copy()
        thumb.thumbnail((thumb_w - 10, thumb_h - 10))
        offset_x = x + (thumb_w - thumb.width) // 2
        offset_y = y + 4 + (thumb_h - thumb.height) // 2
        sheet.paste(thumb, (offset_x, offset_y))
        draw.rectangle([x, y, x + thumb_w - 1, y + thumb_h - 1], outline=(180, 180, 180), width=1)
        draw.text((x + 8, y + thumb_h + 4), name, fill=(20, 20, 20))

    return sheet


def axis_name(index: int) -> str:
    return "xyz"[index]


if __name__ == "__main__":
    raise SystemExit(main())
