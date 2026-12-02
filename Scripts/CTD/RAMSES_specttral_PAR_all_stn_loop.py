"""Process raw RAMSES spectra and generate station-specific tables and plots."""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from scipy.integrate import trapezoid


REPO_ROOT = Path(__file__).resolve().parents[2]
RAMSES_DIR = REPO_ROOT / "Data" / "RAMSES"
STATIONS = (2, 3)

AREA_COLUMNS = {
    "full_spectrum": None,
    "PAR_400_700": (400.0, 700.0),
    "UV_300_400": (300.0, 400.0),
    "blue_400_500": (400.0, 500.0),
    "green_500_600": (500.0, 600.0),
    "red_600_700": (600.0, 700.0),
    "chl_a_blue_435_445": (435.0, 445.0),
    "chl_a_red_665_680": (665.0, 680.0),
}

# Chlorophyll-named bands are spectral comparisons, not chlorophyll concentration.
FILENAME_PATTERN = re.compile(r"^Stn_(\d+)_(.+)_([A-Za-z])\.dat$", re.IGNORECASE)


def parse_ramses(file_path: Path) -> pd.DataFrame:
    """Return calibrated wavelength/intensity rows and metadata from a .dat file."""
    lines = file_path.read_text(encoding="utf-8-sig").splitlines()
    spectra = []
    starts = [index for index, line in enumerate(lines) if line.strip() == "[Spectrum]"]

    for start in starts:
        end = next(
            (
                index
                for index in range(start + 1, len(lines))
                if lines[index].strip() == "[END] of Spectrum"
            ),
            None,
        )
        if end is None:
            raise ValueError(f"Incomplete Spectrum record in {file_path}")

        block = lines[start:end]
        metadata = {}
        for line in block:
            if "=" in line:
                key, value = line.split("=", 1)
                metadata[key.strip()] = value.strip()

        if metadata.get("IDDataTypeSub1", "").upper() != "CALIBRATED":
            continue

        try:
            data_start = block.index("[DATA]") + 1
            data_end = block.index("[END] of [DATA]")
        except ValueError as error:
            raise ValueError(f"Missing calibrated data section in {file_path}") from error

        rows = []
        for line in block[data_start:data_end]:
            values = line.split()
            if len(values) < 2:
                continue
            try:
                wavelength = float(values[0])
                intensity = float(values[1])
            except ValueError as error:
                raise ValueError(f"Invalid spectral data row in {file_path}: {line}") from error
            rows.append((wavelength, intensity))

        if not rows:
            raise ValueError(f"Empty calibrated data section in {file_path}")

        spectrum = pd.DataFrame(rows, columns=["wavelength", "Intensity"])
        spectrum["DateTime"] = metadata.get("DateTime")
        spectrum["Pressure"] = metadata.get("Pressure")
        spectra.append(spectrum)

    if not spectra:
        raise ValueError(f"No calibrated Spectrum records found in {file_path}")

    result = pd.concat(spectra, ignore_index=True)
    result["Filename"] = file_path.name
    return result.drop_duplicates(subset="wavelength", keep="first")


def depth_sort_key(depth_group: str) -> tuple:
    """Put air and surface first, followed by measured depths in ascending order."""
    label = depth_group.lower()
    if label.startswith("air"):
        return (0, 0.0, label)
    if label == "surface":
        return (1, 0.0, label)
    match = re.search(r"(\d+(?:\.\d+)?)\s*m$", label)
    if match:
        return (2, float(match.group(1)), label)
    return (3, 0.0, label)


def format_depth_label(depth_group: str) -> str:
    """Return a readable depth label for plot titles, legends, and axes."""
    label = depth_group.strip()
    match = re.fullmatch(r"(.+?)[_-](\d+(?:\.\d+)?)m", label, re.IGNORECASE)
    if match:
        name, depth = match.groups()
        return f"{name.replace('_', ' ').replace('-', ' ').title()} ({depth} m)"
    return label.replace("_", " ").replace("-", " ").title()


def load_station(station: int) -> tuple[pd.DataFrame, list[Path]]:
    """Parse raw .dat files and derive station/depth/replicate fields."""
    data_dir = RAMSES_DIR / f"Stn_{station}"
    files = sorted(
        path for path in data_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".dat"
    )
    if not files:
        raise FileNotFoundError(f"No raw .dat files found in {data_dir}")

    frames = []
    for file_path in files:
        match = FILENAME_PATTERN.match(file_path.name)
        if match is None:
            raise ValueError(f"Unexpected RAMSES filename: {file_path.name}")
        file_station, depth_group, replicate = match.groups()
        if int(file_station) != station:
            raise ValueError(f"{file_path.name} is in the wrong station folder")
        if depth_group.lower() == "air":
            depth_group = "air-0m"

        frame = parse_ramses(file_path)
        frame["Stn"] = str(station)
        frame["depth_group"] = depth_group
        frame["replicate"] = replicate
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    data["wavelength"] = pd.to_numeric(data["wavelength"], errors="raise")
    data["Intensity"] = pd.to_numeric(data["Intensity"], errors="coerce")
    data["Pressure"] = pd.to_numeric(data["Pressure"], errors="coerce")
    data = data[
        np.isfinite(data["wavelength"])
        & np.isfinite(data["Intensity"])
        & (data["wavelength"] > 0)
        & (data["Intensity"] > 0)
    ].copy()
    if data.empty:
        raise ValueError(f"No positive calibrated observations found for station {station}")

    return data, files


def integrate_band(spectrum: pd.DataFrame, bounds: tuple[float, float]) -> float:
    """Integrate a wavelength band, interpolating its endpoints when covered."""
    ordered = spectrum.sort_values("wavelength")
    wavelengths = ordered["wavelength"].to_numpy(dtype=float)
    intensities = ordered["Intensity"].to_numpy(dtype=float)
    lower, upper = bounds
    if wavelengths[0] > lower or wavelengths[-1] < upper:
        return float("nan")

    inside = (wavelengths > lower) & (wavelengths < upper)
    band_wavelengths = np.concatenate(([lower], wavelengths[inside], [upper]))
    band_intensities = np.interp(band_wavelengths, wavelengths, intensities)
    return float(trapezoid(band_intensities, band_wavelengths))


def calculate_areas(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate full-spectrum, PAR, colour-band, and chlorophyll-band areas."""
    results = []
    for filename, spectrum in data.groupby("Filename", sort=True):
        spectrum = spectrum.sort_values("wavelength")
        wavelengths = spectrum["wavelength"].to_numpy(dtype=float)
        intensities = spectrum["Intensity"].to_numpy(dtype=float)
        row = spectrum.iloc[0]
        areas = {
            "Filename": filename,
            "Stn": row["Stn"],
            "depth_group": row["depth_group"],
            "replicate": row["replicate"],
            "full_spectrum": float(trapezoid(intensities, wavelengths)),
        }
        for name, bounds in AREA_COLUMNS.items():
            if bounds is not None:
                areas[name] = integrate_band(spectrum, bounds)
        results.append(areas)
    return pd.DataFrame(results)


def summarize_areas(areas: pd.DataFrame) -> pd.DataFrame:
    """Summarize integrated areas by depth group with mean, SD, and sample count."""
    summary = areas.groupby("depth_group", sort=False)[list(AREA_COLUMNS)].agg(
        ["mean", "std", "count"]
    )
    summary.columns = [f"{area}_{stat}" for area, stat in summary.columns]
    return summary.reset_index()


def save_wavelength_region_plots(
    data: pd.DataFrame, station: int, plots_dir: Path
) -> None:
    """Save a wavelength-colored spectrum plot for each depth group."""
    depth_groups = sorted(data["depth_group"].unique(), key=depth_sort_key)
    wavelength_min = float(data["wavelength"].min())
    wavelength_max = float(data["wavelength"].max())
    cmap = plt.colormaps["turbo"]
    norm = mcolors.Normalize(vmin=wavelength_min, vmax=wavelength_max)
    region_colors = {
        "UV": "#9b8ac4",
        "Blue": "#7aa6d8",
        "Green": "#8fbc8f",
        "Red": "#e78b83",
        "IR": "#b59a7a",
    }

    for depth in depth_groups:
        group = data[data["depth_group"] == depth]
        spectrum = (
            group.assign(wavelength_bin=group["wavelength"].round())
            .groupby("wavelength_bin", as_index=False)["Intensity"]
            .mean()
            .sort_values("wavelength_bin")
        )
        x = spectrum["wavelength_bin"].to_numpy(dtype=float)
        y = spectrum["Intensity"].to_numpy(dtype=float)
        if len(x) < 2:
            raise ValueError(f"Not enough wavelength values to plot depth group {depth!r}")

        points = np.column_stack((x, y)).reshape(-1, 1, 2)
        segments = np.concatenate((points[:-1], points[1:]), axis=1)
        segment_wavelengths = (x[:-1] + x[1:]) / 2

        fig, ax = plt.subplots(figsize=(11, 6))
        line = LineCollection(segments, cmap=cmap, norm=norm, linewidth=1.8, zorder=3)
        line.set_array(segment_wavelengths)
        ax.add_collection(line)

        x_min = float(x.min())
        x_max = float(x.max())
        regions = [
            ("UV", x_min, min(400, x_max)),
            ("Blue", max(400, x_min), min(500, x_max)),
            ("Green", max(500, x_min), min(600, x_max)),
            ("Red", max(600, x_min), min(700, x_max)),
            ("IR", max(700, x_min), x_max),
        ]
        for label, start, end in regions:
            if end <= start:
                continue
            ax.axvspan(start, end, color=region_colors[label], alpha=0.16, zorder=0)
            if end - start >= 18:
                ax.text(
                    (start + end) / 2,
                    0.97,
                    label,
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    fontsize=9,
                    fontweight="bold",
                )

        if x_min < 700 and x_max > 400:
            par_start = max(400, x_min)
            par_end = min(700, x_max)
            ax.plot(
                [par_start, par_end],
                [1.07, 1.07],
                transform=ax.get_xaxis_transform(),
                color="black",
                linewidth=1,
                clip_on=False,
            )
            ax.text(
                (par_start + par_end) / 2,
                1.08,
                "PAR (400-700 nm)",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=8,
            )

        for boundary in (400, 500, 600, 700):
            if x_min < boundary < x_max:
                ax.axvline(boundary, color="gray", linestyle=":", linewidth=0.8, zorder=1)

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Mean intensity")
        ax.grid(axis="y", alpha=0.25)
        colorbar = fig.colorbar(line, ax=ax, pad=0.02)
        colorbar.set_label("Wavelength (nm)")
        fig.suptitle(
            f"Station {station} mean spectrum — {format_depth_label(depth)}",
            y=0.98,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.85))

        safe_depth = "".join(
            character if character.isalnum() else "_" for character in str(depth)
        ).strip("_")
        fig.savefig(
            plots_dir
            / f"stn_{station}_spectrum_{safe_depth}_wavelength_regions.png",
            dpi=300,
        )
        plt.close(fig)


def save_spectrum_plots(data: pd.DataFrame, station: int, plots_dir: Path) -> None:
    """Save mean spectra, depth overlays, and one panel for every input file."""
    prefix = f"stn_{station}"
    depth_groups = sorted(data["depth_group"].unique(), key=depth_sort_key)
    mean_by_bin = (
        data.assign(wavelength_bin=data["wavelength"].round())
        .groupby(["depth_group", "wavelength_bin"], as_index=False)["Intensity"]
        .mean()
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    for depth in depth_groups:
        group = mean_by_bin[mean_by_bin["depth_group"] == depth]
        ax.plot(
            group["wavelength_bin"],
            group["Intensity"],
            label=format_depth_label(depth),
        )
    ax.set(xlabel="Wavelength (nm)", ylabel="Mean intensity",
           title=f"Station {station}: mean spectrum by depth")
    ax.legend(title="Depth group")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / f"{prefix}_mean_spectrum.png", dpi=300)
    plt.close(fig)

    mean_by_wavelength = (
        data.groupby(["depth_group", "wavelength"], as_index=False)["Intensity"].mean()
    )
    fig, ax = plt.subplots(figsize=(9, 6))
    for depth in depth_groups:
        group = mean_by_wavelength[mean_by_wavelength["depth_group"] == depth]
        ax.plot(
            group["wavelength"],
            group["Intensity"],
            label=format_depth_label(depth),
        )
    ax.set(xlabel="Wavelength (nm)", ylabel="Mean intensity",
           title=f"Station {station}: spectra compared by depth")
    ax.legend(title="Depth group")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / f"{prefix}_spectra_by_depth.png", dpi=300)
    plt.close(fig)

    filenames = sorted(data["Filename"].unique())
    columns = 3
    rows = (len(filenames) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(15, 3.2 * rows), squeeze=False)
    for ax, filename in zip(axes.flat, filenames):
        spectrum = data[data["Filename"] == filename].sort_values("wavelength")
        ax.plot(spectrum["wavelength"], spectrum["Intensity"], linewidth=0.8)
        depth_label = format_depth_label(spectrum.iloc[0]["depth_group"])
        replicate = spectrum.iloc[0]["replicate"]
        ax.set_title(f"{depth_label} — replicate {replicate}", fontsize=8)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Intensity")
        ax.grid(alpha=0.2)
    for ax in axes.flat[len(filenames):]:
        ax.set_visible(False)
    fig.suptitle(f"Station {station}: individual spectra", y=1.002)
    fig.tight_layout()
    fig.savefig(plots_dir / f"{prefix}_individual_spectra.png", dpi=300)
    plt.close(fig)


def save_area_plot(areas: pd.DataFrame, station: int, plots_dir: Path) -> None:
    """Plot replicate mean integrated areas with SD for each depth and metric."""
    depth_groups = sorted(areas["depth_group"].unique(), key=depth_sort_key)
    metric_names = list(AREA_COLUMNS)
    fig, axes = plt.subplots(2, 4, figsize=(18, 9), squeeze=False)

    for ax, metric in zip(axes.flat, metric_names):
        summary = areas.groupby("depth_group")[metric].agg(["mean", "std"]).reindex(depth_groups)
        values = summary["mean"].to_numpy(dtype=float)
        deviations = summary["std"].fillna(0).to_numpy(dtype=float)
        positions = np.arange(len(depth_groups))
        ax.bar(positions, values, yerr=deviations, capsize=3, color="#4C78A8")
        ax.set_xticks(positions)
        ax.set_xticklabels(
            [format_depth_label(depth) for depth in depth_groups],
            rotation=45,
            ha="right",
        )
        ax.set_title(metric.replace("_", " "))
        ax.set_ylabel("Integrated area")
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle(f"Station {station}: integrated spectral areas by depth")
    fig.tight_layout()
    fig.savefig(plots_dir / f"stn_{station}_auc_depth_comparison.png", dpi=300)
    plt.close(fig)


def process_station(station: int) -> None:
    data_dir = RAMSES_DIR / f"Stn_{station}"
    plots_dir = data_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    data, files = load_station(station)
    data = data[
        ["Filename", "Stn", "depth_group", "replicate", "DateTime",
         "Pressure", "wavelength", "Intensity"]
    ].sort_values(["Filename", "wavelength"])
    data.to_csv(data_dir / f"ramses_data_stn_{station}.tsv", sep="\t", index=False)

    areas = calculate_areas(data)
    areas.to_csv(data_dir / f"ramses_data_stn_{station}_auc.tsv", sep="\t", index=False)
    summary = summarize_areas(areas)
    summary.to_csv(data_dir / "ramses_auc_summary_by_depth.tsv", sep="\t", index=False)

    save_spectrum_plots(data, station, plots_dir)
    save_wavelength_region_plots(data, station, plots_dir)
    save_area_plot(areas, station, plots_dir)

    file_counts = data.groupby("depth_group")["Filename"].nunique()
    print(
        f"Station {station}: processed {len(files)} raw .dat files and "
        f"{data['Filename'].nunique()} calibrated spectra across "
        f"{len(file_counts)} depth groups."
    )
    print("  Spectra per depth: " + ", ".join(
        f"{depth}={count}" for depth, count in file_counts.items()
    ))
    print(f"  Tables: {data_dir}")
    print(f"  Plots:  {plots_dir}")


def main() -> None:
    for station in STATIONS:
        process_station(station)


if __name__ == "__main__":
    main()
