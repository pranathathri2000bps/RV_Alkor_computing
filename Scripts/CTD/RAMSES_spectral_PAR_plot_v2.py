'''
Step 1: Put the raw RAMSES `.dat` files for station 1 in:
`C:/Users/Prana/Documents/RV_Alkor_computing/Data/RAMSES/Stn_1/`

The folder should contain the original `.dat` files for the station 1 measurements, with filenames like `Stn_1_air-0m_A.dat`. The existing `ramses_data_stn_1.tsv` is already processed output; the script reads `.dat` files, not that TSV.

Step 2: In the R Markdown file, set `data_dir` to the station 1 folder:
`data_dir <- "C:/Users/Prana/Documents/RV_Alkor_computing/Data/RAMSES/Stn_1/"`

Step 3: Keep the `parse_ramses()` function. It reads each `.dat` file, extracts the spectrum and metadata, and returns a table with wavelength, intensity, and file details.

Step 4: Run the file-reading code to find all `.dat` files in `data_dir`, parse them, and combine them into `ramses_df`. Check that the folder contains files and that `ramses_df` is not empty.

Step 5: Run the filtering and filename-processing code to create `ramses_data`. It keeps calibrated measurements with positive wavelength and intensity, then derives station, depth group, and replicate from each filename.

Step 6: Create the station 1 subset with:
`ramses_data_stn_1 <- ramses_data %>% filter(Stn == "1")`

Step 7: Save the processed station 1 data to:
`C:/Users/Prana/Documents/RV_Alkor_computing/Data/RAMSES/Stn_1/ramses_data_stn_1.tsv`

Use:
`readr::write_tsv(ramses_data_stn_1, "C:/Users/Prana/Documents/RV_Alkor_computing/Data/RAMSES/Stn_1/ramses_data_stn_1.tsv")`

The `readr` package provides `write_tsv()` for writing a tab-separated file.

Step 8: Plot the mean spectrum by depth group. Round wavelengths to whole-number bins, calculate mean intensity for each depth group and bin, then use `ggplot2` with points, lines, and `facet_wrap(~ depth_group)`. Save this plot to:
`C:/Users/Prana/Documents/RV_Alkor_computing/Data/RAMSES/Stn_1/plots/stn_1_mean_spectrum.png`

Create the `plots` folder first. Use `ggplot2::ggsave()` to save the plot.

Step 9: Calculate integrated spectral areas for each filename with `pracma::trapz()`. Keep wavelength values in ascending order before integration. Calculate the full spectrum, PAR (400–<700 nm), UV (300–<400 nm), blue (400–<500 nm), green (500–<600 nm), and red (600–700 nm) areas.

Step 10: Save the per-file integrated areas to:
`C:/Users/Prana/Documents/RV_Alkor_computing/Data/RAMSES/Stn_1/ramses_data_stn_1_auc.tsv`

Use `readr::write_tsv()`.

Step 11: Plot the integrated areas by depth group and spectral region, faceted by station. Save the plot to:
`C:/Users/Prana/Documents/RV_Alkor_computing/Data/RAMSES/Stn_1/plots/stn_1_auc_regions.png`

Use `ggplot2` functions such as `geom_col(position = "dodge")`, `facet_wrap()`, and `ggsave()`.

Step 12: Plot the individual spectra, with wavelength on the x-axis, intensity on the y-axis, and one panel per filename. Save the plot to:
`C:/Users/Prana/Documents/RV_Alkor_computing/Data/RAMSES/Stn_1/plots/stn_1_individual_spectra.png`

Step 13: Use these packages:
`tidyverse` for filtering, grouping, reshaping, and plotting; `readr` for TSV output; and `pracma` for trapezoidal integration. Install any missing packages before running the R Markdown file.

Step 14: Check the outputs. Confirm that the station 1 TSV and AUC TSV exist, the plots are saved in the `plots` folder, and the reports show the expected depth groups and nine input spectra.

Step 15: Plot the station 1 spectra to compare their shapes across the measured depth groups. Use `wavelength` on the x-axis and `Intensity` on the y-axis. Group the data by `depth_group`, calculate the mean intensity at each wavelength within each group, and draw the group means as colored lines on the same plot. Use `ggplot2` with `geom_line()` and a color legend for `depth_group`.

Save the plot to:
`C:/Users/Prana/Documents/RV_Alkor_computing/Data/RAMSES/Stn_1/plots/stn_1_spectra_by_depth.png`

Create the `plots` folder if it does not already exist. Keep the depth labels as `air-0m`, `surface`, and `mid-5m` unless the actual depth for `surface` is confirmed.

Step 16: Calculate integrated intensity for each depth group in the PAR (400–<700 nm), UV (300–<400 nm), blue (400–<500 nm), green (500–<600 nm), and red (600–700 nm) wavelength bands. Use `pracma::trapz()` with wavelengths in ascending order.

Step 17: Calculate integrated intensity for the chlorophyll-a absorption bands mentioned in the seminar: 435–445 nm and 665–680 nm. Treat these as spectral-band comparisons, not as direct measurements of chlorophyll concentration.

Step 18: Summarize and plot the integrated areas by depth group. Use `dplyr` to calculate group summaries and `ggplot2` to make plots comparing `air-0m`, `surface`, and `5m`.

Step 19: Save the summary table and plots under:
`C:/Users/Prana/Documents/RV_Alkor_computing/Data/RAMSES/Stn_1/`
Save plots in a `plots` subfolder, using `readr::write_tsv()` for tables and `ggplot2::ggsave()` for plots.

Step 20: Interpret the results as comparisons among the three measured groups. The current data do not provide enough depth levels for a reliable attenuation coefficient or 1% light-depth estimate.
'''

import os
from io import StringIO

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection


from scipy.integrate import trapezoid


# Step 1: Define the data directory for stn 1
data_dir = "C:\\Users\\Prana\\Documents\\RV_Alkor_computing\\Data\\RAMSES\\Stn_1"

# Create the plots folder if it doesn't exist
os.makedirs(os.path.join(data_dir, "plots"), exist_ok=True)

# List all .dat files in the dirctory
dat_files = [f for f in os.listdir(data_dir) if f.endswith('.dat')]

# Step 2: Define a function to parse the RAMSES .dat files
def parse_ramses(file_path):
    """
    Parse calibrated spectrum records from a RAMSES .dat file.
    """
    with open(file_path, encoding="utf-8-sig") as source:
        lines = source.read().splitlines()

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
        metadata = {
            key.strip(): value.strip()
            for line in block
            if "=" in line
            for key, value in [line.split("=", 1)]
        }
        if metadata.get("IDDataTypeSub1") != "CALIBRATED":
            continue

        try:
            data_start = block.index("[DATA]") + 1
            data_end = block.index("[END] of [DATA]")
        except ValueError as error:
            raise ValueError(f"Incomplete calibrated data section in {file_path}") from error

        data_lines = [line for line in block[data_start:data_end] if line.strip()]
        if not data_lines:
            raise ValueError(f"Empty calibrated data section in {file_path}")

        data = pd.read_csv(
            StringIO("\n".join(data_lines)),
            sep=r"\s+",
            header=None,
            usecols=[0, 1],
            names=["wavelength", "intensity"],
            dtype="string",
        )
        data["wavelength"] = pd.to_numeric(data["wavelength"], errors="raise")
        intensity = data["intensity"].mask(data["intensity"].str.upper() == "-NAN")
        data["intensity"] = pd.to_numeric(intensity, errors="raise")
        for key, value in metadata.items():
            data[key] = value
        data["filename"] = os.path.basename(file_path)
        spectra.append(data)

    if not spectra:
        raise ValueError(f"No calibrated Spectrum records found in {file_path}")

    return (
        pd.concat(spectra, ignore_index=True)
        .drop_duplicates(subset="wavelength", keep="first")
        .reset_index(drop=True)
    )

# Step 3: Parse all .dat files and combine into a single DataFrame
ramses_df = pd.concat([parse_ramses(os.path.join(data_dir,f)) for f in dat_files], ignore_index=True)

# Step 4: Filter the DataFrame to keep only calibrated measurements with positive wave lenghth and intensity
ramses_data = ramses_df[(ramses_df['wavelength'] > 0) & (ramses_df['intensity'] > 0)].copy()

# Step 5: Extract station, depth group, and replicate from the filename
filename_metadata = ramses_data['filename'].str.extract(
    r'^Stn_(\d+)_(.+)_([A-Za-z])\.dat$'
)
filename_metadata.columns = ['Stn', 'depth_group', 'replicate']
unmatched_filenames = ramses_data.loc[
    filename_metadata.isna().any(axis=1), 'filename'
].drop_duplicates()
if not unmatched_filenames.empty:
    raise ValueError(f"Could not parse metadata from filenames: {unmatched_filenames.tolist()}")
filename_metadata['depth_group'] = filename_metadata['depth_group'].replace(
    {'air': 'air', 'mid_5m': '5m'}
)
ramses_data[['Stn', 'depth_group', 'replicate']] = filename_metadata

# Step 6: Create the station 1 subset
ramses_data_stn_1 = ramses_data[ramses_data['Stn'] == '1'].copy()

# Step 7: Save the processed station 1 data to a TSV file
ramses_data_stn_1.to_csv(os.path.join(data_dir, 'ramses_data_stn_1.tsv'), sep='\t', index=False)

# Step 8: Plot the mean spectrum by depth group
mean_spectrum = ramses_data_stn_1.groupby(['depth_group', 'wavelength'])['intensity'].mean().reset_index()
plt.figure(figsize=(7,7))
for depth_group, group_data in mean_spectrum.groupby('depth_group'):
    plt.plot(group_data['wavelength'], group_data['intensity'], label=depth_group)
plt.xlabel('Wavelength (nm)')
plt.ylabel('Mean Intensity')
plt.title('Mean spectrum by depth group')
plt.legend()
plt.show()
plt.savefig(os.path.join(data_dir, 'plots', 'stn_1_mean_spectrum.png'), dpi=300)

# Step 9: Calculate intergrated spectral areas for each filename
def integrate_spectrum(df):
    df_sorted = df.sort_values('wavelength')
    wavelengths = df_sorted['wavelength'].values
    intensities = df_sorted['intensity'].values

    def integrate_band(lower, upper):
        if wavelengths[0] > lower or wavelengths[-1] < upper:
            return np.nan
        inside = (wavelengths > lower) & (wavelengths < upper)
        band_wavelengths = np.concatenate(
            ([lower], wavelengths[inside], [upper])
        )
        band_intensities = np.interp(
            band_wavelengths, wavelengths, intensities
        )
        return trapezoid(band_intensities, band_wavelengths)

    areas = {}
    areas['full'] = trapezoid(intensities, wavelengths)
    areas['PAR'] = integrate_band(400, 700)
    areas['VIS'] = integrate_band(700, 1000)
    areas['NIR'] = integrate_band(1000, 1200)
    areas['UV'] = integrate_band(300, 400)
    areas['blue'] = integrate_band(400, 500)
    areas['green'] = integrate_band(500, 600)
    areas['red'] = integrate_band(600, 700)
    return pd.Series(areas)

# Step 10: Apply the integration function to each filename and save the results
integrated_areas = (
    ramses_data_stn_1.groupby('filename', sort=False)
    .apply(integrate_spectrum)
    .reset_index()
)
integrated_areas.to_csv(os.path.join(data_dir, 'ramses_data_stn_1_auc.tsv'), sep='\t', index=False)

# Step 11: Plot the integrated areas by depth group and spectral region
integrated_areas_with_metadata = pd.merge(integrated_areas, ramses_data_stn_1[['filename', 'depth_group']].drop_duplicates(), on='filename')
integrated_areas_melted = integrated_areas_with_metadata.melt(id_vars=['filename', 'depth_group'], var_name='spectral_region', value_name='integrated_area')

plt.figure(figsize=(7,7))
sns.boxplot(data=integrated_areas_melted, x='spectral_region', y='integrated_area', hue='depth_group')
plt.title('Integrated Spectral Areas by Depth Group and Spectral Region')
plt.xlabel('Spectral Region')
plt.ylabel('Integrated Area')
plt.xticks(rotation=45)
#plt.show()

# Step 12: Plot the individual spectra for each filename
plt.figure(figsize=(7,7)) #skip saving image

# Step 13: Use the required packages: `tidyverse`, `readr`, and `pracma`. Ensure they are installed and loaded in your R Markdown file.

# Step 14: Check the outputs. Confirm that the station 1 TSV and AUC TSV exist, the plots are saved in the `plots` folder, and the reports show the expected depth groups and nine input spectra.

# Step 15: Plot the station 1 spectra to compare their shapes across the measured depth groups. Use `wavelength` on the x-axis and `Intensity` on the y-axis. Group the data by `depth_group`, calculate the mean intensity at each wavelength within each group, and draw the group means as colored lines on the same plot. Use `ggplot2` with `geom_line()` and a color legend for `depth_group`.

# Save one wavelength-region plot for each depth group.
groups = sorted(ramses_data_stn_1["depth_group"].dropna().unique())
cmap = plt.colormaps["turbo"]
norm = mcolors.Normalize(
    vmin=ramses_data_stn_1["wavelength"].min(),
    vmax=ramses_data_stn_1["wavelength"].max(),
)
region_colors = {
    "UV": "#9b8ac4",
    "Blue": "#7aa6d8",
    "Green": "#8fbc8f",
    "Red": "#e78b83",
    "IR": "#b59a7a",
}

for depth in groups:
    group = ramses_data_stn_1[ramses_data_stn_1["depth_group"] == depth]
    spectrum = (
        group.assign(wavelength_bin=group["wavelength"].round())
        .groupby("wavelength_bin", as_index=False)["intensity"]
        .mean()
        .sort_values("wavelength_bin")
    )
    x = spectrum["wavelength_bin"].to_numpy(dtype=float)
    y = spectrum["intensity"].to_numpy(dtype=float)
    if len(x) < 2:
        raise ValueError(f"Not enough wavelength values to plot depth group {depth!r}")

    points = np.column_stack((x, y)).reshape(-1, 1, 2)
    segments = np.concatenate((points[:-1], points[1:]), axis=1)
    segment_wavelengths = (x[:-1] + x[1:]) / 2

    fig, ax = plt.subplots(figsize=(11, 6))
    line = LineCollection(segments, cmap=cmap, norm=norm, linewidth=1.8, zorder=3)
    line.set_array(segment_wavelengths)
    ax.add_collection(line)

    wavelength_min = float(x.min())
    wavelength_max = float(x.max())
    regions = [
        ("UV", wavelength_min, min(400, wavelength_max)),
        ("Blue", max(400, wavelength_min), min(500, wavelength_max)),
        ("Green", max(500, wavelength_min), min(600, wavelength_max)),
        ("Red", max(600, wavelength_min), min(700, wavelength_max)),
        ("IR", max(700, wavelength_min), wavelength_max),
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

    # PAR covers the blue, green, and red regions (400-700 nm).
    if wavelength_min < 700 and wavelength_max > 400:
        par_start = max(400, wavelength_min)
        par_end = min(700, wavelength_max)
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
        if wavelength_min < boundary < wavelength_max:
            ax.axvline(boundary, color="gray", linestyle=":", linewidth=0.8, zorder=1)

    ax.set_xlim(wavelength_min, wavelength_max)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Mean intensity")
    ax.grid(axis="y", alpha=0.25)
    colorbar = fig.colorbar(line, ax=ax, pad=0.02)
    colorbar.set_label("Wavelength (nm)")
    fig.suptitle(f"Station 1 mean spectrum — {depth}", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.85))

    safe_depth = "".join(
        character if character.isalnum() else "_" for character in str(depth)
    ).strip("_")
    save_path = os.path.join(
        data_dir, "plots", f"stn_1_spectrum_{safe_depth}_wavelength_regions.png"
    )
    fig.savefig(save_path, dpi=300)
    plt.close(fig)

# Mean integrated areas by depth. Exclude the full-spectrum sum because its
# wavelength coverage differs by group; incomplete UV coverage is not plotted.
area_plot_data = integrated_areas_with_metadata.copy()
wavelength_coverage = ramses_data_stn_1.groupby("filename")["wavelength"].agg(
    ["min", "max"]
)
incomplete_uv = wavelength_coverage.index[
    (wavelength_coverage["min"] > 300) | (wavelength_coverage["max"] < 400)
]
area_plot_data.loc[area_plot_data["filename"].isin(incomplete_uv), "UV"] = np.nan

depth_order = ["air", "surface", "5m"]
area_bands = ["PAR", "UV", "blue", "green", "red"]
area_mean = (
    area_plot_data.groupby("depth_group")[area_bands]
    .mean()
    .reindex(depth_order)
)
area_std = (
    area_plot_data.groupby("depth_group")[area_bands]
    .std()
    .reindex(depth_order)
)

# Compare absolute PAR and UV areas, then show how the PAR area is divided
# among blue, green, and red. The log scales keep all depths visible.
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
depth_colors = sns.color_palette("colorblind", len(depth_order))
x_positions = np.arange(len(depth_order))

for ax, band, title in (
    (axes[0], "PAR", "Total PAR area"),
    (axes[1], "UV", "UV area (complete coverage only)"),
):
    means = area_mean[band].to_numpy(dtype=float)
    deviations = area_std[band].to_numpy(dtype=float)
    valid = np.isfinite(means)
    ax.errorbar(
        x_positions[valid],
        means[valid],
        yerr=np.nan_to_num(deviations[valid]),
        fmt="none",
        ecolor="black",
        capsize=4,
        zorder=2,
    )
    ax.scatter(
        x_positions[valid],
        means[valid],
        c=np.asarray(depth_colors)[valid],
        s=75,
        zorder=3,
    )
    for x_position, value in zip(x_positions[valid], means[valid]):
        ax.annotate(
            f"{value:,.0f}",
            (x_position, value),
            xytext=(0, 18),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    ax.set_yscale("log")
    ax.set_ylim(top=np.nanmax(means[valid] + np.nan_to_num(deviations[valid])) * 1.8)
    ax.set_xlim(-0.45, len(depth_order) - 0.55)
    ax.set_xticks(x_positions, labels=depth_order)
    ax.set_title(title)
    ax.set_ylabel("Mean integrated area (log scale; ± SD)")
    ax.grid(axis="y", which="both", alpha=0.25)

component_bands = ["blue", "green", "red"]
component_colors = {"blue": "#4C78A8", "green": "#59A14F", "red": "#E45756"}
component_means = area_mean[component_bands]
component_shares = component_means.div(component_means.sum(axis=1), axis=0) * 100
bottom = np.zeros(len(depth_order))

for band in component_bands:
    heights = component_shares[band].to_numpy(dtype=float)
    axes[2].bar(
        x_positions,
        heights,
        bottom=bottom,
        color=component_colors[band],
        label=band.title(),
        width=0.65,
    )
    for x_position, height, base in zip(x_positions, heights, bottom):
        axes[2].text(
            x_position,
            base + height / 2,
            f"{height:.0f}%",
            ha="center",
            va="center",
            color="white",
            fontsize=9,
            fontweight="bold",
        )
    bottom += heights

axes[2].set_xticks(x_positions, labels=depth_order)
axes[2].set_ylim(0, 112)
axes[2].set_title("PAR composition")
axes[2].set_ylabel("Share of blue + green + red (%)")
for x_position, depth in enumerate(depth_order):
    axes[2].annotate(
        f"PAR {area_mean.loc[depth, 'PAR']:,.0f}",
        (x_position, 100),
        xytext=(0, 5),
        textcoords="offset points",
        ha="center",
        fontsize=8,
    )

fig.suptitle("Integrated spectral areas by depth")
fig.tight_layout()
fig.savefig(
    os.path.join(data_dir, "plots", "stn_1_auc_depth_comparison.png"),
    dpi=300,
)
plt.close(fig)

# I want to make loop to do all same again for station 2 and 3, I'll create new scripts