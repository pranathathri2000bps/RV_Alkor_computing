
"""
Station 1 CTD and RAMSES analysis.

CTD processing uses only the down-cast, converts pressure (dbar) to positive
depth with TEOS-10, retains the unrounded depth, and groups observations into
1 m bins. The script calculates n, mean, and sample SD for temperature,
conductivity, salinity, density, chlorophyll a, and oxygen. It saves individual
profiles with SD error bars, a two-column profile figure, a three-variable profile
with independent x-axes, and six pairwise line comparisons. Interpolation
between depth-bin means is for display only.

RAMSES processing uses the calibrated Station 1 spectrum TSV. Its calibrated
intensity is spectral irradiance in mW m^-2 nm^-1. Replicate spectra are
averaged by depth group and integer wavelength bin for faceted and overlay
plots. PAR is calculated from 400-700 nm by converting spectral energy to
photon flux and integrating; the result is in µmol photons m^-2 s^-1.
The RAMSES depth groups map to air-0m (above-water reference), surface (0.2 m),
and mid-5m (5 m), following the project PAR workflow.

The RAMSES measurements are dated 2026-02-23 while the CTD cast is from
2026-11-10. They are processed and plotted separately, not merged as if they
were simultaneous observations.

Outputs are written under Plots, with the PAR summary TSV saved beside its
RAMSES input. Original input files are not modified.

The signed Pearson correlations of CTD variables and RAMSES PAR with depth
are shown in a horizontal bar chart. A separate lower-triangle pie matrix
shows pairwise correlations among the CTD physicochemical variables and depth.
"""
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Patch, Wedge
import gsw

# Resolve data and output paths from the project root.
project_root = Path(__file__).resolve().parent.parent
plots_dir = project_root / "Plots"
plots_dir.mkdir(parents=True, exist_ok=True)

ctd_file_path = project_root / "Data" / "CTD" / "Stn_1" / "stn_1_ctd.tsv"
ctd_data = pd.read_csv(ctd_file_path, sep='\t')
ctd_data = ctd_data.rename(columns={
    "Pressure [dbar]": "Pressure_dbar",
    "Temperature [°C]": "Temperature_C",
    "Conductivity [mS/cm]": "Conductivity_mS_cm",
    "Salinity [PSU]": "Salinity_PSS",
    "Density [kg/m³]": "Density_kg_m3",
    "Chlorophyll a [µg/l]": "Chlorophyll_a_ug_l",
    "Oxygen [mg/l]": "Oxygen_mg_l",
})

# Inspect the imported dataset
print(ctd_data.head())
ctd_data.info()

# Identify missing values
missing_values = ctd_data.isnull().sum()
print("Missing values in each column:\n", missing_values)

# Verify that pressure and CTD variables are numeric
print("Data types of the columns:\n", ctd_data.dtypes)

ctd_profile_variables = [
    "Temperature_C",
    "Conductivity_mS_cm",
    "Salinity_PSS",
    "Density_kg_m3",
    "Chlorophyll_a_ug_l",
    "Oxygen_mg_l",
]
relevant_columns = [
    "Pressure_dbar",
    *ctd_profile_variables,
]

for column in relevant_columns:
    ctd_data[column] = pd.to_numeric(ctd_data[column], errors="coerce")

# Filter invalid observations before converting pressure to depth.
ctd_data_filtered = ctd_data[ctd_data["Pressure_dbar"] >= 0.3].copy()
ctd_data_filtered = ctd_data_filtered.dropna(subset=relevant_columns)

# Keep the down-cast through the end of the deepest-pressure plateau.
max_pressure = ctd_data_filtered["Pressure_dbar"].max()
downcast_end_index = ctd_data_filtered.index[
    ctd_data_filtered["Pressure_dbar"].eq(max_pressure)
].max()
ctd_data_filtered = ctd_data_filtered.loc[:downcast_end_index].copy()

# Keep the full-precision depth and use a separate integer depth bin.
ctd_data_filtered["Depth_m"] = -gsw.z_from_p(ctd_data_filtered["Pressure_dbar"], lat=54.333988)
ctd_data_filtered["Depth_bin_m"] = ctd_data_filtered["Depth_m"].round().astype(int)

# Calculate sample count, mean, and sample standard deviation by depth bin.
ctd_aggregations = {"n": ("Pressure_dbar", "size")}
for variable in ctd_profile_variables:
    ctd_aggregations[variable] = (variable, "mean")
    ctd_aggregations[f"{variable}_sd"] = (variable, "std")
depth_stats = ctd_data_filtered.groupby("Depth_bin_m").agg(**ctd_aggregations)
depth_stats.index.name = "Depth_m"

# Reshape the profile means for plotting.
depth_stats_long = (
    depth_stats[ctd_profile_variables]
    .reset_index()
    .melt(id_vars="Depth_m", var_name="Variable", value_name="Mean")
)

# Vertical CTD profile plots
profile_specs = {
    "Temperature_C": {
        "title": r"Station 1 Temperature Profile ($^\circ$C)",
        "xlabel": r"Temperature ($^\circ$C)",
        "color": "green",
    },
    "Conductivity_mS_cm": {
        "title": r"Station 1 Conductivity Profile (mS cm$^{-1}$)",
        "xlabel": r"Conductivity (mS cm$^{-1}$)",
        "color": "tab:orange",
    },
    "Salinity_PSS": {
        "title": "Station 1 Salinity Profile (PSU)",
        "xlabel": "Salinity (PSU)",
        "color": "blue",
    },
    "Density_kg_m3": {
        "title": r"Station 1 Density Profile (kg m$^{-3}$)",
        "xlabel": r"Density (kg m$^{-3}$)",
        "color": "red",
    },
    "Chlorophyll_a_ug_l": {
        "title": r"Station 1 Chlorophyll a Profile ($\mu$g L$^{-1}$)",
        "xlabel": r"Chlorophyll a ($\mu$g L$^{-1}$)",
        "color": "tab:purple",
    },
    "Oxygen_mg_l": {
        "title": r"Station 1 Oxygen Profile (mg L$^{-1}$)",
        "xlabel": r"Oxygen (mg L$^{-1}$)",
        "color": "tab:brown",
    },
}

# Smooth the pressure-profile traces over seven 1-second observations.
pressure_plot_data = ctd_data_filtered[relevant_columns].rolling(
    window=7,
    center=True,
    min_periods=1,
).mean()

# Plot the smoothed down-cast observations as continuous lines without markers.
fig, axes = plt.subplots(3, 2, figsize=(12, 12), sharey=True)
for ax, (variable, profile) in zip(axes.flat, profile_specs.items()):
    ax.plot(
        pressure_plot_data[variable],
        pressure_plot_data["Pressure_dbar"],
        color=profile["color"],
        linewidth=1.2,
    )
    ax.set_xlabel(profile["xlabel"])
    ax.set_ylabel("Pressure (dbar)")
    ax.set_ylim(ctd_data_filtered["Pressure_dbar"].max() + 0.5, 0)
    ax.set_title(profile["title"])
    ax.grid(True)
fig.suptitle("Station 1 Smoothed CTD Downcast vs Pressure", y=1.01)
fig.tight_layout()
fig.savefig(
    plots_dir / "pressure_profiles_CTD_smoothed.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)

for variable, profile in profile_specs.items():
    variable_data = depth_stats_long[depth_stats_long["Variable"] == variable]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.errorbar(
        variable_data["Mean"],
        variable_data["Depth_m"],
        xerr=depth_stats[f"{variable}_sd"].to_numpy(),
        color=profile["color"],
        fmt="-o",
        capsize=3,
    )
    ax.set_xlabel(profile["xlabel"])
    ax.set_ylabel("Depth (m)")
    ax.set_ylim(depth_stats.index.max() + 0.5, 0)
    ax.set_title(profile["title"])
    ax.grid(True)
    fig.savefig(
        plots_dir / f"vertical_profile_{variable}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

# RAMSES calibrated spectra: wavelength is in nm and intensity is in
# mW m^-2 nm^-1, as specified by the calibrated RAMSES file headers.
ramses_file_path = (
    project_root / "Data" / "RAMSES" / "Stn_1" / "ramses_data_stn_1.tsv"
)
ramses_data = pd.read_csv(ramses_file_path, sep="\t")
ramses_required_columns = {"Filename", "depth_group", "wavelength", "Intensity"}
missing_ramses_columns = ramses_required_columns.difference(ramses_data.columns)
if missing_ramses_columns:
    raise ValueError(
        f"RAMSES input is missing required columns: {sorted(missing_ramses_columns)}"
    )

for column in ("wavelength", "Intensity"):
    ramses_data[column] = pd.to_numeric(ramses_data[column], errors="coerce")
ramses_data = ramses_data.dropna(
    subset=["Filename", "depth_group", "wavelength", "Intensity"]
)
ramses_data = ramses_data.loc[
    (ramses_data["wavelength"] > 0) & (ramses_data["Intensity"] >= 0)
].copy()
if ramses_data.empty:
    raise ValueError("RAMSES input contains no valid spectral measurements.")

# These are the sampling depths used in the project PAR workflow. The air
# measurement is kept as a reference and is not treated as submerged water.
ramses_depths_m = {
    "air-0m": 0.0,
    "surface": 0.2,
    "mid-5m": 5.0,
}
ramses_palette = {
    "air-0m": "tab:red",
    "surface": "tab:green",
    "mid-5m": "tab:blue",
}
unknown_depth_groups = set(ramses_data["depth_group"]) - set(ramses_depths_m)
if unknown_depth_groups:
    raise ValueError(
        f"RAMSES depth groups have no configured depth: {sorted(unknown_depth_groups)}"
    )
ramses_depth_order = [
    group for group in ramses_depths_m if group in set(ramses_data["depth_group"])
]

# Average replicate spectra at each rounded wavelength for the spectral plots.
ramses_data["wavelength_bin"] = ramses_data["wavelength"].round().astype(int)
ramses_spectrum = (
    ramses_data.groupby(["depth_group", "wavelength_bin"], as_index=False)["Intensity"]
    .mean()
)

# Faceted wavelength-versus-intensity plot, with independent y-scales by depth.
fig, axes = plt.subplots(
    1,
    len(ramses_depth_order),
    figsize=(5 * len(ramses_depth_order), 4.5),
    sharex=True,
    sharey=False,
)
axes = np.atleast_1d(axes)
for ax, depth_group in zip(axes, ramses_depth_order):
    group_spectrum = ramses_spectrum.loc[
        ramses_spectrum["depth_group"] == depth_group
    ]
    ax.plot(
        group_spectrum["wavelength_bin"],
        group_spectrum["Intensity"],
        color=ramses_palette[depth_group],
        linewidth=1.2,
    )
    ax.set_title(depth_group)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel(r"Spectral irradiance (mW m$^{-2}$ nm$^{-1}$)")
    ax.grid(True)
fig.suptitle("Station 1 RAMSES Spectra by Depth Group")
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(plots_dir / "PAR_plot.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Overlay the depth groups to compare their spectral irradiance.
fig, ax = plt.subplots(figsize=(7, 7))
for depth_group in ramses_depth_order:
    group_spectrum = ramses_spectrum.loc[
        ramses_spectrum["depth_group"] == depth_group
    ]
    ax.plot(
        group_spectrum["wavelength_bin"],
        group_spectrum["Intensity"],
        color=ramses_palette[depth_group],
        label=depth_group,
        linewidth=1.3,
    )
ax.set_xlabel("Wavelength (nm)")
ax.set_ylabel(r"Spectral irradiance (mW m$^{-2}$ nm$^{-1}$)")
ax.set_title("Station 1 RAMSES Spectra Across Depth Groups")
ax.legend(title="Depth group")
ax.grid(True)
fig.tight_layout()
fig.savefig(plots_dir / "PAR_plot_all_depths.png", dpi=300, bbox_inches="tight")
plt.close(fig)


def integrate_par_photon_flux(spectrum: pd.DataFrame) -> float:
    """Integrate calibrated spectral irradiance as PAR photon flux."""
    spectrum = (
        spectrum.groupby("wavelength", as_index=False)["Intensity"]
        .mean()
        .sort_values("wavelength")
    )
    wavelengths_nm = spectrum["wavelength"].to_numpy(dtype=float)
    irradiance_mw = spectrum["Intensity"].to_numpy(dtype=float)
    if wavelengths_nm[0] > 400 or wavelengths_nm[-1] < 700:
        raise ValueError("Each RAMSES spectrum must cover the full 400-700 nm PAR band.")

    band_wavelengths_nm = wavelengths_nm[
        (wavelengths_nm >= 400) & (wavelengths_nm <= 700)
    ]
    integration_wavelengths_nm = np.unique(
        np.concatenate(([400.0], band_wavelengths_nm, [700.0]))
    )
    band_irradiance_mw = np.interp(
        integration_wavelengths_nm,
        wavelengths_nm,
        irradiance_mw,
    )

    planck_constant = 6.62607015e-34
    speed_of_light = 299792458.0
    avogadro_constant = 6.02214076e23
    photon_flux_per_nm = (
        band_irradiance_mw
        * 1e-3
        * (integration_wavelengths_nm * 1e-9)
        / (planck_constant * speed_of_light)
        * (1e6 / avogadro_constant)
    )
    return float(np.trapezoid(photon_flux_per_nm, x=integration_wavelengths_nm))


# Integrate PAR for each replicate, then summarize across replicates.
par_records = []
for (depth_group, filename), spectrum in ramses_data.groupby(
    ["depth_group", "Filename"], sort=False
):
    par_records.append(
        {
            "Filename": filename,
            "depth_group": depth_group,
            "PAR_umol_m2_s": integrate_par_photon_flux(spectrum),
        }
    )
par_by_replicate = pd.DataFrame(par_records)
par_by_depth = (
    par_by_replicate.groupby("depth_group", as_index=False)
    .agg(
        PAR_mean=("PAR_umol_m2_s", "mean"),
        PAR_sd=("PAR_umol_m2_s", "std"),
        n=("PAR_umol_m2_s", "count"),
    )
)
par_by_depth["Depth_m"] = par_by_depth["depth_group"].map(ramses_depths_m)
par_by_depth = par_by_depth.sort_values("Depth_m")
par_by_depth.to_csv(
    ramses_file_path.parent / "ramses_par_by_depth_stn_1.tsv",
    sep="\t",
    index=False,
)

# Plot underwater PAR against depth; keep the above-water reading separate.
underwater_par = par_by_depth.loc[par_by_depth["depth_group"] != "air-0m"]
air_par = par_by_depth.loc[par_by_depth["depth_group"] == "air-0m"]
if underwater_par.empty:
    raise ValueError("RAMSES data must include at least one underwater depth group.")

fig, ax = plt.subplots(figsize=(7, 7))
ax.errorbar(
    underwater_par["PAR_mean"],
    underwater_par["Depth_m"],
    xerr=underwater_par["PAR_sd"],
    fmt="-o",
    color="tab:blue",
    capsize=4,
    label="Underwater PAR",
)
if not air_par.empty:
    ax.errorbar(
        air_par["PAR_mean"],
        air_par["Depth_m"],
        xerr=air_par["PAR_sd"],
        fmt="^",
        color="tab:red",
        markerfacecolor="white",
        capsize=4,
        label="Air reference (not submerged)",
    )
max_par_depth = par_by_depth["Depth_m"].max()
ax.set_ylim(max_par_depth + 0.5, -0.2)
ax.set_yticks(np.arange(0, np.ceil(max_par_depth) + 1, 1))
ax.set_xlabel(r"PAR ($\mu$mol photons m$^{-2}$ s$^{-1}$)")
ax.set_ylabel("Depth (m)")
ax.set_title("Station 1 RAMSES PAR vs Depth")
ax.grid(True)
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(plots_dir / "PAR_vs_depth.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Arrange all six CTD profiles in a two-column figure.
fig, axes = plt.subplots(3, 2, figsize=(12, 12), sharey=True)
for ax, (variable, profile) in zip(axes.flat, profile_specs.items()):
    variable_data = depth_stats_long[depth_stats_long["Variable"] == variable]
    ax.errorbar(
        variable_data["Mean"],
        variable_data["Depth_m"],
        xerr=depth_stats[f"{variable}_sd"].to_numpy(),
        color=profile["color"],
        fmt="-o",
        capsize=3,
    )
    ax.set_xlabel(profile["xlabel"])
    ax.set_ylabel("Depth (m)")
    ax.set_ylim(depth_stats.index.max() + 0.5, 0)
    ax.set_title(profile["title"])
    ax.grid(True)
fig.suptitle("Station 1 CTD Profiles by Depth", y=1.01)
fig.tight_layout()
fig.savefig(plots_dir / "vertical_profiles_CTD.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Combined profile with an independent x-axis for each variable
profile_data = depth_stats.reset_index()
fig, ax_salinity = plt.subplots(figsize=(8, 7))
ax_density = ax_salinity.twiny()
ax_temperature = ax_salinity.twiny()
ax_temperature.spines["top"].set_position(("outward", 48))
ax_density.patch.set_visible(False)
ax_temperature.patch.set_visible(False)

salinity_line, = ax_salinity.plot(
    profile_data["Salinity_PSS"],
    profile_data["Depth_m"],
    color="blue",
    marker="o",
    label="Salinity (PSU)",
)
density_line, = ax_density.plot(
    profile_data["Density_kg_m3"],
    profile_data["Depth_m"],
    color="red",
    marker="o",
    label=r"Density (kg m$^{-3}$)",
)
temperature_line, = ax_temperature.plot(
    profile_data["Temperature_C"],
    profile_data["Depth_m"],
    color="green",
    marker="o",
    label=r"Temperature ($^\circ$C)",
)

ax_salinity.set_ylim(depth_stats.index.max() + 0.5, 0)
ax_salinity.set_ylabel("Depth (m)")
ax_salinity.set_xlabel("Salinity (PSU)", color="blue")
ax_density.set_xlabel(r"Density (kg m$^{-3}$)", color="red")
ax_temperature.set_xlabel(r"Temperature ($^\circ$C)", color="green")
ax_salinity.tick_params(axis="x", colors="blue")
ax_density.tick_params(axis="x", colors="red")
ax_temperature.tick_params(axis="x", colors="green")
ax_salinity.grid(True, axis="y")
ax_salinity.set_title("Station 1 CTD Profiles: Salinity, Density, and Temperature")
fig.legend(
    handles=[salinity_line, density_line, temperature_line],
    loc="lower center",
    ncol=3,
    frameon=False,
)
fig.subplots_adjust(top=0.82, bottom=0.16)
fig.savefig(
    plots_dir / "vertical_profile_Salinity_Density_Temperature.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)

# Save the final depth-wise statistical dataset as a TSV file
depth_stats.to_csv(
    project_root / "Data" / "depth_wise_statistics.tsv",
    sep="\t",
    index=True,
)

# Interpolated depth-profile comparisons
Plot_combinations = [
    ("Temperature_C", "Salinity_PSS"),
    ("Temperature_C", "Density_kg_m3"),
    ("Salinity_PSS", "Density_kg_m3"),
    ("Temperature_C", "Depth_m"),
    ("Salinity_PSS", "Depth_m"),
    ("Density_kg_m3", "Depth_m"),
]

plot_colors = [
    "tab:blue",
    "tab:orange",
    "tab:green",
    "tab:red",
    "tab:purple",
    "tab:brown",
]
axis_labels = {
    "Temperature_C": r"Temperature ($^\circ$C)",
    "Salinity_PSS": "Salinity (PSU)",
    "Density_kg_m3": r"Density (kg m$^{-3}$)",
    "Depth_m": "Depth (m)",
}
profile_data = profile_data.sort_values("Depth_m")
depth_values = profile_data["Depth_m"].to_numpy(dtype=float)
interpolated_depth = np.linspace(depth_values[0], depth_values[-1], 200)

for (x_var, y_var), color in zip(Plot_combinations, plot_colors):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    interpolated_x = np.interp(
        interpolated_depth,
        depth_values,
        profile_data[x_var].to_numpy(dtype=float),
    )
    if y_var == "Depth_m":
        interpolated_y = interpolated_depth
    else:
        interpolated_y = np.interp(
            interpolated_depth,
            depth_values,
            profile_data[y_var].to_numpy(dtype=float),
        )

    ax.plot(interpolated_x, interpolated_y, color=color, linewidth=1.8)
    ax.plot(
        profile_data[x_var],
        profile_data[y_var],
        linestyle="none",
        marker="o",
        color=color,
    )
    ax.set_xlabel(axis_labels[x_var])
    ax.set_ylabel(axis_labels[y_var])
    ax.set_title(
        f"Station 1: {axis_labels[x_var]} vs {axis_labels[y_var]}"
    )
    ax.grid(True)
    if y_var == "Depth_m":
        ax.set_ylim(depth_values[-1] + 0.5, 0)
    fig.savefig(
        plots_dir / f"profile_comparison_{x_var}_{y_var}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)
# Correlations are signed coefficients, so compare them on a diverging axis.
ctd_variables = [
    "Temperature_C",
    "Conductivity_mS_cm",
    "Salinity_PSS",
    "Density_kg_m3",
    "Chlorophyll_a_ug_l",
    "Oxygen_mg_l",
]
ctd_correlation_labels = {
    "Temperature_C": r"Temperature ($^\circ$C)",
    "Conductivity_mS_cm": r"Conductivity (mS cm$^{-1}$)",
    "Salinity_PSS": "Salinity (PSU)",
    "Density_kg_m3": r"Density (kg m$^{-3}$)",
    "Chlorophyll_a_ug_l": r"Chlorophyll a ($\mu$g L$^{-1}$)",
    "Oxygen_mg_l": r"Oxygen (mg L$^{-1}$)",
}
ctd_correlations = profile_data[ctd_variables].corrwith(profile_data["Depth_m"])
correlation_with_depth = ctd_correlations.rename(index=ctd_correlation_labels)
correlation_with_depth.loc[
    f"RAMSES PAR (n={len(par_by_depth)} groups incl. air reference)"
] = par_by_depth["PAR_mean"].corr(par_by_depth["Depth_m"])

correlation_values = correlation_with_depth.to_numpy(dtype=float)
correlation_colors = [
    "tab:blue" if value >= 0 else "tab:orange"
    for value in correlation_values
]
fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.barh(
    correlation_with_depth.index,
    correlation_values,
    color=correlation_colors,
)
for bar, value in zip(bars, correlation_values):
    offset = 0.025 if value >= 0 else -0.025
    ax.text(
        value + offset,
        bar.get_y() + bar.get_height() / 2,
        f"{value:+.2f}",
        va="center",
        ha="left" if value >= 0 else "right",
    )
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlim(-1, 1)
ax.set_xlabel("Pearson correlation coefficient (r)")
ax.set_title(
    "Pearson correlation with depth\n"
    f"CTD: {profile_data['Depth_m'].nunique()} bins; "
    "RAMSES: separate February campaign"
)
ax.grid(True, axis="x", alpha=0.3)
ax.invert_yaxis()
fig.tight_layout()
fig.savefig(
    plots_dir / "CTD_RAMSES_correlations_with_depth.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)

# Pairwise CTD correlations use the individual observations from the cast.
matrix_variables = [*ctd_profile_variables, "Depth_m"]
matrix_labels = {
    **ctd_correlation_labels,
    "Depth_m": "Depth (m)",
}
correlation_matrix_data = ctd_data_filtered[matrix_variables].rename(
    columns=matrix_labels
)
correlation_matrix = correlation_matrix_data.corr(method="pearson")
parameter_labels = correlation_matrix.columns.tolist()
matrix_size = len(parameter_labels)

fig, ax = plt.subplots(figsize=(10, 9))
ax.set_xlim(-0.5, matrix_size - 0.5)
ax.set_ylim(matrix_size - 0.5, -0.5)
ax.set_aspect("equal")
ax.set_axisbelow(True)
ax.set_xticks(np.arange(-0.5, matrix_size, 1), minor=True)
ax.set_yticks(np.arange(-0.5, matrix_size, 1), minor=True)
ax.grid(which="minor", color="0.85", linewidth=0.8)
ax.tick_params(which="minor", bottom=False, left=False)

positive_color = "tab:blue"
negative_color = "tab:red"
for row in range(matrix_size):
    for column in range(row + 1):
        value = float(correlation_matrix.iat[row, column])
        center = (column, row)
        ax.add_patch(
            Circle(center, 0.38, facecolor="0.92", edgecolor="0.65", linewidth=0.6)
        )
        if np.isfinite(value) and abs(value) > 0:
            color = positive_color if value > 0 else negative_color
            if abs(value) >= 1:
                ax.add_patch(Circle(center, 0.38, facecolor=color, edgecolor="none"))
            else:
                ax.add_patch(
                    Wedge(
                        center,
                        0.38,
                        theta1=90,
                        theta2=90 + 360 * abs(value),
                        facecolor=color,
                        edgecolor="none",
                    )
                )
        label = f"{value:+.2f}" if np.isfinite(value) else "N/A"
        ax.text(*center, label, ha="center", va="center", fontsize=8, color="black")

ax.set_xticks(np.arange(matrix_size))
ax.set_xticklabels(parameter_labels, rotation=40, ha="left")
ax.set_yticks(np.arange(matrix_size))
ax.set_yticklabels(parameter_labels)
ax.xaxis.tick_top()
ax.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False)
ax.set_title(
    "Station 1 CTD physicochemical correlation matrix\n"
    f"Pearson r; n={len(correlation_matrix_data)} observations; lower triangle shown",
    pad=24,
)
ax.legend(
    handles=[
        Patch(facecolor=positive_color, label="Positive correlation"),
        Patch(facecolor=negative_color, label="Negative correlation"),
        Patch(facecolor="0.92", edgecolor="0.65", label="Near zero"),
    ],
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=3,
    frameon=False,
)
fig.subplots_adjust(top=0.78, bottom=0.17, left=0.28, right=0.97)
fig.savefig(
    plots_dir / "CTD_physicochemical_correlation_pie_matrix.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)
