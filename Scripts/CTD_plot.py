
"""
CTD DATA ANALYSIS WORKFLOW – STATION 1
RV Alkor | 10 November 2026

1. Import the required Python libraries:
   - pandas for data processing
   - numpy for numerical calculations
   - matplotlib for plotting
   - gsw for pressure-to-depth conversion

2. Load the existing CTD TSV file:
   C:¦Users¦Prana¦Documents¦RV_Alkor_computing¦Data¦CTD¦Stn_1¦stn_1_ctd.tsv

3. Inspect the imported dataset:
   - Display the first few rows.
   - Check column names and data types.
   - Identify missing values.
   - Verify that pressure and CTD variables are numeric.

4. Select the relevant oceanographic variables:
   - Pressure (dbar)
   - Temperature (°C)
   - Conductivity (mS/cm)
   - Salinity (PSU)
   - Density (kg/m³)
   - Chlorophyll a (µg/l)
   - Oxygen (mg/l)

5. Filter the CTD observations:
   - Exclude measurements with pressure below 0.3 dbar.
   - Handle missing values appropriately.

6. Convert pressure into depth:
   - Use the GSW library (TEOS-10) to convert sea pressure
     in dbar into height in metres.
   - Provide the actual latitude of Station 1 for the calculation.
   - Multiply the calculated height by -1 to obtain
     positive depth values below the sea surface.
   - Store the calculated depth in a new column named Depth_m.
   - Preserve the original pressure measurements.

7. Create depth bins:
   - Round the calculated depth values to the nearest integer.
   - Use the rounded depth values as depth bins in metres.

8. Calculate depth-wise statistics:
   - Group observations by depth bin.
   - Calculate the number of observations (n).
   - Calculate the mean and standard deviation (SD)
     for each selected oceanographic variable.
   - Ignore missing values during statistical calculations.

9. Reshape the statistical dataset:
   - Convert the dataset from wide format to long format.
   - Separate variable names, mean values, and SD values.
   - Prepare the data for plotting.

10. Generate vertical CTD profile plots:
    - Plot depth-binned mean profiles for temperature (°C),
      salinity (PSU), and density (kg m⁻³).
    - Connect the depth-bin means with lines.
    - Add points representing the mean values.
    - Add horizontal error bars representing mean ± SD.
    - Reverse the depth axis so that the surface is at the top
      and increasing depth is displayed downward.

11. Arrange the plots:
    - Create a separate panel for each oceanographic variable.
    - Use independent x-axis scales for different variables.
    - Arrange the panels in two columns.
    - Apply a clean scientific plotting style.

12. Save the final depth-wise statistical dataset as a TSV file.

13. Save the final CTD vertical profile figure as a
    high-resolution PNG image for further analysis and reporting
    out put location : "C:¦Users¦Prana¦Documents¦RV_Alkor_computing¦Plots"
    give PNG file proper names.

14. Generate three physical oceanographic variable combination plots :

    Plot 1: Temperature and Salinity Hovmoller plot
    - Display temperature (°C) and salinity (PSU) against depth (m).
    - Examine the vertical distribution of water temperature and salinity.
    - Identify potential thermocline and halocline layers.

    Plot 2: Temperature and Density Hovmoller plot
    - Display temperature (°C) and density (kg/m³) against depth (m).
    - Examine the relationship between temperature and water density.
    - Identify potential stratification and density gradients.

    Plot 3: Salinity and Density Hovmoller plot
    - Display salinity (PSU) and density (kg/m³) against depth (m).
    - Examine how salinity contributes to changes in seawater density.
    - Identify potential haline stratification.

    Plot 4: Salinity and Depth Hovmoller plot
    - Display salinity (PSU) and depth (m) against each other.
    - Examine the vertical distribution of salinity.
    - Identify potential halocline layers.

   Plot 5: Temperature and Depth Hovmoller plot
    - Display temperature (°C) and depth (m) against each other.
    - Examine the vertical distribution of temperature.
    - Identify potential thermocline layers.

   Plot 6: Density and Depth Hovmoller plot
    - Display density (kg/m³) and depth (m) against each other.
    - Examine the vertical distribution of density.
    - Identify potential density stratification.

    For each combination:
    - Use depth (m) as the vertical axis.
    - Reverse the depth axis so that the surface is at the top.
    - Plot both variables using separate horizontal axes
      because they have different units and numerical ranges.
    - Include clear axis labels, legends, and scientific titles.
    - Use the depth-binned mean values for plotting.
    - Save each plot as a high-resolution PNG image
    - out put location : "C:¦Users¦Prana¦Documents¦RV_Alkor_computing¦Plots"
    -give PNG file proper names.
    - Also save one combined salinity, density, and temperature profile
      with a separate horizontal axis for each variable. Use blue for
      salinity, red for density, green for temperature, and include a legend.

"""
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import gsw

# Load the existing CTD TSV file
ctd_file_path = "C:\\Users\\Prana\\Documents\\RV_Alkor_computing\\Data\\CTD\\Stn_1\\stn_1_ctd.tsv"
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
print(ctd_data.info())

# Identify missing values
missing_values = ctd_data.isnull().sum()
print("Missing values in each column:\n", missing_values)

# Verify that pressure and CTD variables are numeric
print("Data types of the columns:\n", ctd_data.dtypes)

# Convert the necessary columns to numeric
ctd_data["Pressure_dbar"] = pd.to_numeric(ctd_data["Pressure_dbar"], errors="coerce")
ctd_data["Temperature_C"] = pd.to_numeric(ctd_data["Temperature_C"], errors="coerce")
ctd_data["Conductivity_mS_cm"] = pd.to_numeric(ctd_data["Conductivity_mS_cm"], errors="coerce")
ctd_data["Salinity_PSS"] = pd.to_numeric(ctd_data["Salinity_PSS"], errors="coerce")
ctd_data["Density_kg_m3"] = pd.to_numeric(ctd_data["Density_kg_m3"], errors="coerce")
ctd_data["Chlorophyll_a_ug_l"] = pd.to_numeric(ctd_data["Chlorophyll_a_ug_l"], errors="coerce")
ctd_data["Oxygen_mg_l"] = pd.to_numeric(ctd_data["Oxygen_mg_l"], errors="coerce")

# 4. Select the relevant oceanographic variables
relavant_columns = [
    "Pressure_dbar",
    "Temperature_C",
    "Conductivity_mS_cm",
    "Salinity_PSS",
    "Density_kg_m3",
    "Chlorophyll_a_ug_l",
    "Oxygen_mg_l"
]

# Filter the CTD obsrervations
ctd_data_filtered = ctd_data[ctd_data["Pressure_dbar"] >= 0.3].copy()
ctd_data_filtered = ctd_data_filtered.dropna(subset=relavant_columns)

# Convert pressure into depth
ctd_data_filtered["Depth_m"] = -gsw.z_from_p(ctd_data_filtered["Pressure_dbar"], lat=54.333988)

# Create depth bins
ctd_data_filtered["Depth_m"] = ctd_data_filtered["Depth_m"].round().astype(int)

# Calculate depth-wise statistics
depth_stats = ctd_data_filtered.groupby("Depth_m").agg(
    Salinity_PSS=("Salinity_PSS", "mean"),
    Density_kg_m3=("Density_kg_m3", "mean"),
    Temperature_C=("Temperature_C", "mean")
)

# Reshape the statistical dataset
depth_stats_long = depth_stats.reset_index().melt(id_vars="Depth_m", var_name="Variable", value_name="Mean")

# Vertical CTD profile plots
plots_dir = Path(__file__).resolve().parent.parent / "Plots"
plots_dir.mkdir(parents=True, exist_ok=True)

profile_specs = {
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
    "Temperature_C": {
        "title": r"Station 1 Temperature Profile ($^\circ$C)",
        "xlabel": r"Temperature ($^\circ$C)",
        "color": "green",
    },
}

for variable, profile in profile_specs.items():
    variable_data = depth_stats_long[depth_stats_long["Variable"] == variable]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(
        variable_data["Mean"],
        variable_data["Depth_m"],
        color=profile["color"],
        marker="o",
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
    "C:/Users/Prana/Documents/RV_Alkor_computing/Data/depth_wise_statistics.tsv",
    sep="\t",
    index=True,
)

# Generate Hovemoller plots for the spicified variable combinations
