'''
Develop a Python workflow to load the RAMSES spectral dataset and plot Wavelength vs Intensity.

Input file:
"C:¦Users¦Prana¦Documents¦RV_Alkor_computing¦Data¦RAMSES¦Stn_1¦ramses_data_stn_1.tsv"

Essential libraries:
- pandas: Load, inspect, clean, and manipulate tabular data.
- numpy: Perform numerical operations.
- matplotlib.pyplot: Create and customise scientific plots.
- seaborn: Create statistical plots and separate panels (faceting).
- pathlib: Manage file paths.

Workflow:

1. Import all essential Python libraries.
2. Load the provided TSV file using pandas with tab-separated parsing (sep='\t'). Handle the Windows file path correctly using pathlib or a raw string.
3. Inspect the dataset, including its structure, column names, data types, and missing values.
4. Identify the relevant columns: Wavelength, Intensity, and depth_group.
5. Check for missing or invalid values and handle them appropriately without modifying the original dataset.
6. Create a new wavelength_bin column by rounding Wavelength values to the nearest integer.
7. Group the observations by depth_group and wavelength_bin.
8. Calculate the mean Intensity for each wavelength bin within each depth group, excluding missing intensity values.
9. Plot Wavelength on the x-axis and Mean Intensity on the y-axis.
10. Connect mean intensity values with lines without point markers.
11. Create separate plot panels for each depth_group using faceting.
12. Set figure dimensions using fig = plt.figure(figsize=(7,7)).
13. Add appropriate axis labels, descriptive plot titles, depth group labels, and a clean scientific visualisation theme.
14. Ensure the final figure is clear, readable, and suitable for scientific publication or reporting.
15. Save the final figure as a high-resolution PNG file (300 dpi) in the same directory as the input dataset.

Write clean, well-commented Python code. Explain the purpose of each major processing and plotting step. Preserve the original dataset.
'''

from altair import Step
from typing import final

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Step 1: Define the file path using pathlib for better cross-platform compatibility
file_path = Path(r"C:\Users\Prana\Documents\RV_Alkor_computing\Data\RAMSES\Stn_1\ramses_data_stn_1.tsv")

# Step 2: Load the TSV file into a pandas DATAFRAME
df = pd.read_csv(file_path, sep='\t')

# Step 3: Inspect the dataset
print("Dataset Structure:\n",df.info())
print("\nColumn Names:\n",df.columns.tolist())

# Step 4: Identify relevant columns
wavelength = 'wavelength'
intensity = 'Intensity'
depth_group = 'depth_group'

# Step 5: Check for missing or invalid values
missing_values = df.isnull().sum()
print("\nMissing Values:\n", missing_values)

# Step 6: Create a new wavelength_bin column by rounding Wavelength values to the nearest integer.
df['wavelength_bin']=df['wavelength_bin'] = df[wavelength].round().astype(int)

# Step 7: Group the observations by depth_group and wavelength_bin
grouped_df = df.groupby([depth_group, 'wavelength_bin'])[intensity].mean().reset_index()

# Step 8:  Calculate the mean Intensity for each wavelength bin within each depth group, excluding missing intensity values

# groupy and mean function already did this step in step 7, so we can plot directly from grouped_df

# Step 9: Use consistent colours for each depth group in both figures.
sns.set_theme(style="whitegrid")
palette = {
    "air-0m": "red",
    "mid-5m": "blue",
    "surface": "darkgreen",
}

# Step 10: Plot each depth group in its own panel.
g = sns.FacetGrid(grouped_df, col=depth_group, col_wrap=2, height=3.5, sharey=True)
g.map_dataframe(
    sns.lineplot,
    x="wavelength_bin",
    y=intensity,
    hue=depth_group,
    palette=palette,
    legend=False,
)
g.set_axis_labels("Wavelength (nm)", "Mean Intensity")
g.set_titles(col_template="{col_name}")
g.figure.set_size_inches(7, 7)
g.figure.suptitle("Mean RAMSES spectrum by depth group", y=0.99)
g.figure.tight_layout(rect=(0, 0, 1, 0.95))

# Step 11: Plot all three depth groups together for direct comparison.
overlay_fig, overlay_ax = plt.subplots(figsize=(7, 7))
sns.lineplot(
    data=grouped_df,
    x="wavelength_bin",
    y=intensity,
    hue=depth_group,
    hue_order=list(palette),
    palette=palette,
    ax=overlay_ax,
)
overlay_ax.set(
    xlabel="Wavelength (nm)",
    ylabel="Mean Intensity",
    title="Mean RAMSES spectrum across depth groups",
)
overlay_ax.legend(title="Depth group")
overlay_fig.tight_layout()

# Step 12: Save both figures as high-resolution PNGs in the Plots directory.
output_dir = Path(r"C:\Users\Prana\Documents\RV_Alkor_computing\Plots")
g.figure.savefig(output_dir / "PAR_plot.png", dpi=300)
overlay_fig.savefig(output_dir / "PAR_plot_all_depths.png", dpi=300)

plt.show()



