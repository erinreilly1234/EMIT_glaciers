# Load required libraries
import sys
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import geopandas as gpd

# Set path to EMIT data (.nc file) and the helper module
emit_fp = "/Volumes/External/Glaciers/00_data/EMIT/09_Everest/EMIT_L2A_RFL_001_20241215T080720_2435005_004.nc"
modules_path = "/Volumes/External/Glaciers/EMIT-Data-Resources/python/modules"
sys.path.append(modules_path)

# Import EMIT tools for loading and orthorectifying the dataset
from emit_tools import emit_xarray

# Path to shapefile with sampling points (Point or MultiPoint geometries)
shapefile_fp = "/Volumes/External/Glaciers/00_data/glacier_cross_section_points.shp"

# Load the EMIT dataset and apply orthorectification (map to lat/lon grid)
ds = emit_xarray(emit_fp, ortho=True)

# Mask out wavelengths flagged as bad (replace with NaN)
ds['reflectance'].data[:, :, ds['good_wavelengths'].data == 0] = np.nan

# Select RGB bands by nearest match to 650nm (R), 560nm (G), and 470nm (B)
rgb = ds["reflectance"].sel(wavelengths=[650, 560, 470], method="nearest")
# Rearrange dimensions to (latitude, longitude, wavelength) for plotting
rgb = rgb.transpose("latitude", "longitude", "wavelengths").data
# Clip values between 0–1 to prevent oversaturation in plot
rgb = np.clip(rgb, 0, 1)

# Define extent of image in geographic coordinates (lon/lat) for plotting
extent = [
    float(np.nanmin(ds["longitude"])), float(np.nanmax(ds["longitude"])),
    float(np.nanmin(ds["latitude"])), float(np.nanmax(ds["latitude"]))
]

# Create figure for RGB image
plt.figure(figsize=(8, 8))
plt.imshow(rgb, origin="upper", extent=extent)
plt.title("EMIT RGB (650/560/470 nm, orthorectified)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.axis("on")

# Load shapefile as GeoDataFrame
gdf = gpd.read_file(shapefile_fp)

# Ensure CRS is WGS84 (EPSG:4326), which matches EMIT data
if gdf.crs is None:
    gdf = gdf.set_crs(epsg=4326, allow_override=True)
elif gdf.crs.to_epsg() != 4326:
    gdf = gdf.to_crs(epsg=4326)

# Convert any MultiPoint geometries into separate Point rows
if any(gdf.geometry.type.str.contains("MultiPoint", case=False)):
    gdf = gdf.explode(index_parts=False).reset_index(drop=True)

# Keep only Point geometries
gdf = gdf[gdf.geometry.type.str.contains("Point", case=False)].copy()

# Sort points by the "id" column (ascending)
gdf = gdf.sort_values("id").reset_index(drop=True)

# Use "id" values as labels
labels = gdf["id"].astype(str).tolist()


# Extract point coordinates
pt_lons = gdf.geometry.x.values
pt_lats = gdf.geometry.y.values

# Zoom extent: bounding box around points, with a small margin
buffer = 0.002  # ~200 meters; adjust as needed
pt_extent = [
    pt_lons.min() - buffer, pt_lons.max() + buffer,
    pt_lats.min() - buffer, pt_lats.max() + buffer
]


# Generate a list of colors (cycling through 10)
cmap = plt.get_cmap("tab20")
colors = [cmap(i % 20) for i in range(len(gdf))]

# Plot points on RGB image with labels
for i, (x, y) in enumerate(zip(pt_lons, pt_lats)):
    plt.scatter(x, y, s=50, color=colors[i], marker="o", edgecolor="k", linewidth=0.7, zorder=3)
    plt.text(x, y, f" {labels[i]}", color="white", fontsize=8, weight="bold", zorder=4)


plt.xlim(pt_extent[0], pt_extent[1])  # zoom in horizontally
plt.ylim(pt_extent[2], pt_extent[3])
plt.show()

# === Plot Reflectance Spectra for Each Point === #

# Get wavelength values from dataset
wavelengths = ds["wavelengths"].values

# Create a new figure for the spectral plots
plt.figure(figsize=(8.5, 5))

# Loop through each point
for i, (x, y) in enumerate(zip(pt_lons, pt_lats)):
    # Extract the reflectance spectrum at the nearest pixel to each point
    pixel_data = ds.sel(latitude=y, longitude=x, method="nearest")
    refl = np.array(pixel_data["reflectance"].values, dtype=float)

    # If reflectance is 2D (which shouldn't be), flatten it
    if refl.ndim > 1:
        refl = np.squeeze(refl)

    # Plot the reflectance vs. wavelength
    plt.plot(wavelengths, refl, label=labels[i], color=colors[i], linewidth=1.8)

# Add plot titles and labels
plt.title("Reflectance Spectra at Point Locations")
plt.xlabel("Wavelength (nm)")
plt.ylabel("Reflectance")
plt.grid(True, alpha=0.3)
plt.ylim(0, .1)
plt.xlim(2000,2500)
plt.legend(frameon=False, ncol=2)
plt.tight_layout()
plt.show()
