#!/usr/bin/env python3
"""
Convert an EnMAP GeoTIFF (+ optional XML metadata) to ENVI format (.hdr + binary).

Requirements:
  - GDAL (Python bindings): pip install GDAL
    (Tip: On macOS, installing via Homebrew or conda-forge is often easier.)

Usage:
  python enmap_tiff_to_envi.py \
      --tif /Users/erinreilly/Downloads/ENMAP01-____L2A-DT0000110686_20250109T062845Z_015_V010502_20250112T102333Z-SPECTRAL_IMAGE_COG.tiff \
      --xml /Users/erinreilly/Downloads/ENMAP01-____L2A-DT0000110686_20250109T062845Z_015_V010502_20250112T102333Z-METADATA.xml \
      --out /Volumes/External/EnMAP/ENMAP01-____L2A-DT0000110686_20250109T062845Z_015_V010502_20250112T102333Z.envi \
      --interleave BIL

Notes:
  - The ENVI driver produces two files: output.envi (binary) and output.envi.hdr (header).
  - If --xml is omitted, conversion still works and preserves all TIFF-internal metadata.
  - The script tries to extract wavelengths/FWHM/band names from the XML if present.
  - Interleave can be BSQ (default), BIL, or BIP.
"""

import argparse
import os
import sys
import re
import xml.etree.ElementTree as ET

from osgeo import gdal


def parse_enmap_xml(xml_path):
    """
    Attempt to read wavelengths, fwhm, and band names from EnMAP XML.

    Returns a dict of ENVI header-compatible metadata strings, e.g.:
        {
            "wavelength": "{0.4000, 0.4050, ...}",
            "fwhm": "{0.0100, 0.0100, ...}",
            "band_names": "{Band 1, Band 2, ...}",
            "wavelength_units": "Micrometers"
        }

    This is robust to a few common EnMAP XML schema variations. If fields
    are not found, they are omitted.
    """
    md = {}
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as e:
        print(f"Warning: could not parse XML '{xml_path}': {e}", file=sys.stderr)
        return md

    # Helper: find all text values by tag name (case-insensitive, any namespace)
    def find_all_text(tag_names):
        vals = []
        tags_lower = {t.lower() for t in tag_names}
        for elem in root.iter():
            if elem.tag.lower().split('}')[-1] in tags_lower:
                if elem.text and elem.text.strip():
                    vals.append(elem.text.strip())
        return vals

    # Common EnMAP metadata fields vary by product/processor versions.
    # We try multiple plausible tag names.
    wl_candidates = ["wavelength", "wavelengths", "spectralbandcenter", "centerwavelength"]
    fwhm_candidates = ["fwhm", "bandwidth", "spectralbandwidth"]
    name_candidates = ["bandname", "bandnames", "spectralbandname"]

    def parse_numeric_list(txt):
        # Accept space, comma, semicolon separated; tolerate brackets/braces
        clean = re.sub(r"[\[\]\{\}]", "", txt)
        parts = re.split(r"[,\s;]+", clean.strip())
        nums = []
        for p in parts:
            if p == "":
                continue
            try:
                nums.append(float(p))
            except ValueError:
                # Ignore stray text
                pass
        return nums

    # Try wavelengths
    wl_texts = find_all_text(wl_candidates)
    wavelengths = []
    for t in wl_texts:
        vals = parse_numeric_list(t)
        if len(vals) > len(wavelengths):
            wavelengths = vals

    # Try FWHM
    fwhm_texts = find_all_text(fwhm_candidates)
    fwhm = []
    for t in fwhm_texts:
        vals = parse_numeric_list(t)
        if len(vals) > len(fwhm):
            fwhm = vals

    # Try band names (keep strings, split tolerant)
    name_texts = find_all_text(name_candidates)
    band_names = []
    for t in name_texts:
        # Split on comma/semicolon or collapse consecutive whitespace
        if "," in t or ";" in t:
            parts = re.split(r"[,;]+", t)
            band_names = [p.strip() for p in parts if p.strip()]
        else:
            parts = re.split(r"\s{2,}", t.strip())
            if len(parts) > 1:
                band_names = [p.strip() for p in parts if p.strip()]
        if band_names:
            break

    # Compose ENVI-style lists
    if wavelengths:
        md["wavelength"] = "{" + ", ".join(f"{v:.6f}" for v in wavelengths) + "}"
        # EnMAP wavelengths are typically given in micrometers; if you know it's nm, convert here.
        md["wavelength_units"] = "Micrometers"
    if fwhm:
        md["fwhm"] = "{" + ", ".join(f"{v:.6f}" for v in fwhm) + "}"
    if band_names:
        md["band names"] = "{" + ", ".join(band_names) + "}"

    return md


def convert_to_envi(tif_path, out_path, interleave="BSQ", xml_path=None):
    if not os.path.isfile(tif_path):
        raise FileNotFoundError(f"Input TIFF not found: {tif_path}")

    # Ensure output directory exists
    out_dir = os.path.dirname(os.path.abspath(out_path)) or "."
    os.makedirs(out_dir, exist_ok=True)

    # GDAL open
    src_ds = gdal.Open(tif_path, gdal.GA_ReadOnly)
    if src_ds is None:
        raise RuntimeError(f"GDAL failed to open input: {tif_path}")

    # Parse XML metadata first (if provided)
    extra_md = {}
    if xml_path and os.path.isfile(xml_path):
        extra_md = parse_enmap_xml(xml_path)

    # Translate to ENVI
    interleave = interleave.upper()
    if interleave not in ("BSQ", "BIL", "BIP"):
        raise ValueError("interleave must be one of: BSQ, BIL, BIP")

    creation_opts = [f"INTERLEAVE={interleave}"]

    dst_ds = gdal.Translate(
        destName=out_path,
        srcDS=src_ds,
        format="ENVI",
        creationOptions=creation_opts
    )

    # If we parsed spectral metadata, inject into header
    if extra_md:
        dst_ds.SetMetadata(extra_md)
        dst_ds.FlushCache()

    if dst_ds is None:
        raise RuntimeError("gdal.Translate failed to create ENVI output.")

    # Optionally enrich header with spectral metadata from XML
    if xml_path and os.path.isfile(xml_path):
        md = parse_enmap_xml(xml_path)
        if md:
            # Write dataset-level metadata; ENVI driver maps keys like 'wavelength', 'fwhm'
            # into the .hdr text
            existing = dst_ds.GetMetadata()
            existing.update(md)
            dst_ds.SetMetadata(existing)

            # If we also have band names and they match band count, set per-band names
            if "band names" in md:
                # ENVI header "band names" is written as a single list at dataset level.
                # For good measure, also set GDALDescription on each band.
                band_names = [b.strip() for b in md["band names"].strip("{}").split(",")]
                band_names = [b for b in band_names if b]
                if len(band_names) == dst_ds.RasterCount:
                    for i, name in enumerate(band_names, start=1):
                        band = dst_ds.GetRasterBand(i)
                        band.SetDescription(name)

    # Flush and close
    dst_ds = None
    src_ds = None

    hdr_path = out_path + ".hdr" if not out_path.lower().endswith(".hdr") else out_path
    print("Done.")
    print(f"Binary: {out_path}")
    print(f"Header: {hdr_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert EnMAP GeoTIFF (+XML) to ENVI format.")
    parser.add_argument("--tif", required=True, help="Path to EnMAP GeoTIFF input.")
    parser.add_argument("--xml", help="Path to EnMAP XML metadata (optional).")
    parser.add_argument("--out", required=True, help="Output ENVI base path, e.g., /path/to/output.envi")
    parser.add_argument("--interleave", default="BSQ", choices=["BSQ", "BIL", "BIP"], help="ENVI interleave (default: BSQ)")

    args = parser.parse_args()
    convert_to_envi(args.tif, args.out, interleave=args.interleave, xml_path=args.xml)


if __name__ == "__main__":
    main()
