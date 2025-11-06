# save as enmap_extract_spectral.py, then: python enmap_extract_spectral.py /path/scene_MTD.xml
import sys, xml.etree.ElementTree as ET

if len(sys.argv) < 2:
    print("Usage: python enmap_extract_spectral.py <path_to_MTD.xml>")
    sys.exit(1)

xml_path = sys.argv[1]
root = ET.parse(xml_path).getroot()

# Namespace-agnostic search (handles any XML prefix)
cw_elems   = root.findall(".//{*}wavelengthCenterOfBand")
fwhm_elems = root.findall(".//{*}FWHMOfBand")

cw   = [float(x.text) for x in cw_elems]
fwhm = [float(x.text) for x in fwhm_elems]

if not cw or not fwhm or len(cw) != len(fwhm):
    raise RuntimeError("Could not find matching wavelength/FWHM arrays in the XML.")

fmt = lambda arr: ", ".join(f"{v:.2f}" for v in arr)

print("wavelength units = Nanometers")
print(f"wavelength = {{ {fmt(cw)} }}")
print(f"fwhm = {{ {fmt(fwhm)} }}")
print(f"\n# bands detected: {len(cw)}")
