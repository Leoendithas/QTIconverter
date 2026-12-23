# Cosmic zoom

A continuous 81-second camera flight from the cosmic web (10^25 m) to a quark (10^-17 m).

| Script | Scene | Method |
|---|---|---|
| `sim_universe.py` | dataset | 256^3-particle particle-mesh N-body simulation |
| `get_earth.py`, `build_earth.py` | dataset | nested real imagery + elevation, 1024 km down to 256 m |
| `r_cosmos.py`, `galaxy.py`, `sky.py` | cosmic web, galaxies, Milky Way, Sun | numba HDR particle splatting and volume ray-marching |
| `r_planets.py` | Saturn, Jupiter | analytic ray-tracing, ring scattering and shadows |
| `r_earth.py` | Moon to Queenstown Gardens, NZ | curved-heightfield ray-marcher with atmosphere |
| `bl_leaf.py`, `bl_cell.py`, `bl_dna.py` | leaf, plant cell, DNA | Blender Cycles (`bpy`) |
| `r_quantum.py` | atom, nucleus, proton, quarks | numba volume ray-marcher |
| `timeline.py`, `post.py`, `assemble.py`, `score.py` | edit | grade, dissolves, captions, encode, synthesised score |

Requires Python 3.13 with `bpy numba scipy pillow rasterio pyproj opencv-python-headless OpenEXR pymol-open-source-whl`, and ffmpeg.
Set `CZ_WORK` to a scratch folder with ~40 GB free, `CZ_SCALE=0.3` for quick previews; every renderer takes `start stop step` and resumes.
Planet, sky and font files come from the npm packages `astraeus`, `astraeus-data`, `three-globe`, `earth-visualization`, `d3-celestial` and
`@fontsource/inter`, unpacked under `$CZ_WORK/npm`. `q21.json` (bounds of the LINZ tiles) and `aus.npy` (Australasia mosaic) come from
`prep_tiles.py` and `prep_aus.py`; `dna.pdb` is written by PyMOL's `fnab` (B-form DNA).

## What is real and what is not
Real: terrain, imagery, star positions, Milky Way sky, planet maps, B-DNA geometry, relative scale readout.
Simulated or modelled: large-scale structure, the Milky Way seen from outside, leaf and cell interiors.
Symbolic: colours below the wavelength of light; the electron cloud, nucleons, flux tubes and quarks.
Compressed: distances between planets, and the atom-to-nucleus size ratio on screen.

## Credits
LINZ aerial imagery and elevation (CC BY 4.0); ESA WorldCover / Copernicus Sentinel-2 2021; Copernicus GLO-30 DEM; NASA Blue Marble and LROC;
Solar System Scope planet maps (CC BY 4.0); Milky Way panorama by Kevinmloch from ESA/Gaia/DPAC (CC BY-SA 4.0); d3-celestial star catalogue.
