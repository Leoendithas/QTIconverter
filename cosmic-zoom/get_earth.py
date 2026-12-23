"""Nested 'clipmap' of real imagery + elevation centred on Queenstown Gardens, NZ, in an azimuthal
equidistant projection. Sources: ESA WorldCover Sentinel-2 composites, Copernicus GLO-30 DEM, LINZ 0.1 m aerial, LINZ 1 m LiDAR DSM."""
import os, json, re, sys, urllib.request as U, numpy as np, cv2
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="1")
import rasterio
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from concurrent.futures import ThreadPoolExecutor
from pyproj import Transformer
from common import DATA, ROOT
TX, TY = 1258080., 5003622.
LON, LAT = Transformer.from_crs(2193, 4326, always_xy=True).transform(TX, TY)
AE = f"+proj=aeqd +lat_0={LAT} +lon_0={LON} +ellps=GRS80 +units=m"
S2 = "https://esa-worldcover-s2.s3.eu-central-1.amazonaws.com/rgbnir/2021/{a}/ESA_WorldCover_10m_2021_v200_{a}{o}_S2RGBNIR.tif"
DEM = "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{a}_00_{o}_00_DEM/Copernicus_DSM_COG_10_{a}_00_{o}_00_DEM.tif"
NZI, NZE = "https://nz-imagery.s3.ap-southeast-2.amazonaws.com/", "https://nz-elevation.s3.ap-southeast-2.amazonaws.com/"
def level(half, n, urls, bands, resamp=Resampling.average):
    res = 2*half/n; T = from_origin(-half, half, res, res); out = np.full((bands, n, n), np.nan, np.float32)
    def one(u):
        try:
            with rasterio.open(u) as d:
                b = transform_bounds(AE, d.crs, -half, -half, half, half, densify_pts=41)
                if b[2] < b[0]: b = (b[0], b[1], b[2]+360, b[3])   # crosses the antimeridian
                l, r = max(b[0], d.bounds.left), min(b[2], d.bounds.right); bo, t = max(b[1], d.bounds.bottom), min(b[3], d.bounds.top)
                if l >= r or bo >= t: return
                w = from_bounds(l, bo, r, t, d.transform)
                px = d.res[0]*(111000*(np.cos(np.radians(LAT)) if d.crs.is_geographic else 1) if d.crs.is_geographic else 1)
                f = max(1, res/px); sh = (bands, max(1, int(w.height/f)), max(1, int(w.width/f)))
                a = d.read(list(range(1, bands+1)), window=w, out_shape=sh, resampling=resamp, masked=True, boundless=False).astype(np.float32).filled(np.nan)
                if bands == 3: a[:, (a == 0).all(0)] = np.nan
                st = rasterio.transform.from_bounds(l, bo, r, t, sh[2], sh[1])
            o = np.full((bands, n, n), np.nan, np.float32)
            reproject(a, o, src_transform=st, src_crs=d.crs, dst_transform=T, dst_crs=AE, src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)
            return o
        except rasterio.errors.RasterioIOError as e:
            if '404' not in str(e) and 'not exist' not in str(e): print("ERR", u, e)
    with ThreadPoolExecutor(10) as ex:
        for i in range(0, len(urls), 10):
            for o in ex.map(one, urls[i:i+10]):
                if o is not None: m = ~np.isnan(o); out[m] = o[m]
    return out
def deg_tiles(half, step, fmt):
    b = transform_bounds(AE, 4326, -half, -half, half, half, densify_pts=41); L = []
    lon0, lon1 = b[0], b[2] if b[2] > b[0] else 180
    for la in range(int(np.floor(b[1]/step)*step), int(np.ceil(b[3])), step):
        for lo in range(int(np.floor(lon0/step)*step), min(180, int(np.ceil(lon1))), step):
            L.append(fmt.format(a=f"{'S' if la<0 else 'N'}{abs(la):02d}", o=f"{'E' if lo>=0 else 'W'}{abs(lo):03d}"))
    return L
def nz(base, prefix, pad=0):
    s = U.urlopen(f"{base}?list-type=2&prefix={prefix}&max-keys=1000").read().decode(); return [base+k for k in re.findall('<Key>([^<]*tiff)<', s)]
def nzb(half):
    q = json.load(open(f"{ROOT}/q21.json")); p = NZI+"otago/queenstown_2021_0.1m/rgb/2193/"; h = half*1.1
    return [p+n for n, b, *_ in q if b[0] < TX+h and b[2] > TX-h and b[1] < TY+h and b[3] > TY-h]
if __name__ == "__main__":
    print(LON, LAT); N = 4096; what = sys.argv[1]; only = [float(x) for x in sys.argv[2:]]
    if what == "s2":
        for h, n in ((1024e3, 4096), (256e3, 4096), (64e3, 4096), (16e3, 4096)):
            if only and h not in only: continue
            a = level(h, n, deg_tiles(h, 1, S2), 3); np.save(f"{DATA}/s2_{int(h)}.npy", a); print("s2", h, np.isfinite(a).mean(), np.nanpercentile(a, [2, 50, 98]), flush=True)
    if what == "dem":
        for h, n in ((1024e3, 2048), (256e3, 4096), (64e3, 4096), (16e3, 2048)):
            if only and h not in only: continue
            a = level(h, n, deg_tiles(h, 1, DEM), 1)[0]; np.save(f"{DATA}/dem_{int(h)}.npy", a); print("dem", h, np.nanmax(a), flush=True)
    if what == "linz":
        U4 = nz(NZE, "otago/queenstown_2021/dsm_1m/2193/")
        for h, n in ((4e3, 4096), (1e3, 2048), (256., 512)):
            a = level(h, n, U4, 1)[0]; a[a < -100] = np.nan; np.save(f"{DATA}/dsm_{int(h)}.npy", a); print("dsm", h, np.nanmin(a), np.nanmax(a), np.isfinite(a).mean(), flush=True)
        for h in (4e3, 1e3, 256.):
            a = level(h, N, nzb(h), 3); np.save(f"{DATA}/linz_{int(h)}.npy", a); print("linz", h, np.isfinite(a).mean(), flush=True)
