"""
star_mask.py -- mask bright stars out of the coadd-derived cutouts using the Legacy Surveys MASKBITS.

Why this works at pixel level: every brick has a  legacysurvey-<brick>-maskbits.fits.fz  image on the same
pixel grid as its image coadds. For each cutout in an HDF5 chunk file we re-read exactly the bricks that
were used to build it (they are recorded in the `band_sources` dataset), sample the maskbits at the cutout's
pixel centres (NEAREST neighbour -- bit fields must never be interpolated), turn the selected bits into a
boolean star mask, and fill the masked pixels in the images.

What the bits do (DR11, https://d.legacysurvey.org/dr11/bitmasks):
    1 BRIGHT   circle around Gaia/Tycho stars with G < 13   (half the radius-magnitude locus)
    11 MEDIUM  circle around Gaia stars with G < 16         (twice the BRIGHT radius)
    2-4 SATUR_G/R/Z   saturated pixels (star cores, bleed trails)
    12 GALAXY  the SGA large galaxy itself  -> used as PROTECTION, never as a mask
Faint stars (G > 16) are NOT flagged by any maskbit, so on top of the maskbits the SGA per-group TRACTOR catalogue
(<group>-tractor.fits, found through each galaxy's group_name/region) is used to paint a disc over every star:
    * Gaia-confirmed stars (REF_CAT Gaia/Tycho with a significant parallax or proper motion)  -- safest
    * optionally TYPE=PSF sources with no Gaia match (catches fainter stars; excluded near the galaxy centre and
      inside the GALAXY region so compact nuclei / HII regions are not masked)
    disc radius = r_min + slope * (mag_limit - mag), capped at r_max  (all adjustable: StarParams)

Public API
    DEFAULT_STAR_BITS, MASKBITS
    StarParams                              Tractor star-disc settings (None = maskbits only)
    load_sample(in_dir, n, ...)             random galaxies + images + raw maskbits, for the preview
    derive_mask(raw, bits, grow, protect)   raw maskbits (W, W) -> bool star mask
    final_mask(raw, stars, ...)             maskbits mask OR Tractor star discs
    apply_star_mask(img, mask, fill)        (3, W, W) images -> masked copy
    MaskPreview(sample, sdss_rgb_fn)        interactive notebook widget
    sample_stats(sample, ...)               how many galaxies are affected, and how badly
    mask_folder(in_dir, out_dir, ...)       write a masked copy of a whole bin folder (same file names)
"""
import dataclasses
import glob
import json
import multiprocessing as mp
import os
import re
import time
from collections import defaultdict

import numpy as np

MASKBITS = {"NPRIMARY": 0, "BRIGHT": 1, "SATUR_G": 2, "SATUR_R": 3, "SATUR_Z": 4,
            "ALLMASK_G": 5, "ALLMASK_R": 6, "ALLMASK_Z": 7, "WISEM1": 8, "WISEM2": 9,
            "BAILOUT": 10, "MEDIUM": 11, "GALAXY": 12, "CLUSTER": 13, "SATUR_I": 14,
            "ALLMASK_I": 15, "SUB_BLOB": 16, "RESOLVED": 17, "MCLOUDS": 18, "WISE_GAIA": 19}
DEFAULT_STAR_BITS = ("BRIGHT", "MEDIUM", "SATUR_G", "SATUR_R", "SATUR_Z")
GALAXY_BIT = 1 << MASKBITS["GALAXY"]
TRACTOR_TEMPLATE = "/dvs_ro/cfs/cdirs/cosmo/data/sga/2025/data/dr11-{region}/{g3}/{group}/SGA2025_{group}-tractor.fits"
GAIA_REFS = ("G2", "G3", "GE", "T2")           # Gaia DR2 / DR3 / EDR3, Tycho-2 reference sources


@dataclasses.dataclass
class StarParams:
    """Tractor star masking. mag = 22.5 - 2.5 log10(brightest of FLUX_G/R/Z) (observed, not extinction-corrected).
    mag_limit  mask stars brighter than this;  disc radius r = r_min + slope * (mag_limit - mag), capped at r_max
               (r_min, slope, r_max in arcsec, slope in arcsec/mag)
    gaia       mask Gaia-confirmed stars (parallax or proper motion >= gaia_sig sigma)
    psf        also mask TYPE=PSF sources WITHOUT a Gaia match, except within psf_protect_arcsec of the cutout
               centre and inside the maskbits GALAXY region
    mask_in_galaxy  allow Gaia-confirmed star discs inside the GALAXY region (a foreground star on the galaxy)"""
    mag_limit: float = 21.5
    r_min: float = 1.5
    slope: float = 0.5
    r_max: float = 12.0
    gaia: bool = True
    gaia_sig: float = 3.0
    psf: bool = True
    psf_protect_arcsec: float = 3.0
    mask_in_galaxy: bool = True
_WCS_KEYS = ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1",
             "CD2_2", "CDELT1", "CDELT2", "CUNIT1", "CUNIT2", "LONPOLE", "LATPOLE", "RADESYS", "EQUINOX")


def bits_to_int(names):
    return int(sum(1 << MASKBITS[n] for n in names))


def _decode(x):
    return x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x)


# --------------------------------------------------------------------------- reading maskbits
def _fast_wcs(hdr):
    from astropy.io import fits as afits
    from astropy.wcs import WCS
    h = afits.Header()
    h["NAXIS"] = 2
    for k in _WCS_KEYS:
        try:
            h[k] = hdr[k]
        except (KeyError, ValueError):
            pass
    return WCS(h)


def mask_path_for(image_path):
    """.../<brick>/legacysurvey-<brick>-image-r.fits.fz -> .../<brick>/legacysurvey-<brick>-maskbits.fits.fz"""
    d = os.path.dirname(image_path)
    brick = os.path.basename(d)
    base = os.path.join(d, f"legacysurvey-{brick}-maskbits.fits")
    return base + ".fz" if os.path.exists(base + ".fz") or not os.path.exists(base) else base


def layers_from_band_sources(s):
    """band_sources string 'g|r|z' with 'primary;neighbour;...' inside each band -> list of image paths for
    ONE band (r preferred), primary first. These are the exact bricks the cutout was composited from."""
    bands = _decode(s).split("|")
    for i in (1, 0, 2):
        if i < len(bands) and bands[i].strip():
            return [p for p in bands[i].split(";") if p]
    return []


def _open_mask(path, cache):
    if path in cache:
        return cache[path]
    import fitsio
    out = None
    for fn in (path, path[:-3] if path.endswith(".fz") else path + ".fz"):
        try:
            f = fitsio.FITS(fn)
            hdu = f[1] if fn.endswith(".fz") else f[0]
            ny, nx = hdu.get_dims()
            out = (f, hdu, _fast_wcs(hdu.read_header()), (ny, nx))
            break
        except Exception:
            continue
    cache[path] = out
    return out


def _sample_nearest(hdu, shape, fx, fy):
    """Nearest-neighbour read of an integer image at flat float pixel coordinates -> (values uint16, inside)."""
    ny, nx = shape
    with np.errstate(invalid="ignore"):
        inside = (np.isfinite(fx) & np.isfinite(fy) & (fx >= -0.5) & (fx < nx - 0.5)
                  & (fy >= -0.5) & (fy < ny - 0.5))
    vals = np.zeros(fx.size, np.uint16)
    if not inside.any():
        return vals, inside
    ix = np.floor(fx[inside] + 0.5).astype(np.int64).clip(0, nx - 1)
    iy = np.floor(fy[inside] + 0.5).astype(np.int64).clip(0, ny - 1)
    x0, x1, y0, y1 = ix.min(), ix.max() + 1, iy.min(), iy.max() + 1
    sub = np.asarray(hdu[int(y0):int(y1), int(x0):int(x1)])
    vals[inside] = sub[iy - y0, ix - x0].astype(np.int64).astype(np.uint16)
    return vals, inside


def raw_maskbits(ra, dec, image_paths, width, pixscale, cache):
    """Raw MASKBITS (width, width) uint16 on the cutout grid, plus the fraction of pixels covered by a mask file.
    The grid is the PRIMARY brick's pixel axes, identical to build_from_coadds.resample_cutout; neighbour bricks
    (when the cutout was composited from several) fill pixels the primary does not cover, by sky position."""
    out = np.zeros(width * width, np.uint16)
    filled = np.zeros(width * width, bool)
    prim, world, grid = None, None, None
    for li, ip in enumerate(image_paths):
        m = _open_mask(mask_path_for(ip), cache)
        if m is None:
            continue
        _, hdu, wcs, shape = m
        if li == 0 or prim is None:
            cx, cy = wcs.all_world2pix(float(ra), float(dec), 0)
            native = float(np.sqrt(abs(np.linalg.det(np.asarray(wcs.pixel_scale_matrix)))) * 3600.0) \
                if hasattr(wcs, "pixel_scale_matrix") else float(pixscale)
            step = float(pixscale) / native
            off = (np.arange(width) - (width - 1) / 2.0) * step
            xx, yy = np.meshgrid(cx + off, cy + off)
            fx, fy = xx.ravel(), yy.ravel()
            prim = wcs
            grid = (wcs, cx, cy, step)
            lfx, lfy = fx, fy
        else:
            if world is None:
                wr, wd = prim.all_pix2world(fx, fy, 0)
                world = (np.asarray(wr, float), np.asarray(wd, float))
            todo = np.flatnonzero(~filled)
            if todo.size == 0:
                break
            lfx = np.full(fx.size, np.nan); lfy = np.full(fx.size, np.nan)
            a, b = wcs.all_world2pix(world[0][todo], world[1][todo], 0)
            lfx[todo], lfy[todo] = a, b
        vals, inside = _sample_nearest(hdu, shape, lfx, lfy)
        take = inside & ~filled
        out[take] = vals[take]
        filled |= take
    return out.reshape(width, width), float(filled.mean()), grid


# --------------------------------------------------------------------------- tractor stars
def tractor_path(group, region, dec, template=TRACTOR_TEMPLATE):
    """Existing SGA tractor catalogue for this galaxy's group, or None. region: 1 south, 2 north, 3 both."""
    code = int(region)
    order = {1: ("south",), 2: ("north",)}.get(code) or (
        ("south", "north") if float(dec) < 0 else ("north", "south"))
    g = _decode(group).strip()
    for r in order:
        p = template.format(region=r, g3=g[:3], group=g)
        if os.path.exists(p):
            return p
    return None


def _read_tractor(path):
    """Read the columns needed for star selection (case-insensitive names) -> dict of arrays, or None."""
    import fitsio
    want = ["ra", "dec", "type", "ref_cat", "flux_g", "flux_r", "flux_z", "parallax", "parallax_ivar",
            "pmra", "pmra_ivar", "pmdec", "pmdec_ivar", "brick_primary"]
    try:
        with fitsio.FITS(path) as F:
            hdu = F[1]
            names = {c.lower(): c for c in hdu.get_colnames()}
            d = hdu.read(columns=[names[c] for c in want if c in names])
    except Exception as e:
        print(f"WARNING: could not read tractor file {path}: {type(e).__name__}: {e}")
        return None
    low = {c.lower(): c for c in d.dtype.names}

    def get(k):
        return np.asarray(d[low[k]]) if k in low else None

    def num(k):
        return np.nan_to_num(get(k).astype(float), nan=0.0)

    if get("ra") is None or get("dec") is None:
        return None
    n = len(d)
    fl = [num(k) for k in ("flux_g", "flux_r", "flux_z") if get(k) is not None]
    flux = np.max(fl, axis=0) if fl else np.zeros(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = np.where(flux > 0, 22.5 - 2.5 * np.log10(flux), np.inf)
    ref = np.array([_decode(x).strip() for x in get("ref_cat")]) if get("ref_cat") is not None else np.full(n, "")
    typ = np.array([_decode(x).strip() for x in get("type")]) if get("type") is not None else np.full(n, "")
    gaia = np.isin(ref, GAIA_REFS)
    if get("pmra") is not None and get("parallax") is not None:
        pm = np.sqrt(num("pmra") ** 2 * num("pmra_ivar") + num("pmdec") ** 2 * num("pmdec_ivar"))
        plx = num("parallax") * np.sqrt(np.clip(num("parallax_ivar"), 0, None))
        sig = np.maximum(pm, plx)
    else:
        sig = np.full(n, np.inf)                      # no astrometry columns: trust every Gaia match
    ok = np.ones(n, bool) if get("brick_primary") is None else get("brick_primary").astype(bool)
    out = {"ra": get("ra").astype(float), "dec": get("dec").astype(float), "mag": mag, "gaia": gaia, "sig": sig,
           "psf": typ == "PSF", "l3": ref == "L3"}
    return {k: v[ok] for k, v in out.items()}


def candidate_stars(ra, dec, group, region, width, pixscale, grid, cache, template=TRACTOR_TEMPLATE):
    """Tractor sources near the cutout in CUTOUT PIXEL coordinates (x, y), or None if there is no tractor file."""
    path = tractor_path(group, region, dec, template)
    if path is None:
        return None
    key = ("T", path)
    if key not in cache:
        cache[key] = _read_tractor(path)
    t = cache[key]
    if t is None:
        return None
    if grid is not None:
        wcs, cx, cy, step = grid
        sx, sy = wcs.all_world2pix(t["ra"], t["dec"], 0)
        x = (np.asarray(sx) - cx) / step + (width - 1) / 2.0
        y = (np.asarray(sy) - cy) / step + (width - 1) / 2.0
    else:                                             # no maskbits grid: local tangent-plane approximation
        dra = (t["ra"] - ra + 180.0) % 360.0 - 180.0
        x = (width - 1) / 2.0 - dra * np.cos(np.deg2rad(dec)) * 3600.0 / pixscale
        y = (width - 1) / 2.0 + (t["dec"] - dec) * 3600.0 / pixscale
    m = int(60.0 / pixscale)                          # keep sources whose disc (<= 60") could reach the cutout
    keep = np.isfinite(x) & np.isfinite(y) & (x > -m) & (x < width + m) & (y > -m) & (y < width + m)
    return {"x": x[keep], "y": y[keep], **{k: t[k][keep] for k in ("mag", "gaia", "sig", "psf", "l3")}}


def paint_stars(stars, width, pixscale, p, raw=None):
    """Boolean mask of discs over the selected stars (see StarParams)."""
    m = np.zeros((width, width), bool)
    if stars is None or p is None or len(stars["x"]) == 0:
        return m
    c = (width - 1) / 2.0
    n = len(stars["x"])
    in_gal = np.zeros(n, bool)
    if raw is not None:
        xi, yi = np.round(stars["x"]).astype(int), np.round(stars["y"]).astype(int)
        inside = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < width)
        in_gal[inside] = (np.asarray(raw)[yi[inside], xi[inside]].astype(np.int64) & GALAXY_BIT) != 0
    use = np.zeros(n, bool)
    if p.gaia:
        conf = stars["gaia"] & (stars["sig"] >= p.gaia_sig)
        use |= conf & (p.mask_in_galaxy | ~in_gal)
    if p.psf:
        far = np.hypot(stars["x"] - c, stars["y"] - c) * pixscale > p.psf_protect_arcsec
        use |= stars["psf"] & ~stars["gaia"] & far & ~in_gal
    use &= (stars["mag"] < p.mag_limit) & ~stars["l3"]
    yy, xx = np.mgrid[0:width, 0:width]
    for x, y, mag in zip(stars["x"][use], stars["y"][use], stars["mag"][use]):
        r = min(p.r_max, p.r_min + p.slope * (p.mag_limit - mag)) / pixscale
        x0, x1 = int(max(0, np.floor(x - r))), int(min(width, np.ceil(x + r) + 1))
        y0, y1 = int(max(0, np.floor(y - r))), int(min(width, np.ceil(y + r) + 1))
        if x1 > x0 and y1 > y0:
            m[y0:y1, x0:x1] |= (xx[y0:y1, x0:x1] - x) ** 2 + (yy[y0:y1, x0:x1] - y) ** 2 <= r * r
    return m


def final_mask(raw, stars=None, bits=DEFAULT_STAR_BITS, grow=3, protect_galaxy=True, star_params=None, pixscale=0.262):
    """maskbits mask OR Tractor star discs."""
    m = derive_mask(raw, bits, grow, protect_galaxy)
    if star_params is not None and stars is not None:
        m = m | paint_stars(stars, m.shape[0], pixscale, star_params, raw)
    return m


def _mask_worker(task):
    items, width, pixscale, opts = task
    cache, res = {}, []
    tmpl = opts.get("template", TRACTOR_TEMPLATE)
    for row, ra, dec, paths, group, region in items:
        raw, cov, grid = raw_maskbits(ra, dec, paths, width, pixscale, cache)
        stars = None
        if opts.get("star_params") is not None or opts.get("keep_raw"):
            stars = candidate_stars(ra, dec, group, region, width, pixscale, grid, cache, tmpl)
        found = stars is not None
        if opts.get("keep_raw"):
            res.append((row, (raw, stars), cov, found))
        else:
            m = final_mask(raw, stars, opts["bits"], opts["grow"], opts["protect"], opts.get("star_params"), pixscale)
            res.append((row, np.packbits(m.ravel()).tobytes(), cov, found))
    for k, v in cache.items():
        if isinstance(k, tuple):                      # tractor tables: plain dicts, nothing to close
            continue
        if v is not None:
            try:
                v[0].close()
            except Exception:
                pass
    return res


def _run_tasks(rows, width, pixscale, opts, mp_count):
    """rows: [(row, ra, dec, [image paths], group, region)] -> {row: (payload, coverage, tractor_found)}."""
    groups = defaultdict(list)
    for r in rows:
        groups[os.path.dirname(r[3][0]) if r[3] else ""].append(r)
    tasks = [(items, width, pixscale, opts) for _, items in sorted(groups.items(), key=lambda kv: -len(kv[1]))]
    out = {}
    if mp_count > 1 and len(tasks) > 1:
        with mp.Pool(mp_count) as pool:
            for res in pool.imap_unordered(_mask_worker, tasks):
                for row, payload, cov, found in res:
                    out[row] = (payload, cov, found)
    else:
        for t in tasks:
            for row, payload, cov, found in _mask_worker(t):
                out[row] = (payload, cov, found)
    return out


# --------------------------------------------------------------------------- mask logic + filling
def derive_mask(raw, bits=DEFAULT_STAR_BITS, grow=3, protect_galaxy=True):
    """Raw maskbits (W, W) -> boolean star mask. `grow` dilates only the SATURATION bits (cores of stars: their
    wings extend past the flagged pixels); the BRIGHT/MEDIUM circles are used as they are. With
    protect_galaxy the SGA large-galaxy region (bit 12) is never masked."""
    raw = np.asarray(raw).astype(np.int64)
    core = bits_to_int([b for b in bits if b.startswith("SATUR")])
    rest = bits_to_int([b for b in bits if not b.startswith("SATUR")])
    core_m = (raw & core) != 0
    if grow and core_m.any():
        from scipy.ndimage import binary_dilation
        core_m = binary_dilation(core_m, structure=np.ones((3, 3), bool), iterations=int(grow))
    m = core_m | ((raw & rest) != 0)
    if protect_galaxy:
        m &= (raw & GALAXY_BIT) == 0
    return m


def apply_star_mask(img, mask, fill="noise", seed=0):
    """img (3, W, W) float -> masked copy. fill='zero' sets masked pixels to 0 (sky level of the sky-subtracted
    coadds); fill='noise' draws Gaussian noise with the per-band sigma of the unmasked outer region, so the
    patch does not look like a hard black hole."""
    out = np.array(img, dtype=np.float32, copy=True)
    if mask is None or not mask.any():
        return out
    if fill == "zero":
        out[:, mask] = 0.0
        return out
    W = mask.shape[0]
    yy, xx = np.mgrid[0:W, 0:W]
    ring = np.hypot(xx - (W - 1) / 2, yy - (W - 1) / 2) > 0.38 * W
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    for b in range(out.shape[0]):
        ok = ~mask & (img[b] != 0) & np.isfinite(img[b])
        sel = ok & ring
        v = img[b][sel] if sel.sum() >= 200 else img[b][ok]
        sigma = 1.4826 * np.median(np.abs(v - np.median(v))) if v.size else 0.0
        out[b][mask] = rng.normal(0.0, sigma, int(mask.sum())).astype(np.float32) if sigma > 0 else 0.0
    return out


def mask_stats(mask):
    W = mask.shape[0]
    q = W // 4
    return float(mask.mean()), float(mask[q:W - q, q:W - q].mean())


# --------------------------------------------------------------------------- sample + preview
def _chunk_files(in_dir):
    def key(f):
        m = re.search(r"chunk(\d+)", os.path.basename(f))
        return (int(m.group(1)) if m else -1, f)
    return sorted(glob.glob(os.path.join(in_dir, "*chunk*.hdf5")), key=key)


def load_sample(in_dir, n=600, seed=0, mp_count=8, only_files=None, tractor_template=TRACTOR_TEMPLATE):
    """Random galaxies from a bin folder: images + raw maskbits (kept raw, so the preview can change bits, fill and
    growth instantly without touching the disk again). Returns a dict of arrays."""
    import h5py
    rng = np.random.default_rng(seed)
    files = []
    for f in _chunk_files(in_dir):
        try:
            with h5py.File(f, "r") as S:
                files.append((f, S["sgaid"].shape[0]))
        except Exception as e:
            print(f"skipping unreadable {os.path.basename(f)}: {e}")
    if only_files:
        files = files[:only_files]
    if not files:
        raise FileNotFoundError(f"no readable chunk files in {in_dir}")
    tot = sum(n_ for _, n_ in files)
    per = rng.multinomial(min(n, tot), [n_ / tot for _, n_ in files])
    imgs, meta, rows = [], defaultdict(list), []
    for (f, nf), k in zip(files, per):
        if k == 0:
            continue
        idx = np.sort(rng.choice(nf, min(k, nf), replace=False))
        with h5py.File(f, "r") as S:
            bs = S["band_sources"][()] if "band_sources" in S else None
            if bs is None:
                raise KeyError(f"{os.path.basename(f)} has no band_sources dataset (needed to find the bricks)")
            grp, reg = S["group_name"][()], S["region"][()]
            for i in idx:
                imgs.append(S["images"][int(i)])
                rows.append((len(imgs) - 1, float(S["ra"][int(i)]), float(S["dec"][int(i)]),
                             layers_from_band_sources(bs[int(i)]), grp[int(i)], int(reg[int(i)])))
                meta["sgaid"].append(int(S["sgaid"][int(i)])); meta["file"].append(os.path.basename(f))
                meta["row"].append(int(i))
            width = int(S["images"].shape[-1]); pixscale = float(S.attrs.get("pixscale_arcsec", 0.262))
    t0 = time.time()
    res = _run_tasks(rows, width, pixscale, {"keep_raw": True, "template": tractor_template}, mp_count)
    raw = np.stack([res[i][0][0] for i in range(len(rows))])
    stars = [res[i][0][1] for i in range(len(rows))]
    cov = np.array([res[i][1] for i in range(len(rows))])
    found = np.array([res[i][2] for i in range(len(rows))])
    print(f"sample: {len(rows)} galaxies, maskbits+tractor read in {time.time() - t0:.0f}s; "
          f"{int((cov == 0).sum())} had no maskbits coverage, {int((~found).sum())} had no tractor file")
    return {"images": np.stack(imgs), "raw": raw, "stars": stars, "tractor_found": found, "coverage": cov,
            "width": width, "pixscale": pixscale,
            **{k: np.asarray(v) for k, v in meta.items()}}


def sample_stats(sample, bits=DEFAULT_STAR_BITS, grow=3, protect_galaxy=True, star_params=None):
    """Per-galaxy masked fraction (whole cutout, central half) for the sample, as a DataFrame."""
    import pandas as pd
    rows = []
    for i in range(len(sample["raw"])):
        m = final_mask(sample["raw"][i], sample["stars"][i], bits, grow, protect_galaxy, star_params,
                       sample["pixscale"])
        f, c = mask_stats(m)
        rows.append((int(sample["sgaid"][i]), f, c))
    return pd.DataFrame(rows, columns=["sgaid", "masked_frac", "masked_frac_center"])


def summarize(df):
    n = len(df)
    print(f"{n} galaxies | any masked pixels: {(df.masked_frac > 0).mean():.1%} | >5% of cutout masked: "
          f"{(df.masked_frac > 0.05).mean():.1%} | >25%: {(df.masked_frac > 0.25).mean():.1%} | "
          f"central half >10% masked: {(df.masked_frac_center > 0.10).mean():.1%}")


class MaskPreview:
    """Interactive preview: original | mask overlay | masked, for random / affected / most-masked galaxies."""

    def __init__(self, sample, sdss_rgb_fn, ncols=3, n_show=9):
        import ipywidgets as widgets
        from IPython.display import display
        self.w, self.s, self.rgb, self.ncols, self.n_show = widgets, sample, sdss_rgb_fn, ncols, n_show
        self.seed, self._rgb_cache = 0, {}
        names = [k for k in MASKBITS if k != "NPRIMARY"]
        self.bits = widgets.SelectMultiple(options=names, value=list(DEFAULT_STAR_BITS), rows=8,
                                           description="Mask bits:", layout=widgets.Layout(width="260px"))
        self.fill = widgets.Dropdown(options=["noise", "zero"], value="noise", description="Fill:")
        self.grow = widgets.IntSlider(value=3, min=0, max=10, description="Grow sat px:")
        self.protect = widgets.Checkbox(value=True, description="Protect GALAXY region")
        d = StarParams()

        def fs(v, lo, hi, st, desc):
            return widgets.FloatSlider(value=v, min=lo, max=hi, step=st, description=desc,
                                       layout=widgets.Layout(width="330px"))
        self.tractor = widgets.Checkbox(value=True, description="Tractor stars")
        self.mag_limit = fs(d.mag_limit, 14, 25, 0.1, "mag limit:")
        self.r_min = fs(d.r_min, 0.3, 8, 0.1, 'r min ("):')
        self.slope = fs(d.slope, 0, 2, 0.05, 'slope ("/mag):')
        self.r_max = fs(d.r_max, 3, 40, 0.5, 'r max ("):')
        self.gaia_sig = fs(d.gaia_sig, 0, 10, 0.5, "Gaia sigma:")
        self.psf = widgets.Checkbox(value=d.psf, description="+ unmatched PSF sources")
        self.in_gal = widgets.Checkbox(value=d.mask_in_galaxy, description="Gaia stars inside galaxy")
        self.show = widgets.Dropdown(options=["Random", "Only affected", "Most masked"], description="Show:")
        self.btn = widgets.Button(description="Reshuffle")
        self.head = widgets.HTML()
        self.out = widgets.Output()
        for c in (self.bits, self.fill, self.grow, self.protect, self.show, self.tractor, self.mag_limit,
                  self.r_min, self.slope, self.r_max, self.gaia_sig, self.psf, self.in_gal):
            c.observe(lambda _c: self.render(), names="value")
        self.btn.on_click(lambda _b: self._reshuffle())
        display(widgets.VBox([widgets.HBox([self.bits, widgets.VBox([self.fill, self.grow, self.protect,
                                                                     self.show, self.btn]),
                                            widgets.VBox([self.tractor, self.mag_limit, self.r_min, self.slope,
                                                          self.r_max, self.gaia_sig, self.psf, self.in_gal])]),
                              self.head, self.out]))
        self.render()

    def settings(self):
        sp = StarParams(mag_limit=float(self.mag_limit.value), r_min=float(self.r_min.value),
                        slope=float(self.slope.value), r_max=float(self.r_max.value), gaia=True,
                        gaia_sig=float(self.gaia_sig.value), psf=bool(self.psf.value),
                        mask_in_galaxy=bool(self.in_gal.value)) if self.tractor.value else None
        return dict(bits=tuple(self.bits.value), grow=int(self.grow.value), protect_galaxy=bool(self.protect.value),
                    fill=self.fill.value, stars=sp)

    def _reshuffle(self):
        self.seed += 1
        self.render()

    def _rgb_of(self, img, key):
        if key not in self._rgb_cache:
            self._rgb_cache[key] = np.clip(self.rgb([img[0], img[1], img[2]], ["g", "r", "z"]), 0, 1)
        return self._rgb_cache[key]

    def render(self):
        import matplotlib.pyplot as plt
        st = self.settings()
        df = sample_stats(self.s, st["bits"], st["grow"], st["protect_galaxy"], st["stars"])
        n = len(df)
        self.head.value = (f"<b>{n}</b> sampled galaxies &middot; any masked pixels <b>{(df.masked_frac > 0).mean():.1%}</b>"
                           f" &middot; &gt;5% masked <b>{(df.masked_frac > 0.05).mean():.1%}</b>"
                           f" &middot; central half &gt;10% masked <b>{(df.masked_frac_center > 0.10).mean():.1%}</b>")
        mode = self.show.value
        if mode == "Only affected":
            pool = np.flatnonzero(df.masked_frac.to_numpy() > 0)
        elif mode == "Most masked":
            pool = np.argsort(-df.masked_frac.to_numpy())[:max(self.n_show * 4, 1)]
        else:
            pool = np.arange(n)
        pick = (np.random.default_rng(self.seed).permutation(pool)[:self.n_show] if len(pool) else [])
        with self.out:
            self.out.clear_output(wait=True)
            if len(pick) == 0:
                print("No galaxies match with these settings.")
                return
            nr = int(np.ceil(len(pick) / self.ncols))
            fig, axes = plt.subplots(nr, self.ncols * 3, figsize=(self.ncols * 3 * 2.2, nr * 2.5), squeeze=False)
            for ax in axes.ravel():
                ax.axis("off")
            for j, i in enumerate(pick):
                img = self.s["images"][i]
                m = final_mask(self.s["raw"][i], self.s["stars"][i], st["bits"], st["grow"], st["protect_galaxy"],
                               st["stars"], self.s["pixscale"])
                masked = apply_star_mask(img, m, st["fill"], seed=int(self.s["sgaid"][i]))
                r, c = divmod(j, self.ncols)
                a0, a1, a2 = axes[r, c * 3], axes[r, c * 3 + 1], axes[r, c * 3 + 2]
                o = self._rgb_of(img, ("o", i))
                a0.imshow(o, origin="lower")
                ov = o.copy(); ov[m] = 0.6 * ov[m] + 0.4 * np.array([1.0, 0.0, 0.0])
                a1.imshow(ov, origin="lower")
                a2.imshow(np.clip(self.rgb([masked[0], masked[1], masked[2]], ["g", "r", "z"]), 0, 1), origin="lower")
                a0.set_title(f"{int(self.s['sgaid'][i])}", fontsize=7)
                a1.set_title(f"mask {m.mean():.1%}", fontsize=7)
                a2.set_title("masked", fontsize=7)
                for a in (a0, a1, a2):
                    a.axis("off")
            fig.tight_layout()
            plt.show()


# --------------------------------------------------------------------------- whole-folder run
def _unpack(packed, width):
    return np.unpackbits(np.frombuffer(packed, np.uint8))[:width * width].reshape(width, width).astype(bool)


def mask_folder(in_dir, out_dir, bits=DEFAULT_STAR_BITS, fill="noise", grow=3, protect_galaxy=True, stars=None,
                mp_count=8, limit_files=None, overwrite=False, dry_run=False, save_mask=True, block=500,
                tractor_template=TRACTOR_TEMPLATE):
    """Write a masked copy of every chunk file in in_dir to out_dir (same file names, same layout, so it is a
    drop-in for BIN_TO_H5_DIR). Extra datasets: masked_frac, masked_frac_center, mask_coverage and (save_mask)
    star_mask_packed = np.packbits of the boolean mask per galaxy. Existing outputs are skipped unless
    overwrite=True; each file is written to <name>.tmp and renamed, so an interrupted run can be repeated.
    dry_run=True computes the masks and the summary but writes nothing. Returns a per-galaxy DataFrame."""
    import h5py
    import pandas as pd
    opts = {"bits": tuple(bits), "grow": int(grow), "protect": bool(protect_galaxy), "star_params": stars,
            "template": tractor_template}
    files = []
    for f in _chunk_files(in_dir):
        try:
            with h5py.File(f, "r"):
                files.append(f)
        except Exception as e:
            print(f"skipping unreadable {os.path.basename(f)}: {e}")
    if limit_files:
        files = files[:limit_files]
    if not dry_run:
        os.makedirs(out_dir, exist_ok=True)
    sdt = h5py.string_dtype("utf-8")
    frames = []
    for f in files:
        name = os.path.basename(f)
        out = os.path.join(out_dir, name)
        if os.path.exists(out) and not overwrite and not dry_run:
            print(f"{name}: output exists, skipping (overwrite=True to redo)")
            continue
        t0 = time.time()
        with h5py.File(f, "r") as S:
            sg = S["sgaid"][()].astype(np.int64); ra = S["ra"][()]; dec = S["dec"][()]
            bs = S["band_sources"][()]; grp = S["group_name"][()]; reg = S["region"][()]
            width = int(S["images"].shape[-1]); pixscale = float(S.attrs.get("pixscale_arcsec", 0.262))
        rows = [(i, float(ra[i]), float(dec[i]), layers_from_band_sources(bs[i]), grp[i], int(reg[i]))
                for i in range(len(sg))]
        res = _run_tasks(rows, width, pixscale, opts, mp_count)
        packed = [res[i][0] for i in range(len(sg))]
        cov = np.array([res[i][1] for i in range(len(sg))], np.float32)
        tfound = np.array([res[i][2] for i in range(len(sg))], np.uint8)
        stats = np.array([mask_stats(_unpack(p, width)) for p in packed], np.float32)
        df = pd.DataFrame({"file": name, "row": np.arange(len(sg)), "sgaid": sg,
                           "masked_frac": stats[:, 0], "masked_frac_center": stats[:, 1], "mask_coverage": cov,
                           "tractor_found": tfound})
        frames.append(df)
        print(f"{name}: masks for {len(sg):,d} galaxies in {time.time() - t0:.0f}s | any masked "
              f"{(df.masked_frac > 0).mean():.1%} | >5% {(df.masked_frac > 0.05).mean():.1%} | "
              f"no mask data {(cov == 0).sum()} | no tractor file "
              f"{int((tfound == 0).sum()) if stars is not None else 'n/a'}", flush=True)
        if dry_run:
            continue
        tmp = out + ".tmp"
        with h5py.File(f, "r") as S, h5py.File(tmp, "w") as D:
            for k, v in S.attrs.items():
                D.attrs[k] = v
            D.attrs.update({"star_mask_bits": ",".join(bits), "star_mask_fill": fill, "star_mask_grow": int(grow),
                            "star_mask_protect_galaxy": int(protect_galaxy),
                            "star_mask_tractor": json.dumps(dataclasses.asdict(stars)) if stars else "",
                            "star_mask_created": time.strftime("%Y-%m-%d %H:%M:%S")})
            si = S["images"]
            kw = dict(compression=si.compression, compression_opts=si.compression_opts, shuffle=si.shuffle) \
                if si.compression else {}
            di = D.create_dataset("images", shape=si.shape, dtype=si.dtype, chunks=si.chunks, **kw)
            for i0 in range(0, si.shape[0], block):
                i1 = min(i0 + block, si.shape[0])
                blk = si[i0:i1]
                for j in range(i1 - i0):
                    m = _unpack(packed[i0 + j], width)
                    if m.any():
                        blk[j] = apply_star_mask(blk[j], m, fill, seed=int(sg[i0 + j]))
                di[i0:i1] = blk
            for nm in S:
                if nm == "images":
                    continue
                ds = S[nm]
                data = ds[()]
                if h5py.check_string_dtype(ds.dtype) is not None:
                    D.create_dataset(nm, data=np.asarray([_decode(x) for x in data], dtype=sdt))
                else:
                    D.create_dataset(nm, data=data)
            D.create_dataset("masked_frac", data=stats[:, 0])
            D.create_dataset("masked_frac_center", data=stats[:, 1])
            D.create_dataset("mask_coverage", data=cov)
            D.create_dataset("tractor_found", data=tfound)
            if save_mask:
                D.create_dataset("star_mask_packed", data=np.stack([np.frombuffer(p, np.uint8) for p in packed]))
        os.replace(tmp, out)
        print(f"{name}: written ({time.time() - t0:.0f}s total)", flush=True)
    if not frames:
        return pd.DataFrame()
    allf = pd.concat(frames, ignore_index=True)
    if not dry_run:
        logf = os.path.join(out_dir, "star_mask_summary.csv")
        allf.to_csv(logf, mode="a", header=not os.path.exists(logf), index=False)
        print(f"per-galaxy summary appended to {logf}")
    summarize(allf)
    return allf


def verify_folder(in_dir, out_dir):
    """Compare a masked folder with its source: same files/rows/SGAIDs, images only differ where masked."""
    import h5py
    ok = True
    for f in _chunk_files(in_dir):
        o = os.path.join(out_dir, os.path.basename(f))
        if not os.path.exists(o):
            print(f"{os.path.basename(f)}: not in output yet"); continue
        with h5py.File(f, "r") as S, h5py.File(o, "r") as D:
            same = np.array_equal(S["sgaid"][()], D["sgaid"][()]) and S["images"].shape == D["images"].shape
            n = S["images"].shape[0]
            diff = 0
            for i in np.random.default_rng(0).choice(n, min(50, n), replace=False):
                a, b = S["images"][int(i)], D["images"][int(i)]
                changed = (a != b).any(axis=0)
                if changed.any() and "star_mask_packed" in D:
                    w = a.shape[-1]
                    if (changed & ~_unpack(D["star_mask_packed"][int(i)].tobytes(), w)).any():
                        diff += 1
            print(f"{os.path.basename(f)}: rows/SGAIDs match={same}; sampled rows changed outside their mask={diff}")
            ok &= bool(same) and diff == 0
    print("RESULT:", "OK" if ok else "PROBLEMS")
    return ok