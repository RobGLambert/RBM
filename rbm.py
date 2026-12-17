"""Rob's Blend of Models: valid-time aligned 24 h snow and precip blend."""
import json, os, sys, tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests
from scipy.spatial import cKDTree

LEADS = range(24, 85, 6)  # hours from cycle to the END of each 24 h window
SLR = float(os.getenv("RBM_SLR", "10"))     # only used if snow comes as water equivalent
MIN_MODELS = 2
OUT = Path("site")
CACHE = Path(tempfile.gettempdir()) / "rbm"
BASE = "https://dd.weather.gc.ca"

def w_hrdps(t):
    if t >= 49: return 0.0
    if t >= 45: return 0.55 * (1 - ((t - 45) / 4) ** 3)
    return 0.55

def w_rdps(t):
    if t <= 36: return 0.28 + 0.003 * t
    if t <= 49: return 0.38 - 0.005 * (t - 36)
    if t >= 84: return 0.0
    return 0.315 * (1 - ((t - 49) / 35) ** 3)

def w_gdps(t):
    return max(0.0, 1 - w_hrdps(t) - w_rdps(t))

MODELS = {
    "HRDPS": dict(path="model_hrdps/continental/2.5km", grid="RLatLon0.0225",
                  every=6, back=6, max_h=48, weight=w_hrdps),
    "RDPS":  dict(path="model_rdps/10km", grid="RLatLon0.09",
                  every=6, back=6, max_h=84, weight=w_rdps),
    "GDPS":  dict(path="model_gdps/15km", grid="LatLon0.15",
                  every=12, back=12, max_h=240, weight=w_gdps),
}

PRODUCTS = {
    "snow": dict(
        unit="cm",
        levels=[0.2, 2, 5, 10, 15, 20, 30, 40, 50, 75, 100],
        names=[]
    ),
    "precip": dict(
        unit="mm",
        levels=[0.2, 2, 5, 10, 15, 20, 30, 40, 50, 75, 100, 150],
        names=[
            ("", "Precip-Accum24h", "water"),
            ("-WEonG", "Precip-Accum24h", "water"),
            ("", "APCP-Accum24h", "water")
        ]
    )
}

# Explicit model-specific snowfall products.
SNOW_PRODUCTS = {
    "HRDPS": [
        ("-WEonG", "WEASN-Accum24h", "swe", 1)
    ],
    "RDPS": [
        ("", "Snow-Accum24h", "swe", 0)
    ],
    "GDPS": [
        ("", "Snow-Accum24h", "swe", 0)
    ]
}

DOMAINS = {"atlantic": (-78, -42, 40, 58), "maritimes": (-70, -58, 42, 48)}  # W, E, S, N

# Regular target grid, so the blend still works if HRDPS is missing
LON, LAT = np.meshgrid(np.arange(-78, -41.99, 0.03), np.arange(40, 58.01, 0.025))

def plan(cycle, lead):
    """Which runs can supply the 24 h window ending at cycle + lead."""
    valid = cycle + timedelta(hours=lead)
    for model, m in MODELS.items():
        newest = cycle.replace(hour=cycle.hour // m["every"] * m["every"])
        for age, (run, recency) in enumerate([(newest, 0.7),
                                              (newest - timedelta(hours=m["back"]), 0.3)]):
            fhr = int((valid - run).total_seconds() // 3600)
            ok = 24 <= fhr <= m["max_h"]    # never extrapolate past a model's range
            yield dict(model=model, slot=("current", "prior")[age], run=run, fhr=fhr,
                       weight=recency * m["weight"](fhr) if ok else 0.0)



def urls(item, product):
    m = MODELS[item["model"]]
    run = item["run"]

    if product == "snow":
        products = SNOW_PRODUCTS[item["model"]]
    else:
        products = PRODUCTS[product]["names"]

    for suffix, var, kind, *offset in products:
        hour_offset = offset[0] if offset else 0
        fhr = item["fhr"] + hour_offset

        name = (
            f"{run:%Y%m%dT%HZ}_MSC_{item['model']}{suffix}_"
            f"{var}_Sfc_{m['grid']}_PT{fhr:03d}H.grib2"
        )

        yield (
            f"{BASE}/{run:%Y%m%d}/WXO-DD/{m['path']}/"
            f"{run:%H}/{fhr:03d}/{name}",
            kind,
        )


def fetch(item, product):
    CACHE.mkdir(exist_ok=True)
    for url, kind in urls(item, product):
        dest = CACHE / url.rsplit("/", 1)[1]
        if dest.exists():
            return dest, kind
        for _ in range(3):
            try:
                r = requests.get(url, timeout=120)
                if r.status_code == 404:
                    break
                r.raise_for_status()
                if not r.content.startswith(b"GRIB"):
                    continue
                part = dest.with_suffix(".part")
                part.write_bytes(r.content)
                part.rename(dest)
                return dest, kind
            except requests.RequestException as e:
                print("  retry:", e)
    return None, None

def exists(item, product):
    try:
        return any(requests.head(u, timeout=20).ok for u, _ in urls(item, product))
    except requests.RequestException:
        return False

def latest_cycle():
    now = datetime.now(timezone.utc)
    newest = now.replace(hour=now.hour // 6 * 6, minute=0, second=0, microsecond=0)
    for k in range(8):
        cycle = newest - timedelta(hours=6 * k)
        # the longest forecast hour needed from each model's current run
        last = {i["model"]: i for lead in LEADS for i in plan(cycle, lead)
                if i["slot"] == "current" and i["weight"] > 0}
        current = list(last.values())
        ready = all(exists(i, "precip") for i in current)
        # after 12 h stop waiting for a model that is not coming
        if ready or (now - cycle >= timedelta(hours=12) and any(exists(i, "precip") for i in current)):
            return cycle
    sys.exit("No usable cycle found on the Datamart")

def xyz(lat, lon):
    la, lo = np.radians(lat).ravel(), np.radians(lon).ravel()
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])

GRIDS = {}


def load(path, kind):
    """Read, validate units, convert and regrid a GRIB field."""

    import cfgrib

    ds = cfgrib.open_dataset(
        str(path),
        backend_kwargs={"indexpath": ""}
    )

    try:
        variables = list(ds.data_vars)

        if len(variables) != 1:
            raise ValueError(
                f"Expected one GRIB variable, found: {variables}"
            )

        da = ds[variables[0]]

        data = da.values.squeeze().astype("float32")

        lat = da.latitude.values
        lon = da.longitude.values

        if lat.ndim == 1:
            lon, lat = np.meshgrid(lon, lat)

        lon = (lon + 180) % 360 - 180

        keep = (
            (lat > 38) & (lat < 60) &
            (lon > -80) & (lon < -40)
        )

        vals = data[keep].copy()

        if not np.isfinite(vals).any():
            raise ValueError("GRIB field contains no valid data")

        attrs = da.attrs

        units = (
            attrs.get("units")
            or attrs.get("GRIB_units")
            or "unknown"
        )

        param = {
            "shortName": attrs.get("GRIB_shortName"),
            "paramId": attrs.get("GRIB_paramId"),
            "name": attrs.get("GRIB_name")
        }

        raw_max = float(np.nanmax(vals))

        print(
            f"  {path.name}: "
            f"units={units} "
            f"raw max={raw_max:.3f} "
            f"parameter={param}"
        )

        normalized_units = (
            str(units).lower()
            .replace(" ", "")
            .replace("**", "^")
        )

        # Snow depth in metres.
        if kind == "depth_m":

            if normalized_units not in ("m", "meter", "metre", "meters", "metres"):
                raise ValueError(
                    f"Expected snow depth in metres, got {units}"
                )

            vals *= 100.0

        # Snow water equivalent -> estimated snowfall depth.
        elif kind == "swe":

            if normalized_units in (
                "kgm^-2", "kgm-2", "kg/m^2", "kg/m2"
            ):
                pass  # 1 kg/m2 = 1 mm SWE

            elif normalized_units in ("m", "meter", "metre"):
                vals *= 1000.0

            elif normalized_units == "unknown":
                print(
                    "  WARNING: SWE units unavailable; "
                    "assuming kg/m2 based on selected product"
                )

            else:
                raise ValueError(
                    f"Unexpected SWE units: {units}"
                )

            vals *= SLR / 10.0

        # Liquid precipitation: kg/m2 -> mm.
        elif kind == "water":

            if normalized_units in (
                "kgm^-2", "kgm-2", "kg/m^2", "kg/m2"
            ):
                pass

            elif normalized_units in ("m", "meter", "metre"):
                vals *= 1000.0

            elif normalized_units == "unknown":
                print(
                    "  WARNING: precipitation units unavailable; "
                    "assuming kg/m2 based on selected accumulation product"
                )

            else:
                raise ValueError(
                    f"Unexpected precipitation units: {units}"
                )

        else:
            raise ValueError(f"Unknown conversion kind: {kind}")

        src = xyz(lat[keep], lon[keep])

        # Identify source grid.
        key = (
            data.shape,
            float(lat[0, 0]),
            float(lon[0, 0])
        )

        if key not in GRIDS:
            tree = cKDTree(src)

            spacing = np.median(
                tree.query(src[::50], k=2)[0][:, 1]
            )

            GRIDS[key] = (
                *tree.query(xyz(LAT, LON), k=4, workers=-1),
                spacing
            )

        dist, idx, spacing = GRIDS[key]

        w = (
            1 / np.maximum(dist, 1e-9) ** 2
            * np.isfinite(vals[idx])
        )

        total = w.sum(1)

        out = (
            (np.nan_to_num(vals[idx]) * w).sum(1)
            / np.where(total > 0, total, 1)
        )

        out[
            (total == 0) |
            (dist[:, 0] > 1.5 * spacing)
        ] = np.nan

        return np.maximum(out, 0).reshape(LAT.shape)

    finally:
        ds.close()


def blend(fields):
    """fields: [(weight, array)]. Weights are renormalised at every grid point."""
    num, den = np.zeros(LAT.shape), np.zeros(LAT.shape)
    for w, data in fields:
        ok = np.isfinite(data)
        num[ok] += w * data[ok]
        den[ok] += w
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)

def zones():
    try:
        r = requests.get("https://api.weather.gc.ca/collections/public-standard-forecast-zones/items",
                         params=dict(f="json", bbox="-78,40,-42,58", limit=500), timeout=30)
        r.raise_for_status()
        from shapely.geometry import shape
        return [shape(f["geometry"]) for f in r.json()["features"] if f.get("geometry")]
    except Exception as e:
        print("Forecast zones unavailable:", e)
        return []

def plot(data, product, domain, lead, title, geoms):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs, cartopy.feature as cf
    p = PRODUCTS[product]
    fig = plt.figure(figsize=(12, 8.5))
    ax = fig.add_subplot(projection=ccrs.LambertConformal(-60, 49))
    ax.set_extent(DOMAINS[domain], ccrs.PlateCarree())
    cmap = plt.get_cmap("turbo", len(p["levels"]))
    from matplotlib.colors import BoundaryNorm
    norm = BoundaryNorm(p["levels"], cmap.N, extend="max")
    mesh = ax.pcolormesh(LON, LAT, np.ma.masked_where(~(data >= p["levels"][0]), data),
                         cmap=cmap, norm=norm, transform=ccrs.PlateCarree(), shading="auto")
    ax.add_feature(cf.COASTLINE.with_scale("10m"), linewidth=0.6)
    ax.add_feature(cf.STATES.with_scale("10m"), linewidth=0.5)
    if geoms:
        ax.add_geometries(geoms, ccrs.PlateCarree(), facecolor="none",
                          edgecolor="#666", linewidth=0.4)
    fig.colorbar(mesh, ax=ax, orientation="horizontal", shrink=0.8, pad=0.03,
                 ticks=p["levels"], label=f"24 h {product} ({p['unit']})")
    ax.set_title(title)
    fig.savefig(OUT / f"{product}_{domain}_{lead:03d}.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

def make(cycle, lead, product, geoms):
    """One lead time and product. Returns the run table, or None if it can't be built."""
    fields, used, expected = [], [], set()
    for item in plan(cycle, lead):
        row = dict(model=item["model"], run=f"{item['run']:%d/%HZ}", fhr=item["fhr"])
        if item["weight"] <= 0:
            used.append(row | dict(note="outside model range or zero weight"))
            continue
        expected.add(item["model"])
        try:
            path, kind = fetch(item, product)
            if path is None:
                raise FileNotFoundError("file not on Datamart")
            fields.append((item["weight"], load(path, kind)))
            used.append(row | dict(raw=item["weight"],
                                   note="water equivalent x SLR" if kind == "swe" else ""))
        except Exception as e:
            print(f"  skipping {item['model']} {item['slot']}: {e}")
            used.append(row | dict(note=str(e)))
    models = {u["model"] for u in used if "raw" in u}
    # late leads only have GDPS, so never require more models than can reach that far
    if len(models) < min(MIN_MODELS, len(expected)):
        print(f"T+{lead} {product}: not enough models, skipped")
        return None
    total = sum(w for w, _ in fields)
    for u in used:
        u["weight"] = round(u.pop("raw", 0) / total, 3)
    data = blend(fields)
    valid = cycle + timedelta(hours=lead)
    for domain in DOMAINS:
        plot(data, product, domain, lead,
             f"RBM 24 h {product}, T+{lead}, valid {valid:%Y-%m-%d %HZ}", geoms)
    return used

def main():
    cycle = latest_cycle()
    OUT.mkdir(exist_ok=True)
    geoms = zones()
    status = dict(cycle=cycle.isoformat(), products={p: {} for p in PRODUCTS})
    for lead in LEADS:
        for product in PRODUCTS:
            used = make(cycle, lead, product, geoms)
            if used:
                status["products"][product][str(lead)] = used
    if not any(status["products"].values()):
        sys.exit("Nothing could be built, not publishing")
    (OUT / "status.json").write_text(json.dumps(status, indent=1))

if __name__ == "__main__":
    main()
