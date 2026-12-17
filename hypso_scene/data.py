"""Read native HYPSO-1 L1A cubes and matching SLC masks.

The original five masks in doi:10.18710/ZR0MVS match 0=water, 1=land,
2=cloud/overexposure in scan-line order. Display PNGs can be rotated.
No display rotation, calibration, resampling or gap filling is applied.
"""

from pathlib import Path

import numpy as np

CODES = (0, 1, 2)
AXES = {
    "lines": "y",
    "line": "y",
    "y": "y",
    "frames": "y",
    "samples": "x",
    "sample": "x",
    "x": "x",
    "pixels": "x",
    "bands": "z",
    "band": "z",
    "wavelengths": "z",
    "wavelength": "z",
    "z": "z",
}


def _nc_data(path):
    """Return the raw DN array and dimension names without NetCDF scaling."""
    try:
        import h5py
    except ImportError:
        try:
            import netCDF4
        except ImportError as error:
            raise ImportError("Install h5py or netCDF4 to read HYPSO L1A files.") from error
        with netCDF4.Dataset(str(path), "r") as f:
            v = f["products/dn"]
            v.set_auto_maskandscale(False)
            return v[:], v.dimensions, {k: v.getncattr(k) for k in v.ncattrs()}

    with h5py.File(path, "r") as f:
        v = f["products/dn"]
        dims = tuple(d[0].name.rsplit("/", 1)[-1] if len(d) else d.label for d in v.dims)
        return v[...], dims, dict(v.attrs)


def load_cube(path):
    """Return a contiguous uint16 array in (scan lines, across-track, bands) order.

    NetCDF-4 requires /products/dn. NumPy files are explicitly in YXZ order.
    """
    path = Path(path)
    ext = path.suffix.lower()
    attrs = {}
    if ext == ".npy":
        cube = np.load(path, allow_pickle=False)
    elif ext in {".nc", ".nc4", ".h5", ".hdf5"}:
        try:
            cube, dims, attrs = _nc_data(path)
        except (KeyError, IndexError) as exc:
            raise ValueError(f"{path}: expected an L1A products/dn variable") from exc
        order = [AXES.get((d or "").lower(), "?") for d in dims]
        if sorted(order) != ["x", "y", "z"]:
            raise ValueError(
                f"{path}: ambiguous products/dn dimensions {dims}. "
                "Provide a uint16 YXZ .npy cube with verified axis order."
            )
        cube = cube.transpose(*(order.index(d) for d in "yxz"))
        unsigned = np.asarray(attrs.get("_Unsigned", "false")).item()
        if isinstance(unsigned, bytes):
            unsigned = unsigned.decode("ascii")
        if cube.dtype.kind == "i" and str(unsigned).lower() == "true":
            cube = cube.view(cube.dtype.str.replace("i", "u"))
        for k, expected in (("scale_factor", 1), ("add_offset", 0)):
            if k in attrs and not np.all(np.asarray(attrs[k]) == expected):
                raise ValueError(f"{path}: expected unscaled raw DN, found {k}={attrs[k]}")
    else:
        raise ValueError(f"{path}: expected an L1A .nc or uint16 YXZ .npy cube")
    if cube.dtype.kind != "u" or cube.dtype.itemsize != 2 or cube.ndim != 3 or min(cube.shape) < 1:
        raise ValueError(f"{path}: expected a nonempty uint16 YXZ cube, got {cube.dtype} {cube.shape}")
    for key in ("_FillValue", "missing_value"):
        if key in attrs:
            for marker in np.atleast_1d(attrs[key]):
                if np.any(cube == int(marker) % 65536):
                    raise ValueError(f"{path}: products/dn contains {key}={marker}")
    return np.ascontiguousarray(cube, dtype=np.uint16)


def load_mask(path, shape, codes=None, layout="yx"):
    """Map raw water, land and cloud codes to 0, 1 and 2. Other pixels use 255.

    A .bin is one uint8 per pixel. Input order defaults to YX like the original
    masks. An explicit XY input is transposed once. A .npy must already have
    the requested input shape. Unrecognized labels require an explicit map
    rather than inferring class identities from missing or infrequent classes.
    """
    path = Path(path)
    if layout not in ("yx", "xy"):
        raise ValueError("Mask layout must be yx or xy")
    h, w = map(int, shape)
    if min(h, w) < 1:
        raise ValueError(f"{path}: expected a positive spatial shape")
    stored = (h, w) if layout == "yx" else (w, h)
    if path.suffix.lower() == ".bin":
        if path.stat().st_size != h * w:
            raise ValueError(f"{path}: expected exactly {h * w} uint8 labels for {h} by {w}")
        raw = np.fromfile(path, dtype=np.uint8).reshape(stored)
    elif path.suffix.lower() == ".npy":
        raw = np.load(path, allow_pickle=False)
        if raw.dtype.kind not in "iu" or raw.shape != stored:
            raise ValueError(
                f"{path}: expected integer labels of shape {stored}, got {raw.dtype} {raw.shape}"
            )
    else:
        raise ValueError(f"{path}: use the SLC .bin or an integer .npy label map")
    if layout == "xy":
        raw = raw.T
    if codes is None:
        if np.any((raw < 0) | ((raw > 2) & (raw != 255))):
            raise ValueError(f"{path}: unexpected labels. Supply explicit water, land and cloud codes.")
        return np.ascontiguousarray(raw, dtype=np.uint8)
    if len(codes) != 3 or not all(isinstance(v, (int, np.integer)) for v in codes) or len(set(codes)) != 3:
        raise ValueError("Expected three distinct integer codes in water, land, cloud order")
    mask = np.full((h, w), 255, dtype=np.uint8)
    for target, code in enumerate(codes):
        mask[raw == code] = target
    return mask
