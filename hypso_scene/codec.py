"""Cost one CCSDS 123 predictor with three lossless entropy coders.

The engine emits the hybrid body and the mapped quantizer indices delta.
The other two kernels count codeword lengths directly on the same delta.
These counters are specialized to the fixed settings below. They do not
write compressed files or estimate stand-alone encoder throughput.
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np

try:
    from numba import njit
except ImportError:
    # Let commands that only inspect input files run without the codec stack.
    njit = None


def _compiled(fn):
    return njit(cache=True, nogil=True)(fn) if njit is not None else fn


_D = 16
_J = 32
_R = 4096
_SEG = 64
_K = 0
_U = 18
_G0 = 1
_GSTAR = 6
_WORD = 64
_FIXED = dict(R=64, word_bytes=_WORD // 8, u_max=_U, gamma_star=_GSTAR, gamma_0=_G0, D_A=5, D_R=7)
SETTINGS = {
    **_FIXED,
    "D": _D,
    "unsigned": True,
    "order": "BIL",
    "R_rel": 0,
    "weight_init": "default",
    "exponent_offsets": 0,
    "hybrid": {"initial_accumulator": 4 * (1 << _G0)},
    "sample": {"K": _K},
    "block": {"J": _J, "reference_interval": _R, "segment_blocks": _SEG, "restricted_code_options": False},
}
_FIELDS = {"P", "mode", "local_sum", "nu_min", "nu_max", "t_inc", "omega", "phi", "psi", "theta"}
_root = None
_ps = _fast = None


def setup(model_dir: str):
    """Initialize the repository's model once per process."""
    global _root, _ps, _fast
    root = Path(model_dir).resolve()
    if root == _root:
        return
    if _root is not None:
        raise RuntimeError("A worker cannot mix two different model directories.")
    if njit is None:
        raise RuntimeError("The compression study needs numba.")
    tools = root / "tools" / "p_sweep"
    if not (tools / "fast_engine.py").is_file() or not (root / "ccsds123_i2_hlm").is_dir():
        raise FileNotFoundError(f"Expected the hypso_ccsds123 repository at {root}")
    sys.path[:0] = [str(tools), str(root)]
    import fast_engine
    import p_sweep

    if not fast_engine.HAVE_NUMBA or getattr(fast_engine, "VERSION", 0) < 6:
        raise RuntimeError("Use tools/p_sweep/fast_engine.py version 6 or later with numba.")
    p_sweep._init_model(str(root))
    for mod in (p_sweep, fast_engine, p_sweep._M["hd"]):
        if not Path(mod.__file__).resolve().is_relative_to(root):
            raise RuntimeError(f"Loaded codec outside selected model directory: {mod.__file__}")
    _ps, _fast, _root = p_sweep, fast_engine, root


# floor(log2(ratio)), clamped to [0, D-2]. No floating-point logarithms
# enter the counter updates. Ratios below 2 use k=0.
_K_LIMIT = 1 << (_D - 2)
_K_TABLE = np.asarray([max(0, j.bit_length() - 1) for j in range(_K_LIMIT + 1)], dtype=np.uint8)


@_compiled
def _sample_bits(delta):
    """Sample-adaptive length. Band states are independent, so count in YXZ order."""
    height, width, bands = delta.shape
    count = 1 << _G0
    initial = ((3 * (1 << (_K + 6)) - 49) * count) >> 7
    accum = np.full(bands, initial, dtype=np.int64)
    bits = _D * bands  # first spatial sample per band
    for y in range(height):
        for x in range(width):
            if y == 0 and x == 0:
                continue
            rescale = count == (1 << _GSTAR) - 1
            adjust = (count * 49) >> 7
            for z in range(bands):
                value = np.int64(delta[y, x, z])
                ratio = (accum[z] + adjust) // count
                k = np.int64(_K_TABLE[min(ratio, _K_LIMIT)])
                zeros = value >> k
                bits += zeros + 1 + k if zeros < _U else _U + _D
                total = accum[z] + value
                accum[z] = (total + 1) >> 1 if rescale else total
            count = (count + 1) >> 1 if rescale else count + 1
    return bits


@_compiled
def _block_bits(delta):
    """Block-adaptive length. BIL order, 4-bit option ID, unrestricted D=16."""
    height, width, bands = delta.shape
    samples = height * width * bands
    bits = 0
    run = 0
    block = np.empty(_J, dtype=np.int64)
    filled = 0
    for y in range(height):
        for z in range(bands):
            for x in range(width):
                block[filled] = delta[y, x, z]
                filled += 1
                if filled < _J:
                    # The final incomplete block is padded with zeros.
                    if x != width - 1 or z != bands - 1 or y != height - 1:
                        continue
                    for j in range(filled, _J):
                        block[j] = 0
                filled = 0
                end = (y * bands + z) * width + x + 1
                block_num = (end - 1) // _J
                if block.sum() == 0:
                    run += 1
                    if end == samples or (block_num % _R + 1) % _SEG == 0:
                        # End-of-segment zero block code.
                        bits += 5 + min(run, 5)
                        run = 0
                    continue
                if run:
                    bits += 5 + run + int(run > 4)
                    run = 0

                best = 4 + _D * _J  # uncompressed block
                # Second extension, including its extra option bit.
                second = 5 + _J // 2
                for j in range(0, _J, 2):
                    pair = block[j] + block[j + 1]
                    second += pair * (pair + 1) // 2 + block[j + 1]
                    if second >= best:
                        break
                best = min(best, second)
                # Sample splitting. Differences between successive lengths are
                # nondecreasing since floor(v/2^k)-floor(v/2^(k+1)) decreases.
                previous = np.int64(1 << 40)
                for k in range(14):
                    length = 4 + _J * (k + 1)
                    for j in range(_J):
                        length += block[j] >> k
                    if length >= previous:
                        break
                    best = min(best, length)
                    previous = length
                bits += best
    return bits


def _header(shape, x, A):
    if _ps is None:
        raise RuntimeError("Call setup(model_dir) before measure().")
    if set(x) != _FIELDS:
        raise ValueError("Pass exactly the ten v3 predictor fields, without the encoder.")
    if not 0 <= A <= 32767 or (A == 0 and x["psi"] != 0):
        raise ValueError("Use A in 0..32767 with psi=0 for lossless compression.")
    if x["nu_min"] > x["nu_max"] or x["t_inc"] not in (16, 32, 64, 128, 256, 512, 1024, 2048):
        raise ValueError("Invalid weight update schedule")
    h = _ps.make_header(*shape, False, x["P"], x["local_sum"], x["mode"], (A, 0), _D, {**_FIXED, **x})
    hd = _ps._M["hd"]
    h.set_accumulator_init_constant(_K)
    h.set_accumulator_init_table_to_default()
    # This model's setter takes the coded block-size index, not J itself.
    h.set_block_size((8, 16, 32, 64).index(_J))
    h.set_reference_sample_interval(_R)
    h.set_restricted_code_options_flag(hd.RestrictedCodeOptionsFlag.UNRESTRICTED)
    h.check_legal_config()
    return h


def _header_length(header, name):
    types = _ps._M["hd"].EntropyCoderType
    header.set_entropy_coder_type(
        {"hybrid": types.HYBRID, "sample": types.SAMPLE_ADAPTIVE, "block": types.BLOCK_ADAPTIVE}[name]
    )
    stream, external = header.get_header_bitstreams()
    if len(external):
        raise RuntimeError("Unexpected optional table outside the header")
    return len(stream)


def _evaluate(cube, x, A, testing=False):
    if (
        cube.ndim != 3
        or cube.dtype != np.uint16
        or min(cube.shape) < 1
        or cube.shape[1] < 2
        or max(cube.shape) > 65535
    ):
        raise ValueError("Expected native uint16 YXZ, positive dimensions <=65535 and width >=2")
    h = _header(cube.shape, x, A)
    model = _ps._M
    constants = model["const"].ImageConstants(h)
    kwargs = {"want_squares": False} if _fast.VERSION >= 7 else {}
    body, packed, stats = _fast.compress(cube, h, constants, model, want_delta=True, **kwargs)
    error = int(stats["max_abs_err"])
    if stats["bound_violations"] or error > A or stats["n"] != cube.size:
        raise RuntimeError("Predictor reconstruction or sample-count check failed")
    delta = stats["delta"]
    if not testing:
        del packed
    lengths = {"hybrid": int(body), "sample": int(_sample_bits(delta)), "block": int(_block_bits(delta))}
    result = {}
    for name, payload in lengths.items():
        header = _header_length(h, name)
        pad = (-(header + payload)) % _WORD
        result[name] = dict(
            bits=header + payload + pad,
            header_bits=header,
            body_bits=payload,
            pad_bits=pad,
            max_abs_error=error,
        )
    if testing:
        return result, delta, _fast.bits_to01(packed, body)
    return result


def measure(cube, x: dict, A: int) -> dict:
    """Measure three independent stream sizes. The maximum error is encoder-side."""
    return _evaluate(cube, x, A)


def self_test(model_dir):
    """Compare against all three independent reference encoders on tiny test cubes."""
    setup(model_dir)
    from ccsds123_i2_hlm.ba_encoder import BlockAdaptiveEncoder
    from ccsds123_i2_hlm.sa_encoder import SampleAdaptiveEncoder

    model = _ps._M
    encoders = {
        "hybrid": model["henc"].HybridEncoder,
        "sample": SampleAdaptiveEncoder,
        "block": BlockAdaptiveEncoder,
    }
    rng = np.random.default_rng(505)
    cubes = [
        rng.integers(0, 65536, (5, 7, 9), dtype=np.uint16),
        np.zeros((11, 19, 3), dtype=np.uint16),
        np.full((2, 3, 1), 65535, dtype=np.uint16),
        rng.integers(90, 120, (8, 10, 4), dtype=np.uint16),
        (1200 + np.indices((7, 11, 8)).sum(axis=0)).astype(np.uint16),
    ]
    count = 0
    with contextlib.redirect_stdout(io.StringIO()):
        for i, cube in enumerate(cubes):
            for A in (0, 10):
                x = dict(
                    P=(15, 0, 3, 2, 1)[i],
                    mode=("FULL", "REDUCED")[i % 2],
                    local_sum=_ps.LOCAL_SUMS[i % 4],
                    nu_min=-3,
                    nu_max=5,
                    t_inc=16,
                    omega=(4, 19)[i % 2],
                    theta=4,
                    phi=(0, 6, 15, 8, 3)[i],
                    psi=14 if A else 0,
                )
                results, delta, hybrid = _evaluate(cube, x, A, testing=True)
                h = _header(cube.shape, x, A)
                constants = model["const"].ImageConstants(h)
                predictor = model["pred"].Predictor(h, constants, cube.astype(np.int64))
                predictor.run_predictor()
                ref = predictor.get_predictor_output()
                if not np.array_equal(ref, delta):
                    raise RuntimeError(f"Mapped index mismatch on cube {i}, A={A}")
                reconstructed = predictor.clipped_quantizer_bin_center.copy()
                reconstructed[0, 0, :] = cube[0, 0, :]
                max_err = int(np.max(np.abs(reconstructed - cube.astype(np.int64))))
                for name, cls in encoders.items():
                    header = _header_length(h, name)
                    coder = cls(h, constants, ref)
                    coder.run_encoder()
                    payload = len(coder.bitstream)
                    pad = (-(header + payload)) % 64
                    expected = dict(
                        bits=header + payload + pad,
                        header_bits=header,
                        body_bits=payload,
                        pad_bits=pad,
                        max_abs_error=max_err,
                    )
                    if results[name] != expected or (name == "hybrid" and hybrid != coder.bitstream.to01()):
                        raise RuntimeError(
                            f"Mismatch for {name} on cube {i}, A={A}: {results[name]} vs {expected}"
                        )
                    count += 1

        # Long zero runs exercise segment boundaries, runs terminated by
        # nonzero blocks, short final runs and an incomplete last block.
        d = np.zeros((1, 72 * _J + 5, 1), dtype=np.uint16)
        d[0, [3 * _J, 11 * _J, 65 * _J, 67 * _J], 0] = [1, 4, 65000, 7]
        h = _header(d.shape, x, A)
        _header_length(h, "block")
        coder = BlockAdaptiveEncoder(h, model["const"].ImageConstants(h), d.astype(np.int64))
        coder.run_encoder()
        if _block_bits(d) != len(coder.bitstream):
            raise RuntimeError("Zero-run block-adaptive check failed")
    return {"reference_comparisons": count, "zero_block_segments": "passed"}
