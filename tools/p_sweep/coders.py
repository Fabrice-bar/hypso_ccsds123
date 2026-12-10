"""
Exact body lengths of the three CCSDS 123.0-B-2 entropy coders, from the mapped quantizer
indices delta (Y, X, Z) of one predictor run (fast_engine.compress(..., want_delta=True)).

delta does not depend on the entropy coder or on the sample encoding order (the predictor
is the same in every case), so one predictor run gives the rate of every coder setting.
Each function mirrors the NTNU model's encoder (ccsds123_i2_hlm: sa_encoder.py,
hybrid_encoder.py through fast_engine, ba_encoder.py) and returns the number of body bits
it would write, without writing them. coder_sweep.py --verify checks every function against
the model's own encoders, bit count for bit count, on small crops.

Order: ORDER_BI with sub-frame interleaving depth M (M = 1 is BIL, M = Z is BIP), or ORDER_BSQ.
"""

import math

import numpy as np

from fast_engine import _bitlen, build_tables, njit

ORDER_BI, ORDER_BSQ = 0, 1
BLOCK_CODE = {8: 0, 16: 1, 32: 2, 64: 3}


# ----------------------------------------------------------------------------
# Sample-adaptive coder (Blue Book 5.4.3.2; model sa_encoder.py)
# ----------------------------------------------------------------------------

@njit(cache=True)
def sa_bits(delta, D, umax, gstar, g0, kpp):
    """Body bits of the sample-adaptive coder. kpp = accumulator init table k'' per band.
    The coder state of each band depends only on that band's samples in t order, so the
    total does not depend on the sample encoding order."""
    Y, X, Z = delta.shape
    T = Y * X
    bits = np.int64(D) * Z  # t = 0: raw D-bit value in every band
    if T == 1:
        return bits
    acc = np.empty(Z, dtype=np.int64)
    c = np.int64(1) << g0
    for z in range(Z):
        k2 = np.int64(kpp[z])
        k1 = k2 if k2 <= 30 - D else 2 * k2 + D - 30
        acc[z] = ((np.int64(3) << (k1 + 6)) - 49) * c // 128
    resc = (np.int64(1) << gstar) - 1
    for t in range(1, T):
        y = t // X
        x = t - y * X
        if t > 1:
            yp = (t - 1) // X
            xp = (t - 1) - yp * X
            if c == resc:
                c = (c + 1) // 2
                for z in range(Z):
                    acc[z] = (acc[z] + np.int64(delta[yp, xp, z]) + 1) // 2
            else:
                c += 1
                for z in range(Z):
                    acc[z] += np.int64(delta[yp, xp, z])
        cc = c * 49 // 128
        for z in range(Z):
            a = acc[z]
            if 2 * c > a + cc:
                k = 0
            else:
                k = _bitlen((a + cc) // c) - 1
                if k > D - 2:
                    k = D - 2
            j = np.int64(delta[y, x, z])
            zeros = j >> k
            if zeros < umax:
                bits += zeros + 1 + k
            else:
                bits += umax + D
    return bits


# ----------------------------------------------------------------------------
# Hybrid coder (Blue Book 5.4.3.3; the same steps as fast_engine's encoder)
# ----------------------------------------------------------------------------

@njit(cache=True)
def _hy_sample(j, z, t, cnt, acc, state, D, umax, gstar, resc, kmax, child, wval, wlen, limit, thr):
    """Bits for one sample; updates acc and state. Returns -1 / -2 on the engine's errors."""
    if t == 0:
        n = _bitlen(j)
        return n if n > D else D
    bits = 0
    c_prev = cnt[t - 1]
    c = cnt[t]
    if c_prev == resc:
        bits += 1
        acc[z] = (acc[z] + 4 * j + 1) // 2
    else:
        acc[z] = acc[z] + 4 * j
    a = acc[z]
    if a * 16384 >= thr[0] * c:
        v = (a + c * 49 // 32) // c
        k = _bitlen(v) - 3
        if k > kmax:
            k = kmax
        if k < 2:
            return -1
        zeros = j >> k
        bits += (k + 1 + zeros) if zeros < umax else (D + umax)
    else:
        ci = -2
        for i in range(15, -1, -1):
            if a * 16384 < c * thr[i]:
                ci = i
                break
        if j <= limit[ci]:
            sym = j
        else:
            sym = 13
            zeros = j - limit[ci] - 1
            bits += (1 + zeros) if zeros < umax else (D + umax)
        nxt = child[ci, state[ci], sym]
        if nxt < 0:
            return -2
        if wlen[ci, nxt] >= 0:
            n = _bitlen(wval[ci, nxt])
            bits += n if n > wlen[ci, nxt] else wlen[ci, nxt]
            state[ci] = 0
        else:
            state[ci] = nxt
    return bits


@njit(cache=True)
def hybrid_bits(delta, D, umax, gstar, g0, order, M, child, wval, wlen, fval, flen, limit, thr):
    """Body bits of the hybrid coder (image tail included). Negative = the engine would stop."""
    Y, X, Z = delta.shape
    T = Y * X
    acc = np.empty(Z, dtype=np.int64)
    acc[:] = 4 * (np.int64(1) << g0)
    resc = (np.int64(1) << gstar) - 1
    cnt = np.empty(T, dtype=np.int64)
    cnt[0] = np.int64(1) << g0
    for t in range(1, T):
        cnt[t] = (cnt[t - 1] + 1) // 2 if cnt[t - 1] == resc else cnt[t - 1] + 1
    kmax = max(D - 2, 2)
    state = np.zeros(16, dtype=np.int64)
    bits = np.int64(0)
    if order == ORDER_BSQ:
        for z in range(Z):
            for y in range(Y):
                for x in range(X):
                    b = _hy_sample(np.int64(delta[y, x, z]), z, x + y * X, cnt, acc, state, D, umax, gstar, resc,
                                   kmax, child, wval, wlen, limit, thr)
                    if b < 0:
                        return b
                    bits += b
    else:
        n_i = (Z + M - 1) // M
        for y in range(Y):
            for ii in range(n_i):
                z0 = ii * M
                z1 = min((ii + 1) * M, Z)
                for x in range(X):
                    for z in range(z0, z1):
                        b = _hy_sample(np.int64(delta[y, x, z]), z, x + y * X, cnt, acc, state, D, umax, gstar,
                                       resc, kmax, child, wval, wlen, limit, thr)
                        if b < 0:
                            return b
                        bits += b
    for i in range(16):
        if flen[i, state[i]] < 0:
            return -3
        n = _bitlen(fval[i, state[i]])
        bits += n if n > flen[i, state[i]] else flen[i, state[i]]
    for z in range(Z):
        n = _bitlen(acc[z])
        bits += n if n > 2 + D + gstar else 2 + D + gstar
    return bits + 1


# ----------------------------------------------------------------------------
# Block-adaptive coder (CCSDS 121.0 Rice coder as used by 123.0-B-2; model ba_encoder.py)
# ----------------------------------------------------------------------------

@njit(cache=True)
def _ba_block(blk, J, D, id_bits, kmax):
    """Shortest of no-compression, second extension and sample splitting k = 0..kmax."""
    best = id_bits + J * D  # no compression
    # second extension
    se = id_bits + 1
    for i in range(0, J, 2):
        d0 = blk[i]
        d1 = blk[i + 1]
        tr = (d0 + d1) * (d0 + d1 + 1) // 2 + d1
        if tr >= J * D:
            se = id_bits + 1 + (J + 1) * D
            break
        se += tr + 1
    if se < best:
        best = se
    for k in range(kmax + 1):
        idl = _bitlen(k + 1)
        if idl < id_bits:
            idl = id_bits
        fs = 0
        n = 0
        for i in range(J):
            zeros = blk[i] >> k
            if zeros > J * D or fs > J * D:
                fs += 2 * (J + 1) * D
                break
            fs += zeros + 1
            n += 1
        L = idl + fs + k * n
        if L < best:
            best = L
    return best


@njit(cache=True)
def _ba_feed(blk, num, J, D, r, id_bits, kmax, prev):
    """Process block number num; prev[0] = zero-block run count before it. Returns its bits."""
    sos = ((num % r) % 64) == 0
    zero = True
    for i in range(J):
        if blk[i] != 0:
            zero = False
            break
    if zero and not sos:
        prev[0] += 1
        return 0
    bits = 0
    cnt = prev[0] if num > 0 else 0
    if cnt > 0:
        bits += id_bits + 1
        if cnt <= 4:
            bits += cnt
        elif sos:
            bits += 5
        else:
            bits += cnt + 1
    if zero:  # zero block at the start of a segment
        prev[0] = 1
        return bits
    prev[0] = 0
    return bits + _ba_block(blk, J, D, id_bits, kmax)


@njit(cache=True)
def ba_bits(delta, D, J, r, restricted, order, M):
    """Body bits of the block-adaptive coder (reference sample interval r, 1..4096)."""
    Y, X, Z = delta.shape
    lo = 1 if restricted else 3
    id_bits = max(int(math.ceil(math.log2(D))), lo)
    if restricted:
        kmax = -1 if D <= 2 else 1
    else:
        kmax = 5 if D <= 8 else (13 if D <= 16 else 29)
    blk = np.zeros(J, dtype=np.int64)
    prev = np.zeros(1, dtype=np.int64)
    bits = np.int64(0)
    fill = 0
    num = 0
    if order == ORDER_BSQ:
        for z in range(Z):
            for y in range(Y):
                for x in range(X):
                    blk[fill] = delta[y, x, z]
                    fill += 1
                    if fill == J:
                        bits += _ba_feed(blk, num, J, D, r, id_bits, kmax, prev)
                        num += 1
                        fill = 0
    else:
        n_i = (Z + M - 1) // M
        for y in range(Y):
            for ii in range(n_i):
                z0 = ii * M
                z1 = min((ii + 1) * M, Z)
                for x in range(X):
                    for z in range(z0, z1):
                        blk[fill] = delta[y, x, z]
                        fill += 1
                        if fill == J:
                            bits += _ba_feed(blk, num, J, D, r, id_bits, kmax, prev)
                            num += 1
                            fill = 0
    if fill > 0:  # last block padded with zeros
        for i in range(fill, J):
            blk[i] = 0
        bits += _ba_feed(blk, num, J, D, r, id_bits, kmax, prev)
    if prev[0] > 0:
        bits += id_bits + 1 + (prev[0] if prev[0] <= 4 else 5)
    return bits


# ----------------------------------------------------------------------------
# Python side
# ----------------------------------------------------------------------------

_T = {}


def tables(M):
    if "t" not in _T:
        _T["t"] = build_tables(M["henc_tables"])
    return _T["t"]


def body_bits(delta, D, spec, M_mod):
    """spec: dict(coder='hybrid'|'sa'|'ba', order='bil'|'bip'|'bsq', umax, gstar, g0, K, J, r)."""
    Z = delta.shape[2]
    order = ORDER_BSQ if spec["order"] == "bsq" else ORDER_BI
    Msub = Z if spec["order"] == "bip" else 1
    if spec["coder"] == "hybrid":
        child, wval, wlen, fval, flen, limit, thr = tables(M_mod)
        b = hybrid_bits(delta, D, spec["umax"], spec["gstar"], spec["g0"], order, Msub,
                        child, wval, wlen, fval, flen, limit, thr)
        if b < 0:
            raise RuntimeError(f"hybrid coder cannot code this image with {spec} (engine error {-b})")
        return int(b)
    if spec["coder"] == "sa":
        kpp = np.full(Z, spec["K"], dtype=np.int64)
        return int(sa_bits(delta, D, spec["umax"], spec["gstar"], spec["g0"], kpp))
    if spec["coder"] == "ba":
        return int(ba_bits(delta, D, spec["J"], spec["r"], False, order, Msub))
    raise ValueError(spec["coder"])


def set_coder(h, hd, spec):
    """Put the coder settings of spec into a model Header (made by p_sweep.make_header)."""
    o = spec["order"]
    if o == "bil":
        h.set_encoding_order_bil()
    elif o == "bip":
        h.set_encoding_order_bip()
    else:
        h.set_sample_encoding_order(hd.SampleEncodingOrder.BSQ)
    if spec["coder"] in ("hybrid", "sa"):
        h.set_entropy_coder_type(hd.EntropyCoderType.HYBRID if spec["coder"] == "hybrid" else hd.EntropyCoderType.SAMPLE_ADAPTIVE)
        h.set_unary_length_limit(spec["umax"])
        h.set_rescaling_counter_size(spec["gstar"])
        h.set_initial_count_exponent(spec["g0"])
        if spec["coder"] == "sa":
            h.set_accumulator_init_constant(spec["K"])
            h.set_accumulator_init_table_flag(hd.AccumulatorInitTableFlag.NOT_INCLUDED)
            h.set_accumulator_init_table_to_default()
    else:
        h.set_entropy_coder_type(hd.EntropyCoderType.BLOCK_ADAPTIVE)
        h.set_block_size(BLOCK_CODE[spec["J"]])
        h.set_restricted_code_options_flag(hd.RestrictedCodeOptionsFlag.UNRESTRICTED)
        h.set_reference_sample_interval(spec["r"])
    return h


def spec_name(spec):
    if spec["coder"] == "hybrid":
        return f"hybrid {spec['order'].upper()} Umax{spec['umax']} g*{spec['gstar']} g0{spec['g0']}"
    if spec["coder"] == "sa":
        return f"SA {spec['order'].upper()} Umax{spec['umax']} g*{spec['gstar']} g0{spec['g0']} K{spec['K']}"
    return f"BA {spec['order'].upper()} J{spec['J']} r{spec['r']}"
