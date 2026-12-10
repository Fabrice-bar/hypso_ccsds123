#!/usr/bin/env python3
"""
Stream decoder for the decode check: compressed file in, decoded cube out, without the
original image.

  header   parsed from the stream with the NTNU model's own header reader, then written back
           and compared with the stream bit for bit (header length found that way)
  entropy  a hybrid-coder DECODER written for this check (it shares no code with the encoders):
           the stream is read backwards from its end, as the standard intends - the image tail
           gives the final accumulators and the flush words, every rescaling bit lets the
           accumulators run back, and the low-entropy codewords are read in reverse through
           tries built from the model's code tables. A consistency check at the end: every
           accumulator must arrive back at its initial value, and the read position at the end
           of the header.
  predictor the fast engine's predictor, copied verbatim (make_decoder_kernel) but driven by the
           decoded mapped quantizer indices instead of the samples; the inverse index mapping
           (Blue Book 4.11) and the reconstruction are written here.

So the check shows that the stream alone gives the decoded image, and that the encoder's
reported reconstruction s' is what a decoder gets. It is not independent of the predictor
arithmetic (that part is the fast engine's, itself bit-exact with the model); an external
decoder is still the stronger check.

Supported: what the fast engine encodes (hybrid coder, BI order, no periodic error updates,
no supplementary tables).

Use
    python tools/p_sweep/ccsds_decode.py --model-dir . --results results/transfer_c
        decodes every streams/<run>.bin of that folder and compares it with recon/<run>.npy
        (and, with --images, with the original cube within the error limit m of every sample)
    python tools/p_sweep/ccsds_decode.py --model-dir . --stream f.bin --out decoded.npy
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p_sweep as ps  # noqa: E402
from fast_engine import (FID_CODE, I_C, I_D, I_FID, I_FULL, I_G0, I_GSTAR, I_LS, I_M, I_OMEGA, I_P, I_PHIST,  # noqa: E402
                         I_R, I_RECON, I_SMAX, I_SMID, I_SMIN, I_THETA, I_UMAX, I_WCUSTOM, I_WMAX, I_WMIN, I_X, I_Y,
                         I_Z, I_DELTA, LS_CODE, MH, N_PRM, S_ABS, S_N, S_REL, S_TIE, _bitlen, _clip, _sign, njit)

SYM = {c: i for i, c in enumerate("0123456789ABC")}
SYM["X"] = 13


# ----------------------------------------------------------------------------
# Hybrid decoder (reads the body backwards)
# ----------------------------------------------------------------------------

def reverse_tries(M):
    """Per code i: tries over the REVERSED bits of each codeword (body codes and flush words),
    with the input-symbol string of each leaf."""
    tm = M["henc_tables"]
    tm.tables_init()

    def build(inputs, outputs, root_empty):
        nodes = [[-1, -1]]
        leaf = [-1]
        strings = []
        for inp, outp in zip(inputs, outputs):
            inp, outp = str(inp).strip(), str(outp).strip()
            if inp == "Z" or outp == "Z":
                continue
            n, h = outp.split("'h")
            bits = bin(int(h, 16))[2:].zfill(int(n))
            s = "" if (root_empty and inp == "<root>") else inp
            strings.append([SYM[c] for c in s])
            node = 0
            for b in reversed(bits):
                b = int(b)
                if nodes[node][b] < 0:
                    nodes.append([-1, -1])
                    leaf.append(-1)
                    nodes[node][b] = len(nodes) - 1
                node = nodes[node][b]
            if leaf[node] >= 0:
                raise RuntimeError("two codewords end at the same reversed path")
            leaf[node] = len(strings) - 1
        return nodes, leaf, strings

    out = []
    for i in range(16):
        out.append((build(tm.code_table_input[i], tm.code_table_output[i], False),
                    build(tm.flush_table_prefix[i], tm.flush_table_word[i], True)))
    nn = max(max(len(c[0]), len(f[0])) for c, f in out)
    ns = max(max(len(c[2]), len(f[2])) for c, f in out)
    ls = max(max([len(s) for s in c[2]] + [len(s) for s in f[2]] + [1]) for c, f in out)
    arr = {}
    for nm, k in (("c", 0), ("f", 1)):
        child = np.full((16, nn, 2), -1, dtype=np.int64)
        leaf = np.full((16, nn), -1, dtype=np.int64)
        strs = np.zeros((16, ns, ls), dtype=np.int64)
        slen = np.zeros((16, ns), dtype=np.int64)
        for i in range(16):
            nodes, lf, strings = out[i][k]
            child[i, :len(nodes)] = np.array(nodes, dtype=np.int64)
            leaf[i, :len(lf)] = np.array(lf, dtype=np.int64)
            for e, s in enumerate(strings):
                strs[i, e, :len(s)] = s
                slen[i, e] = len(s)
        arr[nm] = (child, leaf, strs, slen)
    limit = np.asarray(tm.input_symbol_limit, dtype=np.int64)
    thr = np.asarray(tm.threshold, dtype=np.int64)
    return arr, limit, thr, ls


@njit(cache=True)
def _read_back(bits, p, n):
    v = np.int64(0)
    for i in range(p - n, p):
        v = (v << 1) | bits[i]
    return v, p - n


@njit(cache=True)
def _rgpo2_back(bits, p, k, D, umax):
    """Inverse of the reversed GPO2 code (written forward: k low bits, '1', zeros)."""
    zeros = 0
    while True:
        p -= 1
        if bits[p] == 1:
            break
        zeros += 1
        if zeros == umax:
            v, p = _read_back(bits, p, D)
            return v, p
    if k > 0:
        lo, p = _read_back(bits, p, k)
        return (np.int64(zeros) << k) | lo, p
    return np.int64(zeros), p


@njit(cache=True)
def _trie_back(bits, p, child, leaf, i, lo):
    node = 0
    while True:
        if p <= lo:
            return -1, p
        p -= 1
        node = child[i, node, bits[p]]
        if node < 0:
            return -1, p
        if leaf[i, node] >= 0:
            return leaf[i, node], p


@njit(cache=True)
def _dec_sample(bits, p, y, x, z, X, D, umax, kmax, resc, cnt, acc, cchild, cleaf, cstr, clen, limit, thr,
                delta, stack, sp, lo):
    """Decode one sample going backwards. Returns (error code, new position)."""
    t = x + y * X
    if t == 0:
        v, p = _read_back(bits, p, D)
        delta[y, x, z] = v
        return 0, p
    c = cnt[t]
    a = acc[z]
    if a * 16384 >= thr[0] * c:
        vv = (a + c * 49 // 32) // c
        k = _bitlen(vv) - 3
        if k > kmax:
            k = kmax
        if k < 2:
            return 3, p
        j, p = _rgpo2_back(bits, p, k, D, umax)
    else:
        ci = -2
        for i in range(15, -1, -1):
            if a * 16384 < c * thr[i]:
                ci = i
                break
        if sp[ci] == 0:
            e, p = _trie_back(bits, p, cchild, cleaf, ci, lo)
            if e < 0:
                return 4, p
            for q in range(clen[ci, e]):
                stack[ci, sp[ci]] = cstr[ci, e, q]
                sp[ci] += 1
        sp[ci] -= 1
        sym = stack[ci, sp[ci]]
        if sym == 13:
            r, p = _rgpo2_back(bits, p, 0, D, umax)
            j = limit[ci] + 1 + r
        else:
            j = sym
    delta[y, x, z] = j
    if cnt[t - 1] == resc:
        b, p = _read_back(bits, p, 1)
        acc[z] = 2 * a - 4 * j - b
    else:
        acc[z] = a - 4 * j
    if p < lo:
        return 6, p
    return 0, p


@njit(cache=True)
def hybrid_decode_kernel(bits, start, end, Y, X, Z, D, umax, gstar, g0, M, bsq,
                         cchild, cleaf, cstr, clen, fchild, fleaf, fstr, flen_, limit, thr, delta, stack, sp):
    """Fill delta (Y, X, Z) from bits[start:end] (end = just after the final '1'), reading
    backwards. Returns (error code, final read position, accumulators not back at their start)."""
    p = end - 1
    if bits[p] != 1:
        return 1, p, 0
    W = 2 + D + gstar
    acc = np.empty(Z, dtype=np.int64)
    for z in range(Z - 1, -1, -1):
        acc[z], p = _read_back(bits, p, W)
    for i in range(15, -1, -1):
        e, p = _trie_back(bits, p, fchild, fleaf, i, start)
        if e < 0:
            return 2, p, 0
        sp[i] = 0
        for q in range(flen_[i, e]):
            stack[i, sp[i]] = fstr[i, e, q]
            sp[i] += 1
    T = Y * X
    resc = (np.int64(1) << gstar) - 1
    cnt = np.empty(T, dtype=np.int64)
    cnt[0] = np.int64(1) << g0
    for t in range(1, T):
        cnt[t] = (cnt[t - 1] + 1) // 2 if cnt[t - 1] == resc else cnt[t - 1] + 1
    kmax = max(D - 2, 2)
    if bsq:
        for z in range(Z - 1, -1, -1):
            for y in range(Y - 1, -1, -1):
                for x in range(X - 1, -1, -1):
                    code, p = _dec_sample(bits, p, y, x, z, X, D, umax, kmax, resc, cnt, acc, cchild, cleaf, cstr,
                                          clen, limit, thr, delta, stack, sp, start)
                    if code:
                        return code, p, 0
    else:
        n_i = (Z + M - 1) // M
        for y in range(Y - 1, -1, -1):
            for ii in range(n_i - 1, -1, -1):
                z0 = ii * M
                z1 = min((ii + 1) * M, Z)
                for x in range(X - 1, -1, -1):
                    for z in range(z1 - 1, z0 - 1, -1):
                        code, p = _dec_sample(bits, p, y, x, z, X, D, umax, kmax, resc, cnt, acc, cchild, cleaf,
                                              cstr, clen, limit, thr, delta, stack, sp, start)
                        if code:
                            return code, p, 0
    bad = 0
    for z in range(Z):
        if acc[z] != 4 * (np.int64(1) << g0):
            bad += 1
    for i in range(16):
        if sp[i] != 0:
            return 5, p, bad
    return 0, p, bad


# ----------------------------------------------------------------------------
# Predictor on decoded values
# ----------------------------------------------------------------------------

@njit(cache=True)
def predictor_decode_kernel(dl, prm, pstar, rho, wexp, alim, rlim, phi, psi, winit, out, mstat, phist):
    """The fast engine's predictor (copied verbatim from fast_engine.compress_kernel by
    make_decoder_kernel) driven by the decoded mapped quantizer indices dl instead of the
    original samples. Fills out (Y, X, Z) with the decoded samples and returns it."""
    Y, X, Z, D = prm[I_Y], prm[I_X], prm[I_Z], prm[I_D]
    smin, smax, smid = prm[I_SMIN], prm[I_SMAX], prm[I_SMID]
    P, C, full, lstype, fid = prm[I_P], prm[I_C], prm[I_FULL], prm[I_LS], prm[I_FID]
    om, R, wmin, wmax, theta = prm[I_OMEGA], prm[I_R], prm[I_WMIN], prm[I_WMAX], prm[I_THETA]
    umax, gstar, g0, M = prm[I_UMAX], prm[I_GSTAR], prm[I_G0], prm[I_M]
    wcustom = prm[I_WCUSTOM]
    want_recon, want_phist = prm[I_RECON], prm[I_PHIST]
    want_delta = prm[I_DELTA]
    off = 3 if full == 1 else 0
    dyn = np.int64(1) << D
    two_om = np.int64(1) << om
    half_r = np.int64(1) << (R - 1) if R < 64 else np.int64(0)
    hr_lo = (np.int64(1) << (om + 2)) * smin
    hr_hi = (np.int64(1) << (om + 2)) * smax + (np.int64(1) << (om + 1))
    hr_add = (np.int64(1) << (om + 2)) * smid + (np.int64(1) << (om + 1))

    # predictor state: only what later samples read back
    sr = np.zeros((2, X, Z), dtype=np.int64)  # sample representatives, rows y % 2
    W = np.zeros((Z, C), dtype=np.int64)  # weights of the previous t, per band
    U = np.zeros((Z, C), dtype=np.int64)  # local differences, per band
    err = np.zeros(Z, dtype=np.int64)  # double-resolution prediction error of the previous t
    ls_cur = np.zeros(Z, dtype=np.int64)  # local sums of the current t (read by band z+1)
    mqi = np.zeros((X, Z), dtype=np.int64)  # predictor output for the current line

    for y in range(Y):
        r = y & 1
        rp = r ^ 1
        # ------------------------------ predictor, line y (BIP) ------------------------------
        for x in range(X):
            t = x + y * X
            for z in range(Z):
                j = np.int64(dl[y, x, z])

                # local sum (Predictor.__calculate_local_sum)
                lsum = np.int64(-1)
                if t > 0:
                    if lstype == 0:  # wide neighbor
                        if y > 0 and 0 < x and x < X - 1:
                            lsum = sr[r, x - 1, z] + sr[rp, x - 1, z] + sr[rp, x, z] + sr[rp, x + 1, z]
                        elif y == 0 and x > 0:
                            lsum = sr[r, x - 1, z] * 4
                        elif y > 0 and x == 0:
                            lsum = (sr[rp, x, z] + sr[rp, x + 1, z]) * 2
                        elif y > 0 and x == X - 1:
                            lsum = sr[r, x - 1, z] + sr[rp, x - 1, z] + sr[rp, x, z] * 2
                    elif lstype == 1:  # narrow neighbor
                        if y > 0 and 0 < x and x < X - 1:
                            lsum = sr[rp, x - 1, z] + sr[rp, x, z] * 2 + sr[rp, x + 1, z]
                        elif y == 0 and x > 0 and z > 0:
                            lsum = sr[r, x - 1, z - 1] * 4
                        elif y > 0 and x == 0:
                            lsum = (sr[rp, x, z] + sr[rp, x + 1, z]) * 2
                        elif y > 0 and x == X - 1:
                            lsum = (sr[rp, x - 1, z] + sr[rp, x, z]) * 2
                        elif y == 0 and x > 0 and z == 0:
                            lsum = smid * 4
                    elif lstype == 2:  # wide column
                        if y > 0:
                            lsum = sr[rp, x, z] * 4
                        elif y == 0 and x > 0:
                            lsum = sr[r, x - 1, z] * 4
                    else:  # narrow column
                        if y > 0:
                            lsum = sr[rp, x, z] * 4
                        elif y == 0 and x > 0 and z > 0:
                            lsum = sr[r, x - 1, z - 1] * 4
                        elif y == 0 and x > 0 and z == 0:
                            lsum = smid * 4
                    ls_cur[z] = lsum

                # weights (Predictor.__calculate_weight_vector); uses U and err of t-1,
                # so it runs before U is overwritten with this t's local differences
                if t == 1 and wcustom == 1:  # Predictor.__init_weights, custom
                    for i in range(C):
                        W[z, i] = winit[z, i]
                elif t == 1:
                    for i in range(C):
                        W[z, i] = 0
                    if z > 0 and pstar[z] > 0:
                        W[z, off] = two_om * 7 // 8
                        for i in range(1, pstar[z]):
                            W[z, off + i] = W[z, off + i - 1] // 8
                elif t >= 2:
                    sp = 1 if err[z] >= 0 else -1
                    for i in range(C):
                        # floor(sp * u * 2^-(rho + offset)) done exactly with shifts
                        e = rho[t - 1] + wexp[z, i]
                        v = sp * U[z, i]
                        if e >= 0:
                            f = v >> e
                        else:
                            f = v << (-e)
                        W[z, i] = _clip(W[z, i] + (f + 1) // 2, wmin, wmax)

                # local differences (Predictor.__calculate_local_difference_vector)
                if t > 0:
                    if full == 1:
                        if x > 0 and y > 0:
                            U[z, 0] = 4 * sr[rp, x, z] - lsum
                            U[z, 1] = 4 * sr[r, x - 1, z] - lsum
                            U[z, 2] = 4 * sr[rp, x - 1, z] - lsum
                        elif x == 0 and y > 0:
                            U[z, 0] = 4 * sr[rp, x, z] - lsum
                            U[z, 1] = 4 * sr[rp, x, z] - lsum
                            U[z, 2] = 4 * sr[rp, x, z] - lsum
                        else:
                            U[z, 0] = 0
                            U[z, 1] = 0
                            U[z, 2] = 0
                    if z > 0 and pstar[z] > 0:
                        U[z, off] = 4 * sr[r, x, z - 1] - ls_cur[z - 1]
                        for i in range(1, pstar[z]):
                            U[z, off + i] = U[z - 1, off + i - 1]

                # prediction
                hr = np.int64(-1)
                if t > 0:
                    if full == 0 and z == 0:
                        d = np.int64(0)
                    else:
                        d = np.int64(0)
                        for i in range(C):
                            d += W[z, i] * U[z, i]
                    v = d + two_om * (lsum - 4 * smid)
                    if R < 64 and (v < -half_r or v >= half_r):
                        v = ((v + half_r) % (2 * half_r)) - half_r
                    hr = _clip(v + hr_add, hr_lo, hr_hi)
                    drp = hr >> (om + 1)
                elif t == 0 and P > 0 and z > 0:
                    drp = 2 * np.int64(out[y, x, z - 1])  # exact at t = 0
                else:
                    drp = 2 * smid
                pred = drp >> 1

                # maximum error
                if fid == 0:
                    m = np.int64(0)
                elif fid == 1:
                    m = alim[y, z]
                elif fid == 2:
                    m = rlim[y, z] * pred // dyn
                else:
                    ma = alim[y, z]
                    mr = rlim[y, z] * pred // dyn
                    m = min(ma, mr)
                    if t > 0:
                        if mr < ma:
                            mstat[S_REL] += 1
                        elif ma < mr:
                            mstat[S_ABS] += 1
                        else:
                            mstat[S_TIE] += 1
                if t > 0:
                    mstat[min(m, MH - 1)] += 1
                    mstat[S_N] += 1
                    if want_phist == 1:
                        phist[pred] += 1

                # inverse of the mapped quantizer index (Blue Book 4.11): delta -> q
                if t == 0:
                    lo_room = pred - smin
                    hi_room = smax - pred
                else:
                    lo_room = (pred - smin + m) // (2 * m + 1)
                    hi_room = (smax - pred + m) // (2 * m + 1)
                th = min(lo_room, hi_room)
                if j > 2 * th:
                    q = (j - th) if lo_room <= hi_room else -(j - th)
                elif j % 2 == 0:
                    q = j // 2 if drp % 2 == 0 else -(j // 2)
                else:
                    q = -((j + 1) // 2) if drp % 2 == 0 else (j + 1) // 2

                # decoded sample: exact at t = 0, clipped bin centre after
                if t == 0:
                    s = pred + q
                    cq = np.int64(-1)  # as the encoder (unused at t = 0)
                    srv = s
                    out[y, x, z] = s
                else:
                    if m == 0:
                        cq = pred + q
                    else:
                        cq = _clip(pred + q * (2 * m + 1), smin, smax)
                    if phi[z] == 0 and psi[z] == 0:
                        srv = cq
                    else:
                        dsr = (4 * ((np.int64(1) << theta) - phi[z]) * (cq * two_om - _sign(q) * m * psi[z] * (np.int64(1) << (om - theta)))
                               + phi[z] * hr - phi[z] * (np.int64(1) << (om + 1))) >> (om + theta + 1)
                        srv = (dsr + 1) // 2
                    out[y, x, z] = cq
                sr[r, x, z] = srv
                err[z] = 2 * cq - drp
    return out


# ----------------------------------------------------------------------------
# Python side
# ----------------------------------------------------------------------------

ERR = {1: "the body does not end in '1'", 2: "no flush word matches", 3: "high-entropy code parameter k < 2",
       4: "no low-entropy codeword matches", 5: "low-entropy symbols left over at the start",
       6: "read past the start of the body"}
_TRIES = {}


def parse_header(data, M):
    """Header object read from the stream by the model's own reader, and its length in bits.
    The reader wants the header alone, and the header is a whole number of bytes, so the
    shortest byte prefix that it reads completely and that writes back to the same bits is
    the header."""
    hd = M["hd"]
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "header.bin"
        for nbytes in range(12, min(len(data), 1 << 16) + 1):
            fp.write_bytes(data[:nbytes])
            h = hd.Header()
            try:
                with ps._silenced():
                    h.set_config_from_file(str(fp))
            except Exception:
                continue
            hb = np.array([int(c) for c in h.get_header_bitstreams()[0].to01()], dtype=np.uint8)
            if len(hb) == 8 * nbytes and np.array_equal(bits[:len(hb)], hb):
                return h, len(hb), True, bits
    raise RuntimeError("no header found at the start of the stream")


def decode(data, M):
    """Decode a compressed file (bytes). Returns (cube (Y, X, Z) int64, info dict)."""
    hd = M["hd"]
    t0 = time.perf_counter()
    h, L, same_header, bits = parse_header(data, M)
    if h.entropy_coder_type != hd.EntropyCoderType.HYBRID:
        raise NotImplementedError("only the hybrid coder")
    if h.periodic_error_updating_flag != hd.PeriodicErrorUpdatingFlag.NOT_USED:
        raise NotImplementedError("periodic error limit updating")
    consts = M["const"].ImageConstants(h)
    D = int(consts.dynamic_range_bits)
    X, Y, Z = h.get_x_size(), (h.y_size or 2**16), (h.z_size or 2**16)
    umax = h.unary_length_limit + 32 * (h.unary_length_limit == 0)
    gstar = h.rescaling_counter_size + 4
    g0 = h.initial_count_exponent + 8 * (h.initial_count_exponent == 0)
    bsq = h.sample_encoding_order == hd.SampleEncodingOrder.BSQ
    Msub = max(int(h.sub_frame_interleaving_depth or 0), 1) if not bsq else 1
    nz1 = np.flatnonzero(bits)
    end = int(nz1[-1]) + 1
    if "t" not in _TRIES:
        _TRIES["t"] = reverse_tries(M)
    arr, limit, thr, ls = _TRIES["t"]
    cc, cl, cs, cn = arr["c"]
    fc, fl, fs, fn = arr["f"]
    delta = np.zeros((Y, X, Z), dtype=np.int64)
    stack = np.zeros((16, max(4 * ls, 64)), dtype=np.int64)
    sp = np.zeros(16, dtype=np.int64)
    b64 = bits.astype(np.int64)
    code, pos, bad = hybrid_decode_kernel(b64, L, end, Y, X, Z, D, umax, gstar, g0, Msub, bsq, cc, cl, cs, cn,
                                          fc, fl, fs, fn, limit, thr, delta, stack, sp)
    if code:
        raise RuntimeError(f"hybrid decoder: {ERR.get(code, code)} (bit {pos})")
    t1 = time.perf_counter()

    # predictor constants from the model, as fast_engine.compress
    p = M["pred"].Predictor(h, consts, None)
    p._Predictor__init_predictor_constants()
    C = int(p.local_difference_values_num)
    wexp = np.round(np.asarray(p.weight_exponent_offset, dtype=np.float64).reshape(Z, C)).astype(np.int64) if C > 0 else np.zeros((Z, 1), dtype=np.int64)
    prm = np.zeros(N_PRM, dtype=np.int64)
    prm[I_Y], prm[I_X], prm[I_Z], prm[I_D] = Y, X, Z, D
    prm[I_SMIN], prm[I_SMAX], prm[I_SMID] = consts.lower_sample_limit, consts.upper_sample_limit, consts.middle_sample_value
    prm[I_P], prm[I_C] = h.prediction_bands_num, max(C, 1)
    prm[I_FULL] = int(h.prediction_mode == hd.PredictionMode.FULL)
    prm[I_LS] = LS_CODE[hd.LocalSumType(h.local_sum_type).name]
    prm[I_FID] = FID_CODE[hd.QuantizerFidelityControlMethod(h.quantizer_fidelity_control_method).name]
    prm[I_OMEGA], prm[I_R] = p.weight_component_resolution, p.register_size
    prm[I_WMIN], prm[I_WMAX] = p.weight_min, p.weight_max
    prm[I_THETA] = h.sample_representative_resolution
    prm[I_UMAX], prm[I_GSTAR], prm[I_G0], prm[I_M] = umax, gstar, g0, Msub
    Cw = max(C, 1)
    winit = np.zeros((Z, Cw), dtype=np.int64)
    if h.weight_init_method == hd.WeightInitMethod.CUSTOM:
        q, om = int(h.weight_init_resolution), int(p.weight_component_resolution)
        tab = np.asarray(h.weight_init_table, dtype=np.int64)
        winit = tab * (np.int64(1) << (om + 3 - q)) + (((np.int64(1) << (om + 2 - q)) - 1) if q <= om + 2 else 0)
        prm[I_WCUSTOM] = 1
    phi = np.asarray(h.damping_table_array, dtype=np.int64).reshape(-1)
    psi = np.asarray(h.damping_offset_table_array, dtype=np.int64).reshape(-1)
    phi = np.full(Z, phi[0], dtype=np.int64) if phi.size == 1 else phi
    psi = np.full(Z, psi[0], dtype=np.int64) if psi.size == 1 else psi
    out = np.zeros((Y, X, Z), dtype=np.int64)
    predictor_decode_kernel(delta, prm, np.asarray(p.spectral_bands_used, dtype=np.int64),
                            np.asarray(p.weight_update_scaling_exponent, dtype=np.int64), wexp,
                            np.asarray(p.absolute_error_limits, dtype=np.int64), np.asarray(p.relative_error_limits, dtype=np.int64),
                            phi, psi, np.ascontiguousarray(winit), out, np.zeros(MH + 8, dtype=np.int64), np.zeros(1, dtype=np.int64))
    info = {"header_bits": L, "header_identical": bool(same_header), "body_end_bit": end, "accumulators_back": bad == 0,
            "end_at_header": pos == L, "seconds_entropy": round(t1 - t0, 2), "seconds_predictor": round(time.perf_counter() - t1, 2)}
    return out, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--results", help="an output folder with streams/ and recon/ (--save-recon)")
    ap.add_argument("--stream", help="one compressed file")
    ap.add_argument("--out", help="with --stream: save the decoded cube (.npy)")
    a = ap.parse_args()
    ps._init_worker(a.model_dir, dict(ps.NC_OPTS))
    M = ps._M
    if a.stream:
        cube, info = decode(Path(a.stream).read_bytes(), M)
        print(json.dumps(info, indent=1))
        if a.out:
            np.save(a.out, cube)
        return
    if not a.results:
        ap.error("--results or --stream")
    res = Path(a.results)
    streams = sorted((res / "streams").glob("*.bin"))
    if not streams:
        sys.exit(f"no streams in {res / 'streams'}: run the study with --save-recon")
    report = []
    for s in streams:
        rec = res / "recon" / (s.stem + ".npy")
        cube, info = decode(s.read_bytes(), M)
        ok_recon = rec.exists() and np.array_equal(cube, np.load(rec).astype(np.int64))
        ok = ok_recon and info["header_identical"] and info["accumulators_back"] and info["end_at_header"]
        report.append({"run": s.stem, "decoded_equals_recon": ok_recon, **info, "ok": ok})
        print(f"  {s.stem}: {'OK' if ok else 'FAILED'}  (decoded = s' {ok_recon}, header {info['header_identical']}, "
              f"accumulators back {info['accumulators_back']}, start reached {info['end_at_header']}; "
              f"{info['seconds_entropy'] + info['seconds_predictor']:.1f} s)")
    (res / "decode_check.json").write_text(json.dumps(report, indent=1))
    print(f"{sum(r['ok'] for r in report)}/{len(report)} streams decode to exactly the encoder's reconstruction. "
          f"Written {res / 'decode_check.json'}")


if __name__ == "__main__":
    main()
