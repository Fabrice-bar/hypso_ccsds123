"""Restartable SA, shared worker pool and measured rate accounting."""

import csv
import hashlib
import json
import math
import multiprocessing as mp
import random
import sqlite3
import signal
import statistics
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict
from functools import lru_cache

import numpy as np

from . import codec

ENC = ("hybrid", "sample", "block")


def dump(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def table(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


@lru_cache(maxsize=32)
def _open(path):
    return np.load(path, mmap_mode="c", allow_pickle=False)


def _worker(path, y, x, h, w, params, A):
    t = time.monotonic()
    a = np.ascontiguousarray(_open(path)[y : y + h, x : x + w])
    result = codec.measure(a, params, A)
    return result, time.monotonic() - t


def _setup(model_dir):
    # The parent owns interruption and closes checkpoints. Finish in-flight encodes.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    codec.setup(model_dir)


class Engine:
    def __init__(self, args, paths):
        self.a = args
        self.paths = paths
        self.lock = threading.Lock()
        self.cancelled = threading.Event()
        self.pending = {}
        self.jobs = 0
        self.cpus = 0.0
        self.maximum = 0
        self.cache = args.out / "checkpoints.sqlite"
        self.db = sqlite3.connect(str(self.cache), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS scores (id TEXT PRIMARY KEY, result TEXT)")
        self.pool = ProcessPoolExecutor(
            args.workers,
            initializer=_setup,
            initargs=(str(args.model_dir),),
            mp_context=mp.get_context("spawn"),
        )

    def get(self, t, x):
        location = (t["y"], t["x"], t["h"], t["w"])
        data = json.dumps([t["scene"], location, x], sort_keys=True)
        k = hashlib.sha256(data.encode()).hexdigest()
        with self.lock:
            if k in self.pending:
                return k, self.pending[k]
            row = self.db.execute("SELECT result FROM scores WHERE id=?", (k,)).fetchone()
            if row:
                return None, json.loads(row[0])
            f = self.pool.submit(_worker, self.paths[t["scene"]], *location, x, self.a.abs_error)
            self.pending[k] = f
            return k, f

    def finish(self, work):
        k, f = work
        if k is None:
            return f
        r, secs = f.result()
        with self.lock:
            if k in self.pending:
                self.db.execute("INSERT INTO scores VALUES (?,?)", (k, json.dumps(r)))
                self.db.commit()
                self.jobs += 1
                self.cpus += secs
                del self.pending[k]
        return r

    def evaluate(self, tiles, x):
        # Bounded submissions keep interruptions responsive, including large validation grids.
        batch = max(8, self.a.workers * 2)
        out = []
        for i in range(0, len(tiles), batch):
            work = [self.get(t, x) for t in tiles[i : i + batch]]
            out.extend(self.finish(f) for f in work)
        with self.lock:
            self.maximum = max(self.maximum, max(r["hybrid"]["max_abs_error"] for r in out))
        return out

    def score(self, group, x):
        res = self.evaluate([t for t, w in group], x)
        scale = sum(w for t, w in group)
        return {
            e: math.fsum(w * r[e]["bits"] / t["samples"] for (t, w), r in zip(group, res)) / scale
            for e in ENC
        }

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.db.close()


def chain(engine, v3, fold, target, group, seed, start):
    a = engine.a
    A = a.abs_error
    rng = random.Random(seed)
    horizon = a.tile * a.tile - 2 - a.tile

    def key(x):
        return x.key(horizon, 15, A)

    seen = set()
    history = []
    pilots = min(a.pilot, (a.budget - 1) // 3)
    best = None
    diffs = []
    for i in range(a.budget):
        if engine.cancelled.is_set():
            raise InterruptedError("Study paused")
        if i == 0:
            candidate, move = start, "reference"
        else:
            if i == pilots + 1:
                current = best
                change = statistics.median(diffs) if diffs else 0.002
                hot = max(change / (-math.log(0.8)), 1e-7)
            base = start if i <= pilots else current[1]
            for retry in range(10000):
                if retry < 64:
                    candidate, move = v3.propose(base, rng, A)
                else:
                    candidate, move = v3.draw(rng, A), "global"
                if key(candidate) not in seen:
                    break
            else:
                raise RuntimeError("Exhausted distinct proposals")
        seen.add(key(candidate))
        params = asdict(candidate.check(A))
        rates = engine.score(group, params)
        e = min(rates, key=rates.get)
        score = rates[e]
        point = (score, candidate, e)
        if best is None or score < best[0]:
            best = point
        temp = None
        if i == 0:
            reference = score
            take = True
        elif i <= pilots:
            if score != reference:
                diffs.append(abs(score - reference))
            take = False
        else:
            temp = hot * 0.01 ** ((i - 1 - pilots) / max(1, a.budget - 2 - pilots))
            take = score <= current[0] or rng.random() < math.exp((current[0] - score) / temp)
            if take:
                current = point
        history.append(
            dict(
                fold=fold,
                target=target,
                seed=seed,
                step=i + 1,
                score=score,
                best=best[0],
                **rates,
                encoder=e,
                accepted=take,
                phase="reference" if not i else "pilot" if i <= pilots else "anneal",
                move=move,
                temperature=temp,
                **params,
            )
        )
        if a.log_every and (i + 1) % a.log_every == 0:
            print(f"{fold}/{target} seed {seed}  {i + 1}/{a.budget}  best {best[0]:.6f}", flush=True)
    return history


def optimize(engine, v3, fold, groups, start, ranking=None, prior=None):
    """Same finalist pool for global and specialized predictors. No test data enter selection."""
    a = engine.a
    result = {}
    if prior is not None:
        for row in prior.get(fold, []):
            result.setdefault((row["target"], row["seed"]), []).append(row)
    else:
        with ThreadPoolExecutor(max_workers=min(a.workers, len(groups) * len(a.seeds))) as tpool:
            jobs = {
                tpool.submit(chain, engine, v3, fold, g, groups[g], seed, start): (g, seed)
                for seed in a.seeds
                for g in groups
            }
            try:
                for job in as_completed(jobs):
                    g, seed = jobs[job]
                    result[g, seed] = job.result()
                    print(f"  {g:>6} seed {seed}  {result[g, seed][-1]['best']:.6f} bps", flush=True)
            except BaseException:
                engine.cancelled.set()
                for j in jobs:
                    j.cancel()
                raise
    candidates = [asdict(start)]
    logs = []
    for g in groups:
        for seed in a.seeds:
            rows = result.get((g, seed), [])
            if [r["step"] for r in rows] != list(range(1, a.budget + 1)):
                raise ValueError(f"Incomplete search log for {fold}/{g}/{seed}")
            logs.extend(rows)
            r = min(rows, key=lambda row: row["score"])
            x = {k: r[k] for k in asdict(start)}
            if x not in candidates:
                candidates.append(x)
    profiles = {}
    ratings = []
    # The global sample contains all selected tiles. Every group gets the same
    # shortlist, so a different SA budget cannot by itself select a weaker baseline.
    for x in candidates:
        for g, tiles in (ranking or groups).items():
            rates = engine.score(tiles, x)
            e = min(rates, key=rates.get)
            ratings.append(dict(fold=fold, target=g, **rates, encoder=e, score=rates[e], **x))
            if g not in profiles or rates[e] < profiles[g]["score"]:
                profiles[g] = dict(x=x, encoder=e, score=rates[e], n_train=len(tiles), rates=rates)
    return profiles, logs, ratings
