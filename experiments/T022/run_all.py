#!/usr/bin/env python
"""Run T022 end to end with the commands of `scripts/lineA_T022.py`.

The driver adds no parameter and changes none: every step is a call of the T022 runner with its defaults.

Sequence (pre-registration T022, sections 6 and 10):
  per tile   baseline (it must equal the tile's T021 stage-A result); schedule (draws, cap, occupancy
             pre-screen and packing against the tile's own baseline; sha256 logged)
  then       plan: run-time estimate on the schedules and the pre-run drop rule (written before any
             injected run)
  per tile   inject (all planned runs of the tile, interleaved over strata in draw order; the tile's station
             outputs are deleted once its runs are complete). Hard stop: 30 h of wall-clock time after the first
             injected run; a tile unfinished at the hard stop is dropped whole, as are the tiles after it
  then       score (completed tiles only, after all injected runs or the hard stop); fit

Resumable: a step whose outputs exist is skipped (the runner skips finished injected runs and undoes an
interrupted one). The driver stops at the first failing step. Each step is logged with start, end and exit code
to D:/Faultline/runs/T022/driver.log; the time of the first injected run is kept in hard_stop.json.

Usage (from the repository root):
  py -u experiments/T022/run_all.py --dry-run
  py -u experiments/T022/run_all.py
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
RUNNER = os.path.join(REPO, "scripts", "lineA_T022.py")
DESIGN = os.path.join(HERE, "design.json")
STAGE_A_RESULTS = os.path.join("D:" + os.sep, "Faultline", "runs", "T021_global", "tile_results")
ROOT = os.path.join("D:" + os.sep, "Faultline", "runs", "T022")
LOG = os.path.join(ROOT, "driver.log")
STOP_FILE = os.path.join(ROOT, "hard_stop.json")
HARD_STOP_H = 30.0
EXIT_HARD_STOP = 5


def _tile(tid, *parts):
    return os.path.join(ROOT, tid, *parts)


def _exists(*paths):
    return all(os.path.exists(p) for p in paths)


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _plan():
    p = os.path.join(ROOT, "plan.json")
    return _load(p) if os.path.exists(p) else None


def planned_results(tid):
    plan = _plan()
    if plan is None or tid not in plan["runs"]:
        return None
    return [_tile(tid, "results", r + ".json") for r in plan["runs"][tid]]


def tile_complete(tid):
    res = planned_results(tid)
    return res is not None and _exists(*res)


def deadline():
    """Epoch seconds of the hard stop, or None before the first injected run."""
    if not os.path.exists(STOP_FILE):
        return None
    return float(_load(STOP_FILE)["first_injected_run"]) + HARD_STOP_H * 3600.0


def start_clock():
    if not os.path.exists(STOP_FILE):
        os.makedirs(ROOT, exist_ok=True)
        with open(STOP_FILE, "w", encoding="utf-8") as f:
            json.dump({"first_injected_run": time.time(), "hard_stop_h": HARD_STOP_H}, f)
    return deadline()


def stopped():
    d = deadline()
    return d is not None and time.time() > d


class Step:
    def __init__(self, name, args, done, ready=None, check=None, kind=""):
        self.name, self.args, self.done, self.kind = name, args, done, kind
        self.ready = ready or (lambda: (True, ""))       # (inputs available, reason)
        self.check = check                                # raises after the step (or on skip) if a rule fails


def baseline_check(tid):
    """The baseline's episodes must equal the tile's T021 stage-A result (baseline.json holds equals_stage_a)."""
    def check():
        b = _load(_tile(tid, "baseline.json"))
        if os.path.exists(os.path.join(STAGE_A_RESULTS, tid + ".json")):
            if not b.get("equals_stage_a"):
                raise RuntimeError("%s: baseline episodes differ from T021 stage A; T022 stops" % tid)
    return check


def plan(design):
    steps = []
    order = design["tile_order"]
    for tid in order:
        where = ["--tile", tid]
        steps.append(Step("%s baseline" % tid, ["baseline"] + where, lambda t=tid: _exists(_tile(t, "baseline.json")),
                          check=baseline_check(tid)))
    for tid in order:
        where = ["--tile", tid]
        steps.append(Step("%s schedule" % tid, ["schedule"] + where, lambda t=tid: _exists(_tile(t, "schedule.json")),
                          ready=lambda t=tid: (_exists(_tile(t, "baseline.json")), "baseline missing")))
    steps.append(Step("plan", ["plan"], lambda: _exists(os.path.join(ROOT, "plan.json")),
                      ready=lambda: (_exists(*[_tile(t, "schedule.json") for t in order]), "schedules missing")))
    for tid in order:
        steps.append(Step("%s inject" % tid, ["inject", "--tile", tid, "--clean"],
                          lambda t=tid: tile_complete(t) or (_plan() is not None and t not in _plan()["runs"]),
                          ready=lambda: (_plan() is not None, "plan.json missing"), kind="inject"))
    for tid in order:
        steps.append(Step("%s score" % tid, ["score", "--tile", tid],
                          lambda t=tid: _exists(_tile(t, "scores.json")) or (_plan() is not None and not tile_complete(t)
                                                                           and injections_over()),
                          ready=lambda t=tid: (tile_complete(t) and injections_over(),
                                               "injected runs not finished"), kind="score"))
    steps.append(Step("fit", ["fit"], lambda: _exists(os.path.join(ROOT, "T022_fit.json")),
                      ready=lambda: (injections_over(), "injected runs not finished")))
    return steps


def injections_over():
    """All planned injected runs done, or the hard stop passed."""
    p = _plan()
    if p is None:
        return False
    return stopped() or all(tile_complete(t) for t in p["tiles"])


def log(msg):
    os.makedirs(ROOT, exist_ok=True)
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the state of each step")
    a = ap.parse_args(argv)
    design = _load(DESIGN)
    steps = plan(design)
    if a.dry_run:
        for i, s in enumerate(steps, 1):
            ok, why = s.ready()
            state = "done" if s.done() else ("pending" if ok else "waits (%s)" % why)
            print("%3d  %-24s %-8s py -u scripts/lineA_T022.py %s" % (i, s.name, state.split(" ")[0],
                                                                    " ".join(s.args)))
        d = deadline()
        print("%d steps; hard stop %s" % (len(steps), time.strftime("%Y-%m-%d %H:%M", time.localtime(d))
                                          if d else "%g h after the first injected run" % HARD_STOP_H))
        return 0
    log("driver start: %d steps, pid %d" % (len(steps), os.getpid()))
    for i, s in enumerate(steps, 1):
        if s.done():
            if s.check:
                s.check()
            log("[%d/%d] skip (done): %s" % (i, len(steps), s.name))
            continue
        if s.kind == "inject" and stopped():
            log("[%d/%d] dropped at the hard stop: %s" % (i, len(steps), s.name))
            continue
        ok, why = s.ready()
        if not ok:
            log("[%d/%d] STOP: inputs missing for %s: %s" % (i, len(steps), s.name, why))
            return 2
        args = list(s.args)
        if s.kind == "inject":
            args += ["--deadline", "%.0f" % start_clock()]
        cmd = [sys.executable, "-u", RUNNER] + args
        log("[%d/%d] start: %s :: %s" % (i, len(steps), s.name, " ".join(args)))
        t = time.time()
        code = subprocess.call(cmd, cwd=REPO)
        log("[%d/%d] end: %s exit %d after %.0f s" % (i, len(steps), s.name, code, time.time() - t))
        if s.kind == "inject" and code == EXIT_HARD_STOP:
            log("hard stop reached during %s; this tile and the ones after it are dropped" % s.name)
            continue
        if code != 0:
            log("STOP: step %d (%s) failed with exit code %d; see the tile's progress.log. Rerun the driver to "
                "resume." % (i, s.name, code))
            return 1
        try:
            if s.check:
                s.check()
        except Exception as e:  # registered stop rule
            log("STOP: %s" % e)
            return 3
        if not s.done():
            log("STOP: step %d (%s) exited 0 but its outputs are missing" % (i, s.name))
            return 4
    log("driver end: all steps done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
