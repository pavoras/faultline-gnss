#!/usr/bin/env python
"""Run stage B of T021 end to end with the registered commands of `scripts/lineA_stageB.py`.

The driver adds no parameter and changes none: every step is a call of the stage-B runner with its defaults.
It lives outside `scripts/` because the registration gate refuses any change of `src/` or `scripts/` against
the registered code commit.

Sequence (pre-registration T021, section 9.1; one tile at a time, in the order of the design file):
  per tile   baseline; the stop rule of 9.1.2 (the baseline's episodes must equal stage A's);
             inject --job main; inject --job control (control tiles); inject --job response (response tiles);
             loading (loading tiles; needs the tile's station outputs, so before the clean);
             score --job main / control / response, the last one with --clean (deletes the tile's
             station outputs, section 9.1.9); response (response tiles)
  then       fit (all tiles scored); shifted run (6 shifted baselines) and shifted compare (section 9.1.7);
             bound --evaluation FILE (section 28), held until a stage-A evaluation file is given.

Resumable: a step whose outputs exist is skipped (the runner itself skips finished injected runs and undoes
an interrupted one). The driver stops at the first failing step. Each step is logged with start, end and
exit code to D:/Faultline/runs/T021_stageB/driver.log.

Usage (from the repository root):
  py -u experiments/T021_global/stageB_all.py --dry-run
  py -u experiments/T021_global/stageB_all.py [--evaluation FILE]
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
RUNNER = os.path.join(REPO, "scripts", "lineA_stageB.py")
DESIGN = os.path.join(HERE, "stageB_design.json")
SHIFTED_PLAN = os.path.join(HERE, "stageB_shifted.json")
STAGE_A_RESULTS = os.path.join("D:" + os.sep, "Faultline", "runs", "T021_global", "tile_results")
ROOT = os.path.join("D:" + os.sep, "Faultline", "runs", "T021_stageB")
SHIFTED_ROOT = os.path.join(ROOT, "shifted")
LOG = os.path.join(ROOT, "driver.log")


def _tile(tid, *parts):
    return os.path.join(ROOT, tid, *parts)


def _exists(*paths):
    return all(os.path.exists(p) for p in paths)


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Step:
    def __init__(self, name, args, done, ready=None, check=None):
        self.name, self.args, self.done = name, args, done
        self.ready = ready or (lambda: (True, ""))       # (inputs available, reason)
        self.check = check                                # raises after the step (or on skip) if a rule fails


def baseline_check(tid):
    """Pre-registration 9.1.2: when the stage-A result of the tile exists, the baseline's episodes must equal it;
    otherwise stage B stops and the difference is recorded (baseline.json holds `equals_stage_a`)."""
    def check():
        b = _load(_tile(tid, "baseline.json"))
        if os.path.exists(os.path.join(STAGE_A_RESULTS, tid + ".json")):
            if "equals_stage_a" not in b:
                raise RuntimeError("%s: stage-A result exists but baseline.json has no equals_stage_a" % tid)
            if not b["equals_stage_a"]:
                raise RuntimeError("%s: baseline episodes differ from stage A (equals_stage_a false); stage B "
                                   "stops (pre-registration 9.1.2)" % tid)
    return check


def plan(design, evaluation=None):
    steps = []
    control, response, loading = (set(design["control_tiles"]), set(design["response_tiles"]),
                                  set(design["loading_tiles"]))
    for tid in design["tiles"]:
        where = ["--tile", tid]
        jobs = ["main"] + (["control"] if tid in control else []) + (["response"] if tid in response else [])
        steps.append(Step("%s baseline" % tid, ["baseline"] + where, lambda t=tid: _exists(_tile(t, "baseline.json")),
                          check=baseline_check(tid)))
        for job in jobs:
            runs = [r["run_id"] for r in design["jobs"][job].get(tid, [])]
            steps.append(Step("%s inject %s (%d runs)" % (tid, job, len(runs)), ["inject"] + where + ["--job", job],
                              lambda t=tid, rs=runs: _exists(*[_tile(t, "results", r + ".json") for r in rs])))
        if tid in loading:
            steps.append(Step("%s loading" % tid, ["loading"] + where,
                              lambda t=tid: _exists(_tile(t, "loading_summary_alone.json"))))
        for i, job in enumerate(jobs):
            last = i == len(jobs) - 1
            runs = [r["run_id"] for r in design["jobs"][job].get(tid, [])]
            steps.append(Step("%s score %s%s" % (tid, job, " --clean" if last else ""),
                              ["score"] + where + ["--job", job] + (["--clean"] if last else []),
                              (lambda t=tid, j=job, c=last: _exists(_tile(t, "scores_%s.json" % j))
                               and not (c and _exists(_tile(t, "station_base")))),
                              ready=(lambda t=tid, rs=runs: (_exists(*[_tile(t, "results", r + ".json") for r in rs]),
                                                             "injected runs missing"))))
        if tid in response:
            steps.append(Step("%s response" % tid, ["response"] + where,
                              lambda t=tid: _exists(_tile(t, "response_summary.json"))))
    tiles = list(design["tiles"])
    steps.append(Step("fit", ["fit"], lambda: _exists(os.path.join(ROOT, "stageB_fit.json")),
                      ready=lambda: (_exists(*[_tile(t, "scores_main.json") for t in tiles]
                                             + [_tile(t, "scores_control.json") for t in design["control_tiles"]]),
                                     "scores of all tiles needed")))
    shifted = _load(SHIFTED_PLAN)["subset"] if os.path.exists(SHIFTED_PLAN) else []
    steps.append(Step("shifted run (%d tiles)" % len(shifted), ["shifted", "run"],
                      lambda: bool(shifted) and _exists(*[os.path.join(SHIFTED_ROOT, t, "baseline.json")
                                                          for t in shifted]),
                      ready=lambda: (bool(shifted), "shifted plan file missing: %s" % SHIFTED_PLAN)))
    steps.append(Step("shifted compare", ["shifted", "compare"],
                      lambda: _exists(os.path.join(SHIFTED_ROOT, "shifted_compare.json")),
                      ready=lambda: (bool(shifted) and _exists(*[os.path.join(SHIFTED_ROOT, t, "baseline.json")
                                                                 for t in shifted]), "shifted baselines missing")))
    steps.append(Step("bound", ["bound", "--evaluation", evaluation or "<stage-A evaluation file>"],
                      lambda: _exists(os.path.join(ROOT, "stageB_bound.json")),
                      ready=lambda: ((bool(evaluation) and os.path.exists(evaluation)
                                      and _exists(os.path.join(ROOT, "stageB_fit.json"))),
                                     "held: needs --evaluation (the stage-A results file T021_results.json, "
                                     "which holds survivors_by_tile and quake_control under evaluation) and "
                                     "stageB_fit.json")))
    return steps


def log(msg):
    os.makedirs(ROOT, exist_ok=True)
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the state of each step")
    ap.add_argument("--evaluation", help="stage-A evaluation file for `bound` (otherwise bound is held)")
    a = ap.parse_args(argv)
    design = _load(DESIGN)
    steps = plan(design, a.evaluation)
    if a.dry_run:
        for i, s in enumerate(steps, 1):
            ok, why = s.ready()
            state = "done" if s.done() else ("pending" if ok else "waits (%s)" % why)
            print("%3d  %-40s %-10s py -u scripts/lineA_stageB.py %s" % (i, s.name, state.split(" ")[0],
                                                                       " ".join(s.args)))
            if state.startswith("waits"):
                print("     %s" % state)
        print("%d steps" % len(steps))
        return 0
    log("driver start: %d steps, pid %d" % (len(steps), os.getpid()))
    for i, s in enumerate(steps, 1):
        if s.done():
            if s.check:
                s.check()
            log("[%d/%d] skip (done): %s" % (i, len(steps), s.name))
            continue
        ok, why = s.ready()
        if not ok:
            if s.args[0] == "bound":
                log("[%d/%d] held: %s: %s" % (i, len(steps), s.name, why))
                continue
            log("[%d/%d] STOP: inputs missing for %s: %s" % (i, len(steps), s.name, why))
            return 2
        cmd = [sys.executable, "-u", RUNNER] + s.args
        log("[%d/%d] start: %s :: %s" % (i, len(steps), s.name, " ".join(s.args)))
        t = time.time()
        code = subprocess.call(cmd, cwd=REPO)
        log("[%d/%d] end: %s exit %d after %.0f s" % (i, len(steps), s.name, code, time.time() - t))
        if code != 0:
            log("STOP: step %d (%s) failed with exit code %d; see driver_console.log / driver_err.log and the "
                "tile's progress.log. Rerun the driver to resume." % (i, s.name, code))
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
    log("driver end: all steps done or held")
    return 0


if __name__ == "__main__":
    sys.exit(main())
