# T021 amendment 1: stage-B `fit` and `bound` (execution fix)

Date: 2026-12-18. Decision entry: D030 in `log/DECISIONS.md`. This amendment changes no registered statistic,
threshold, parameter, seed, amplitude ladder, outcome or censoring rule. It changes how the per-tile offset fit
of section 9.1.5 item 4 is computed, how a percentile over draws that include infinite values is taken, and how
`bound` reads the stage-A results file. It was written after the stage-B tile steps had finished and before
any stage-B fit output existed (the fit stopped before writing).

## 1. What failed

- Stage-B driver step 73, `lineA_stageB.py fit`, stopped with `OverflowError: (34, 'Result too large')` in
  `extrapolation()` on `2.0 ** e["ci90"][1]` (outcome `recovered`, the first outcome fitted), preceded by the
  numpy warning "invalid value encountered in scalar subtract".
- Step 76, `bound`, could not run: it expected `survivors_by_tile` and `quake_control` at the top level of its
  `--evaluation` file, whereas the registered stage-A output `T021_results.json` holds them under `evaluation`
  (beside `gate`, `code_commit`, `p_commit` and `seconds`).

## 2. Cause

The main model (9.1.5 item 1) fits and converges for all five outcomes. The failure lies in the per-tile offset
fit (item 4), which estimates one tile intercept, with the slope and configuration effects held at the main
model's values and no ridge.

1. **The Newton iteration of the offset fit ran away.** `fit_logistic` took undamped Newton steps from
   intercept 0. When a tile has few successes, all at large offsets (large amplitudes, favourable
   configurations), the first step overshot to a point where every fitted probability is 0 or 1 to machine
   precision; the curvature then fell to the 1e-10 diagonal guard and the next steps were of order 1e10 to
   1e11. With at least one success and one failure the likelihood in the one intercept is strictly concave
   with a finite maximum; the iteration did not reach it.
   - Point estimates: 5 of 38 tile-outcome fits did not converge: for `recovered` the primary tiles b19_012,
     b22_024 and b23_021 (log2 A50 about -2.6e10, +5.3e10, -2.6e10), for `surviving_borrowed` b22_024 and
     b23_021. These values would have entered the extrapolation least squares as ordinary numbers (the code
     dropped censored tiles, not non-converged ones).
   - Bootstrap draws: 1543 of the 7600 per-tile draws (20 %; 1 to 162 of 200 per tile) did not converge.
     1080 ran to large positive values (in the bound: p = 0 for that draw), 463 to large negative values
     (p = 1).
   - The overflow: `extrapolation()` converts the interval of each uncensored validation tile to mm. The first
     validation tile, b11_054 (`recovered`), had 57 runaway draws among 200, and its 95th percentile was one of
     them (about 1.6e11 in log2 mm); `2.0 ** 1.6e11` raised (Python floats raise on overflow).
2. **The NaN warning.** A bootstrap draw without success is recorded as +inf, as registered. When more than
   about 5 % of a tile's draws are +inf, `np.nanpercentile` interpolates between two infinite order statistics
   and computes inf - inf = NaN. The registered meaning of such an interval end is "beyond the ladder above",
   i.e. unbounded; the code stored NaN instead.

## 3. What the registration says

`prereg/T021_global_census.md`, section 9.1.5, item 4:

> **Per-tile effect:** a tile intercept with the slope and configuration effects fixed (offset fit) gives
> log2 A50 at the reference configuration for every primary and validation tile, with a 200-draw bootstrap
> over the tile's injections. The convergence flag of the fit is kept and reported.
> **Censoring:** a tile with no success among its fitted injections gets "A50 above 32 mm", a tile with only
> successes "A50 below 1 mm"; no number is fitted for them. A bootstrap draw without success (or with only
> successes) counts as A50 beyond the ladder in that direction.

Item 5 requires at least 8 uncensored primary tiles for the extrapolation. Section 28 takes each measured
tile's A50 in the bound draws from its own bootstrap. `prereg/T021_execution.md` concerns the station and
network stages and says nothing on the fit.

The registration defines the estimate (the maximum of the offset-fit likelihood) and how draws without success
or with only successes count. It does not name the optimiser, does not say how a percentile over draws that
include +-inf is computed, and says nothing on a fit that does not converge beyond keeping the flag.

## 4. Fix

1. **The offset fit reaches the registered maximum.** `fit_logistic` gains an option `halving`: a Newton step
   that lowers the penalised log-likelihood is halved (up to 60 times) until it does not; convergence is judged
   on the full Newton step, with the same tolerance (1e-9) and iteration limit (100) as before. `tile_effects`
   uses it for the point fit and every bootstrap draw. The main model and its tile-cluster bootstrap keep the
   plain iteration, and their output is identical.
2. **Intervals that reach past the ladder are unbounded, not NaN.** `percentile_inf` applies numpy's linear
   rule, but where it interpolates towards an infinite order statistic with a positive weight the result is
   that infinity. For finite draws it returns exactly `np.percentile`. The upper end is then stored as
   `Infinity` in JSON (the convention the draws already use), never as a substituted number.
3. **No overflow.** Amplitudes in mm from log2 values go through `mm_of_log2` (numpy `exp2`): +inf gives inf,
   -inf gives 0, None stays None.
4. **Non-convergence, should it occur.** A point fit that does not converge stops `fit` (no number is reported).
   A bootstrap draw that does not converge counts as A50 beyond the ladder above (+inf), like a draw without
   success, and is counted per tile (`draws_not_converged`). Neither occurs on these data.
5. **`bound` reads the registered file.** `evaluation_of` takes the `evaluation` object of `T021_results.json`;
   a bare evaluation with `survivors_by_tile` at its top level is still accepted; anything else raises. The
   gate on the earthquake-control reading, the check that every exposed tile has a survivor count, and the
   sha256 of the file are unchanged.

The random streams of the draws are unchanged (same seeds, same resamples).

## 5. Checks on the stage-B scores (in memory; nothing written to the run folder)

- Main model: the full curve output (coefficients, the 1000 tile-cluster draws, tables) is identical for all
  five outcomes.
- Every per-tile point fit and every draw that converged before is unchanged (point fits to 1e-15; draws to
  the stored precision of 5 decimals); censored tiles and +inf draws are identical. All 38 point fits and all
  7600 draws now converge. An independent root finder on the score equation agrees with every point fit to
  3e-14 and with every draw to 5e-6; the curvature at the maximum is 0.74 to 3.5.
- Size of the change: 5 point estimates and 1543 draws are replaced by the maximum. Compared with the most
  conservative reading of the crashed code (every non-converged draw taken as +inf, i.e. p = 0), the fix makes
  the section-28 bound of record 1.0 to 1.8 times lower (median 1.25) over the 135 populations; in both
  readings every population lies beyond the measured density, so no limit is stated in either. Against the
  registered estimator the fix is exact.
- Tests: `tests/test_lineA_stageB.py`, class `TestAmendment1` (the runaway case; `tile_effects` and
  `extrapolation` on such a tile without warning or overflow; the percentile rule; `bound` end to end on a file
  in the stage-A results layout).

## 6. What the reader needs to know about the per-tile estimates

- **Every finite tile A50 lies above the ladder.** All 38 finite tile values of log2 A50 (5 outcomes) lie
  between 5.03 and 9.66, i.e. 33 to 810 mm, against a ladder that ends at 32 mm; 15 of them rest on a single
  success. 13 of the 38 tile fits are separated along the offset (every success has a larger offset than every
  failure), so with a free slope they would have no estimate. These numbers are extrapolations along the pooled
  slope of the main model, which alone identifies them. The registration fits a number for every tile with at
  least one success, and this amendment keeps that; such values are reported as extrapolations beyond the
  ladder, not as measured amplitudes.
- **The 8-tile minimum.** `recovered` has exactly 8 uncensored primary tiles, three of them the tiles whose
  point fit did not converge before; it reaches the minimum of item 5 only with them (the old code would have
  counted them too, with runaway values). Its extrapolation is not established. The other four outcomes have
  4 or 5 uncensored primary tiles and make no extrapolation.

## 7. Choices the registration left open

- **A. A bootstrap draw whose offset fit does not converge** (does not occur here). Options: (i) count it as
  beyond the ladder above (+inf; chosen: p = 0 for that draw in the bound, a wider interval); (ii) leave it out
  (the bound then uses the tile's point estimate for it); (iii) stop the run. (i) never makes the detector look
  better.
- **B. Main-model bootstrap draws that do not converge** (0, 7, 4, 1 and 4 of 1000 for recovered, high_own,
  surviving, high_borrowed and surviving_borrowed). These are tile-cluster resamples without any success: no
  maximum exists, the halved iteration does not converge on them either, and their slope is not positive. As
  before, their A50 is unbounded and in the bound p = 0 for that draw. Unchanged.
- **C. Percentile between -inf and +inf** (does not occur here): the wider side is taken (-inf below the
  median, +inf from the median up).

## 8. Known limits, not changed

- The convergence test is on the step size alone. If the curvature fell below about 1e-10, the diagonal guard
  could report convergence away from the maximum (seen only on synthetic tiles with offsets spread over 100
  units; the real offsets span a few units, and the independent root finder confirms every fit here).
- `fit` reads the scores of the design tiles that exist; the driver starts it only when all of them exist.
  `stageB_fit.json` carries no code hash or tile list of its own; the commit and the run log record them.
- `bound` does not compare the `gate` and `code_commit` recorded in the results file with the registration.

## 9. Registration of the changed code

`scripts/lineA_stageB.py` is one of the executed files whose sha256 `prereg/T021_inputs.json` registers
(D029). After this amendment the inputs file is written again by `py scripts/lineA_global.py inputs` at the
commit of the fix, which repeats the comparison of the frozen and the accelerated calculation on the recorded
sample. The new inputs file differs from the earlier one only in the code commit, the sha256 of
`lineA_stageB.py` and the cache directory keyed by it. The station and network stages, the comparison record
and every registered data file are unchanged. Stage A and the stage-B tile steps ran under the earlier inputs
file (commit `fc78780`); their outputs are kept as they are and are not rerun. The remaining stage-B steps
(`fit`, the shifted-origin repeat, `bound`) run under the new one.
