# Line A detector, design v0

Status: design for development and tuning. Nothing here is frozen; the frozen settings will be a file in `prereg/`. All tuning uses dates before 2019-01-01 only (`prereg/lineB_split.md`, rule 3). Every variant that is compared on data gets a ledger entry.

Notation: station position series x_c(d), component c in {E, N, U}, d = day (MJD). Lags τ in days. "mm" means the statistic is still in units of length; "z" means scaled.

## 1. Per-station stage (each station on its own)

**1.1 Cleaning.** Days flagged `bad_sigma` are dropped. Gross outliers are dropped: a day is an outlier if it differs from the running median over 31 days by more than 6 robust standard deviations of that difference (robust standard deviation = 1.4826 × median absolute deviation, computed per calendar year, with a floor of 1 mm horizontal and 3 mm vertical). A running median keeps steps, so steps are not removed here. The count of dropped days per station is stored.

**1.2 Lag ladder and time grid.** τ ∈ {3, 7, 14, 30, 60, 120, 240, 480, 960} days. For each lag the statistic is evaluated on a global grid of days common to all stations, with spacing g(τ) = max(1, τ // 4), anchored at MJD 49353 (1994-01-01).

**1.3 Window medians.** B(t), C(t), A(t) are the medians of x over three adjacent windows of length τ: before [t − 3τ/2, t − τ/2), centre [t − τ/2, t + τ/2), after [t + τ/2, t + 3τ/2). A median is valid if at least half of its days are present (for τ = 3: at least 2 of 3).

**1.4 Two kernels (variants to be compared by injection recovery, section 5).**
- `d2` (primary, as in the plan): D(t) = A(t) − 2·C(t) + B(t). A straight line cancels exactly. A step of size s gives a pair of lobes +s and −s, each about τ wide; a transient of total displacement s and duration ≤ τ gives +s at its start and −s at its end; a change of rate r gives one lobe of height about r·τ.
- `d1`: D(t) = A'(t) − B'(t) with two adjacent windows of length τ (before [t − τ, t), after [t, t + τ)). A straight line gives a constant, which section 1.5 removes as the median of D. Lower noise than `d2` (two medians instead of three with weights 1, −2, 1), but it assumes that the station's long-term rate is constant.

**1.5 Typical behaviour removed from D, not from x.** For each station, component and lag, a robust regression on the series D(t) with the terms: constant; sine and cosine at periods 365.25, 182.625, 351.6 and 175.8 days (annual, semi-annual, draconitic and its first harmonic). Two passes: least squares, then again without points beyond 3 robust standard deviations. Stations with less than 3 years of valid D at a lag get only the constant (the median). Fitting on D instead of on x avoids fitting a trend and steps together with the seasonal terms. The remainder is R(t), in mm.

**1.6 Scaling.** z(t) = R(t) / s(t), where s is the robust standard deviation of R in a window of length L = max(5 years, 20·τ) centred on t (clipped to the record; evaluated once per calendar year, constant within the year). The median absolute deviation tolerates a transient that fills up to about a third of the window, so the time under test is not left out explicitly. If the record holds fewer than 10·τ days of valid R, the lag is flagged `descriptive` for that station: s is taken from a power law fitted to that station's shorter lags, and the station does not count towards detections at that lag. z is clipped to ±8.

**1.7 Output per station:** for each lag and component the arrays D, R, z on the grid (float32, NaN where invalid), s per year, the regression coefficients, flags. This stage is the expensive one and is run once.

## 2. Network stage

**2.1 Sites.** Stations closer than 2 km to each other form one site; a site's value is the median of its stations' values. Coherence is counted over sites, so that two receivers on one roof are not two witnesses.

**2.2 Common mode (two passes, both kept).** Pass A uses R as it is. Pass B subtracts from each site's R the median of R over the sites in a ring between 400 km and 1,500 km around it (at least 8 sites in the ring, otherwise the site is not used in pass B at that time), then scales as in 1.6. The ring excludes the site's surroundings, so a local signal neither removes itself nor leaves a halo of opposite sign. The radii given here are provisional. Published filters build the common mode from stations as local as possible, and no agreed distance scale was found in the literature, so the radii are set from the data by a rule fixed in advance: the correlation of R between pairs of sites is measured as a function of distance (per lag, horizontal and vertical apart, dates before 2019); the inner radius stays at 400 km (larger than the footprint of the signals searched for at the local and regional scales of 2.3), and the outer radius is the distance at which the median pair correlation falls below 0.3, but not less than 800 km. If the median correlation is already below 0.3 at 400 km, pass B is dropped for that lag and component, because a ring median would then add noise instead of removing it. The radii are not tuned on known events. Pass B only improves sensitivity; the validity of the false-alarm levels does not depend on it, since both passes are compared with their own reference levels (section 3). The ring median itself is stored for Line C.

**2.3 Neighbourhoods.** For each site two neighbourhoods: local = the site and its up to 7 nearest sites within 75 km; regional = the site and its up to 11 nearest within 300 km. A neighbourhood is usable at a time if at least 3 of its sites have valid z.

**2.4 Coherence statistics** (for each neighbourhood, lag, grid time; n = number of valid sites):
- `C1`, coherent mean, per component: S_c = Σ z_c / √n. Horizontal Q_H = S_E² + S_N², vertical Q_U = S_U². Horizontal and vertical are kept apart because their noise and their artefacts differ.
- `C2`, energy: P_H = Σ (z_E² + z_N²) and P_U = Σ z_U², each standardised by n. It also sees patterns in which neighbours move in different directions (a pressure source seen from above, a fault crossing the neighbourhood).
- Leave-one-out rule: each statistic is also computed with every single site left out in turn; the value used for detection is the smallest of these. One site alone can therefore never produce a detection.

**2.5 Events.** A detection is a (neighbourhood, lag, time, statistic, pass) whose leave-one-out value exceeds the threshold for that lag and statistic. Detections are linked if their neighbourhoods share a site, their times differ by at most the larger lag, and their lags are equal or adjacent on the ladder. Linked sets are events. Stored per event: peak statistic, time and lag of the peak, first and last time, the sites, and for each site the vector R (mm) at the peak lag and time. Thresholds are not fixed in v0; the stage writes the number of events as a function of threshold.

## 3. Reference levels

**N1, independent noise.** Each site's z series (all lags, all components together) is shifted circularly inside the site's own time span by a random whole number of years (k × 365.25 days rounded to the grid; k ≥ 1, different for each site). Shifting the already computed z instead of the positions avoids an artificial step at the wrap point; for each lag, times within τ of the wrap point are masked. The number of valid sites per day is compared with the real one and reported. The network stage (2.3 to 2.5) is run on 100 shifted copies; the mean and the spread of event counts over the copies are the N1 level.

**N2, correlated noise.** For each lag and component the z field (sites × times) is replaced by a surrogate with the same power spectrum at every site and the same cross-spectrum between every pair of sites: missing values are set to zero, the series are Fourier transformed, the same random phase is added at each frequency to all sites and all three components, and the result is transformed back; then the original pattern of missing values is put back and each site is rescaled to unit robust standard deviation. Such a surrogate keeps the linear correlation between sites at all time offsets and destroys anything concentrated in time. Events in real data that exceed what 100 surrogates give are not explained by stationary correlated noise. Known limits, to be stated with every result: transients present in the data raise the surrogate level (conservative); noise that changes with time (noisier early years, winter-only noise) is concentrated in time and is not reproduced, so it must be caught by the scaling per era and by attribution.

Both reference levels are built per lag, so real and reference counts are compared on events linked within one lag; linking across adjacent lags (2.5) is used only to describe real events.

Later addition (needs the loading predictions): the per-station stage repeated on positions minus predicted loading displacement, as a parallel pass.

## 4. What is deliberately not in v0
No fitted transient shapes, no machine-learned detector, no use of the earthquake catalogue or the step list inside the detector (they enter only at attribution, and the step list as a negative control), no threshold, no attribution. Single-site anomalies are out of scope for Line A (they belong to Line C).

## 5. Calibration plan (dates before 2019 only)
**Regions (fixed before the first run on real data).** The station stage runs on all stations (dates before 2019). Until the freeze, network-stage output is looked at only inside the tuning regions:
- Cascadia (40 to 50.5° N, 128 to 120° W): repeated slow slip, dense network.
- South-west Japan (31 to 36° N, 130 to 139° E): short- and long-term slow slip, very dense network.
- Hawaii, island of Hawaii (18.5 to 20.5° N, 156.5 to 154.5° W): intrusions and flank slow slip.
- Central Europe (46 to 54° N, 4 to 16° E): dense network without known tectonic transients, as the quiet control.

Regions kept out of tuning and used once after the freeze as an out-of-sample recall check: Hikurangi (New Zealand), Guerrero and Oaxaca (Mexico), Nicoya (Costa Rica), southern Alaska. Most published slow-slip lists were themselves derived from daily GNSS positions, so recall against them shows agreement with earlier methods, not independent truth; events confirmed by tremor or tilt are marked as the more independent subset. Sensitivity is measured by injections, not by these lists.

0. **Common-mode scale:** the correlation-against-distance curve of section 2.2, which sets the ring radii.
1. **Synthetic tests** (unit tests): white and coloured noise give z with unit robust spread; a straight line gives zero for `d2`; a step, a ramp and a rate change give the lobes stated in 1.4; a seasonal signal is removed; leave-one-out suppresses a single wild site; N1 shifts keep each site's values and span; N2 surrogates keep the pair correlations.
2. **Injections into real data:** displacement fields of (a) a rectangular fault in an elastic half-space, (b) a point pressure source, (c) a disc load on the surface, with time functions step, ramp, ramp-and-return and decaying, at random places and times in the tuning regions. Recovery = an event overlapping the injection in space and time. Result: for each kernel and statistic the smallest source recovered in 50 % and 90 % of trials, as a function of size, depth, duration and network density.
3. **Known events** in the tuning regions (slow-slip catalogues, volcanic unrest episodes) as recall check; listed equipment steps as negative control at the attribution stage.
4. **Choice** between `d1` and `d2`, and between `C1` and `C2` (or keeping both), by recovery at equal N2 false-alarm level; the comparison and its outcome go into the ledger; then thresholds and all settings are frozen in `prereg/` before the global run.

## 6. Cost
Per-station stage: about 10^6 window values per station; expected well under one second per station and core, hours for the archive. Network stage: gather over at most 12 neighbours for 24,000 sites and about 30,000 grid times summed over lags; minutes per copy; 200 reference copies overnight. Storage of z for all lags as float32: about 24,000 × 3 × 30,000 × 4 bytes ≈ 9 GB per pass and kernel.
