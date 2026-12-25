"""Input signals: functions of time t [s] that drive the models (ramps, pulses, end-tidal CO2 curves, measured data)."""
import csv
import os
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from scipy.interpolate import PchipInterpolator


def pchip(t, signals):
    """Smooth curve through samples: a PCHIP interpolator (piecewise cubic, no overshoot between the samples) for every signal.
    t: increasing sample times [s]; signals: {name: samples}. Returns {name: f(t)}, each in the unit of its samples."""
    return {k: PchipInterpolator(t, v) for k, v in signals.items()}


def ramp(t, pts):
    """Value at time t [s] of the straight lines through pts = [(t0, v0), (t1, v1), ...]; constant before and after them.
    Unit: that of the values v."""
    tt, vv = zip(*pts)
    return float(np.interp(t, tt, vv))


def pulse(t, t_on, t_off, t_end, base, level, rise):
    """One intervention, value at time t [s] (spec 7.1, 7.3): `base` until t_on, straight line to `level` within `rise` seconds,
    `level` until t_off, straight line back within `rise` seconds, `base` until t_end. Unit: that of base and level.
    Used for PaCO2 [mmHg], the infusion rate [mL/s] and the factor on the resistance of an occluded artery [-]."""
    return ramp(t, [(0, base), (t_on, base), (t_on + rise, level), (t_off, level), (t_off + rise, base), (t_end, base)])


# ----------------------------------------------------------------------------------------------------------------------
# End-tidal-shaped CO2 input (spec 7.17)
# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class EtCO2Protocol:
    """Inhaled-gas schedule and end-tidal shape of spec 7.17, all in one place.
    Protocol: 5 % CO2 inhaled for 3 min, 3 cycles (a hypercapnia test in the MRI scanner).
    Values marked PLACEHOLDER come from no source; they stand in until measured capnometer curves are available."""
    P0: float = 40.0          # baseline end-tidal CO2 [mmHg] = the model's PaCO2_n
    dP: float = 7.5           # PLACEHOLDER: plateau 47.5 mmHg, the student's assumption for 5 % CO2 (as test C)
    tau_on: float = 20.0      # PLACEHOLDER: time constant of the rise [s]
    tau_off: float = 20.0     # PLACEHOLDER: time constant of the decay [s]
    delay: float = 0.0        # transport delay [s] (option): the whole curve is shifted by it
    gap: float = 0.0          # arterial minus end-tidal [mmHg]. ASSUMPTION: end-tidal CO2 taken as arterial CO2
    t_rest: float = 120.0     # rest before the first inhalation [s] (as test C)
    n_cycles: int = 3         # number of inhalations (protocol)
    t_inhale: float = 180.0   # length of one inhalation [s] (protocol)
    t_air: float = 90.0       # air between inhalations [s]: the student's upper bound (21 Nov), exact value unknown
    t_after: float = 1200.0   # air after the last inhalation [s] (as test C)

    @property
    def onsets(self):
        """Start times of the inhalations [s]: t_rest + k (t_inhale + t_air), k = 0, 1, ..."""
        return tuple(self.t_rest + k * (self.t_inhale + self.t_air) for k in range(self.n_cycles))

    @property
    def offsets(self):
        """End times of the inhalations [s]: onset + t_inhale."""
        return tuple(t + self.t_inhale for t in self.onsets)

    @property
    def t_end(self):
        """End of the run [s]: last offset + t_after."""
        return self.offsets[-1] + self.t_after


# Named sets of values (spec 7.37). "placeholder" is the default of every scenario; the other two are an option.
# Measured by J. Smid (CVUT, unpublished): 12 volunteers, 45 inhalations of 5 % CO2, exponential fits of the end-tidal curve.
#   smid_median: rest 41.11 mmHg (mean of the volunteers); medians of the rise 10.79 mmHg, time constant 47.2 s (rise), 33.3 s (fall)
#   smid_lmem:   the same rest; linear mixed-effects model: ceiling 50.787 mmHg, time constant 60.616 s (rise), 16.344 s less (fall)
# Schedule: his protocol A, 2 min of air, then 5 x (3 min CO2 + 3 min air). t_after stays 1200 s (the measurement stops after 180 s).
# Not included: the slow drift of the resting level, the spread between people, the delay after each switch of the gas.
PROTOCOL_A = dict(t_rest=120.0, n_cycles=5, t_inhale=180.0, t_air=180.0)
ETCO2_PRESETS = {
    "placeholder": EtCO2Protocol(),
    "smid_median": EtCO2Protocol(P0=41.11, dP=10.79, tau_on=47.2, tau_off=33.3, **PROTOCOL_A),
    "smid_lmem": EtCO2Protocol(P0=41.11, dP=50.787 - 41.11, tau_on=60.616, tau_off=60.616 - 16.344, **PROTOCOL_A),
}


def _scalar_or_array(out):
    """A float for a single time, the array for an array of times."""
    return float(out) if np.ndim(out) == 0 else out


def etco2_curve(proto=EtCO2Protocol()):
    """End-tidal-shaped PaCO2(t) [mmHg] (spec 7.17). The schedule u(t) is a square wave (P0, and P0 + dP during the
    inhalations); the curve follows it with a first-order lag, in closed form on each segment between switch times t_s:
        P(t) = u + (P(t_s) - u) exp(-(t - t_s) / tau),   tau = tau_on rising, tau_off falling.
    Continuous, no ODE; a decay that has not finished carries over into the next inhalation. Returns P + gap.
    A plain function of t (scalar or array): a fitted end-tidal function can replace it in this one place."""
    ts, u, tau = [], [], []
    for on, off in zip(proto.onsets, proto.offsets):
        ts += [on, off]
        u += [proto.P0 + proto.dP, proto.P0]
        tau += [proto.tau_on, proto.tau_off]
    ts, u, tau = np.array(ts), np.array(u), np.array(tau)
    p_start = np.empty(len(ts))           # P(t_s): the value the previous segment has reached at the switch
    p = proto.P0
    for k in range(len(ts)):
        if k:
            p = u[k - 1] + (p_start[k - 1] - u[k - 1]) * np.exp(-(ts[k] - ts[k - 1]) / tau[k - 1])
        p_start[k] = p

    def f(t):
        t = np.asarray(t, float) - proto.delay
        i = np.searchsorted(ts, t, side="right") - 1
        j = np.maximum(i, 0)
        seg = u[j] + (p_start[j] - u[j]) * np.exp(-np.maximum(t - ts[j], 0.0) / tau[j])
        return _scalar_or_array(np.where(i < 0, proto.P0, seg) + proto.gap)
    return f


def etco2_step(proto=EtCO2Protocol(), rise=10.0):
    """PaCO2(t) [mmHg] with straight ramps of `rise` seconds on the same schedule (as pulse()): the switch-like input of the CO2
    step scenarios, for comparison with etco2_curve() (spec 7.17)."""
    pts = [(0.0, proto.P0)]
    for on, off in zip(proto.onsets, proto.offsets):
        pts += [(on, proto.P0), (on + rise, proto.P0 + proto.dP), (off, proto.P0 + proto.dP), (off + rise, proto.P0)]
    pts.append((max(proto.t_end, pts[-1][0]), proto.P0))
    tt, vv = (np.array(x) for x in zip(*pts))

    def f(t):
        return _scalar_or_array(np.interp(np.asarray(t, float) - proto.delay, tt, vv) + proto.gap)
    return f


# Units of a measured end-tidal curve (spec 7.17). The unit must be given; it is never guessed.
# kPa: 1 kPa = 7.50062 mmHg. percent: partial pressure of a gas fraction F in humidified alveolar gas, F/100 (P_B - 47),
# with 47 mmHg = water vapour pressure at 37 C. Standard physiology, NOT from the project sources.
ETCO2_UNITS = ("mmHg", "kPa", "percent")
KPA_TO_MMHG = 7.50062
P_H2O_37C = 47.0


@dataclass
class EtCO2Data:
    """A measured end-tidal curve, read by read_etco2_csv(). Times are in the CSV's own clock."""
    t: np.ndarray        # sample times [s]
    p: np.ndarray        # end-tidal CO2 [mmHg]
    baseline: float      # mean of the first 60 s of data [mmHg]
    dropped: int         # non-finite or unreadable samples that were dropped

    def to_model_time(self, t_csv, pad=120.0):
        """Model time [s] of a time in the CSV's clock: t_csv - t_first + pad, so t = 0 lies `pad` s before the first sample."""
        return np.asarray(t_csv, float) - self.t[0] + pad

    def function(self, pad=120.0, gap=0.0):
        """PaCO2(t) in model time [mmHg]: PCHIP through the samples, the first and last values held outside the data
        range (PCHIP extrapolation runs away, and the solver steps past the last sample). The pad before the first
        sample holds the first value, so the model starts at rest."""
        interp = pchip(self.t, {"p": self.p})["p"]
        t0, t1 = self.t[0], self.t[-1]

        def f(t):
            return _scalar_or_array(interp(np.clip(np.asarray(t, float) - pad + t0, t0, t1)) + gap)
        return f

    def check_cycles(self, onsets, length):
        """Onsets (CSV clock) must increase, lie inside the data, and onset + length must not pass the last sample:
        otherwise the held last value would make the end of a window flat without warning."""
        onsets = list(onsets)
        if any(b <= a for a, b in zip(onsets, onsets[1:])):
            raise ValueError(f"--cycles must be strictly increasing, got {onsets}")
        for t_k in onsets:
            if t_k < self.t[0] or t_k + length > self.t[-1]:
                raise ValueError(f"cycle at {t_k:g} s with length {length:g} s does not fit inside the data "
                                 f"({self.t[0]:g} to {self.t[-1]:g} s, CSV clock)")


def read_etco2_csv(path, unit, barometric=760.0, baseline_window=60.0):
    """Read a measured end-tidal CO2 curve (spec 7.17): a CSV with the header `time_s, etco2`.
    unit: 'mmHg', 'kPa' or 'percent' (required). barometric: P_B [mmHg] for 'percent'.
    Non-finite and unreadable samples are dropped; time must then be strictly increasing."""
    if unit not in ETCO2_UNITS:
        raise ValueError(f"etco2 unit must be one of {', '.join(ETCO2_UNITS)}; got {unit!r}")
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    header = [h.strip() for h in rows[0]] if rows else []
    if header != ["time_s", "etco2"]:
        raise ValueError(f"{path}: the header must be 'time_s, etco2'; found {', '.join(header)!r}")

    def num(s):
        try:
            return float(s)
        except ValueError:
            return np.nan

    vals = []
    for n, row in enumerate(rows[1:], start=2):
        if not any(c.strip() for c in row):
            continue                                   # blank line
        if len(row) != 2:
            raise ValueError(f"{path}, line {n}: expected 2 columns (time_s, etco2), found {len(row)}")
        vals.append((num(row[0]), num(row[1])))
    a = np.array(vals, float).reshape(-1, 2)
    ok = np.isfinite(a).all(axis=1)
    t, v = a[ok, 0], a[ok, 1]
    if len(t) < 2:
        raise ValueError(f"{path}: fewer than 2 finite samples")
    bad = np.flatnonzero(np.diff(t) <= 0)
    if bad.size:
        i = bad[0]
        raise ValueError(f"{path}: time_s must be strictly increasing; {t[i + 1]:g} s follows {t[i]:g} s "
                         f"(finite samples {i + 1} and {i + 2})")
    if unit == "kPa":
        v = v * KPA_TO_MMHG
    elif unit == "percent":
        v = v / 100.0 * (barometric - P_H2O_37C)
    baseline = float(np.mean(v[t < t[0] + baseline_window]))
    return EtCO2Data(t=t, p=v, baseline=baseline, dropped=int((~ok).sum()))


def write_etco2_csv(path, t, p):
    """Write a curve in the format read_etco2_csv() reads (header time_s,etco2; mmHg)."""
    with open(path, "w", newline="") as fh:
        fh.write("time_s,etco2\n")
        for ti, pi in zip(t, p):
            fh.write(f"{ti:.3f},{pi:.12f}\n")


# ----------------------------------------------------------------------------------------------------------------------
# Recordings of the capnometer (spec 7.36): raw export (.xlsx) with its list of events, or one CSV file per phase
# ----------------------------------------------------------------------------------------------------------------------
CAPNO_RANGE = (15.0, 65.0)     # valid end-tidal CO2 [mmHg]; anything else, also the 0 of a dropout, is a missing sample
CAPNO_MAX_GAP = 30.0           # longest gap that is bridged without marking the cycle [s]
CAPNO_END_GAP = 120.0          # a longer gap ends the recording [s]
CAPNO_BASELINE = 120.0         # longest baseline of a raw export [s]
CAPNO_TIME = "%m/%d/%Y %H:%M:%S"                # time format of the list of events
_DAY0 = datetime(1899, 12, 30)                  # day 0 of the date numbers in a spreadsheet
_XLSX = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


@dataclass
class CapnoRecording(EtCO2Data):
    """A recording read by read_capno_xlsx() or read_capno_phases(). t = 0 [s] is the start of the baseline; `baseline` is the mean
    of its valid samples [mmHg]; `dropped` counts the missing samples."""
    onsets: tuple        # start of every inhalation of CO2 [s]
    offsets: tuple       # end of every inhalation [s]
    gaps: tuple          # (last valid time before the gap, length) [s] of every gap longer than CAPNO_MAX_GAP
    dt: float            # sampling period [s]
    baseline_sd: float = 0.0                     # standard deviation of the valid samples of the baseline [mmHg]

    def function(self, pad=120.0, gap=0.0):
        """PaCO2(t) in model time [mmHg], as in EtCO2Data, but the pad before the first sample holds the baseline: a single first
        sample can lie a few mmHg off, and the model would not start at rest."""
        held = EtCO2Data(np.r_[self.t[0] - self.dt, self.t], np.r_[self.baseline, self.p], self.baseline, 0)
        return held.function(pad - self.dt, gap)

    def marked_cycles(self):
        """Numbers (1, 2, ...) of the inhalations touched by a long gap: their t50 and t90 must not be used."""
        return [k + 1 for k, (on, off) in enumerate(zip(self.onsets, self.offsets))
                if any(t < off and t + length > on for t, length in self.gaps)]


def _capno_recording(path, t, p, onsets, offsets, t_baseline, dt):
    """Rules 3, 4, 8 of spec 7.36, common to both forms: drop missing samples, find the gaps, cut at a gap that ends the recording."""
    ok = (p >= CAPNO_RANGE[0]) & (p <= CAPNO_RANGE[1])              # False for nan
    tv, pv = t[ok], p[ok]
    if len(tv) < 2:
        raise ValueError(f"{path}: fewer than 2 valid samples")
    step = np.diff(tv)
    if (step <= 0).any():
        raise ValueError(f"{path}: the times are not increasing")
    if (step > CAPNO_END_GAP).any():
        n = int(np.argmax(step > CAPNO_END_GAP)) + 1
        tv, pv, step = tv[:n], pv[:n], step[:n - 1]
    if not onsets:
        raise ValueError(f"{path}: no inhalation of CO2 found")
    if offsets[-1] > tv[-1] + dt + 1e-6:
        raise ValueError(f"{path}: the last inhalation ends at {offsets[-1]:g} s, but the valid samples end at {tv[-1]:g} s")
    base = tv < t_baseline
    if not base.any():
        raise ValueError(f"{path}: no valid sample in the baseline")
    gaps = tuple((float(a), float(b)) for a, b in zip(tv[:-1], step) if b > CAPNO_MAX_GAP)
    dropped = int((~ok & (t <= tv[-1])).sum())
    return CapnoRecording(tv, pv, float(pv[base].mean()), dropped, tuple(onsets), tuple(offsets), gaps, dt, float(pv[base].std()))


def _xlsx_rows(path):
    """Rows of the first sheet of an .xlsx file as {column letter: text}. Such a file is a zip archive of XML files, so the standard
    library is enough. A cell of type "s" holds the number of a text in the list of shared strings."""
    with zipfile.ZipFile(path) as z:
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            strings = ["".join(x.text or "" for x in si.iter(_XLSX + "t"))
                       for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(_XLSX + "si")]
        rows = []
        for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(_XLSX + "row"):
            cells = {}
            for c in row.iter(_XLSX + "c"):
                v = c.find(_XLSX + "v")
                if v is not None and v.text:
                    cells[c.get("r").rstrip("0123456789")] = strings[int(v.text)] if c.get("t") == "s" else v.text
            if cells:
                rows.append(cells)
    return rows


def read_capno_xlsx(path, events=None):
    """Raw export of the capnometer (spec 7.36): first sheet with the columns Time (date number), EtCO2(mmHg), Pulse(bmp).
    events: CSV with the columns Event, Time (start, CO2, air, ...); None = capno-events.csv in the same folder. Every switch of the
    gas (CO2, air) must fall on the start of a run of zero pulse, within one sampling period: the oximeter was taken off the finger
    for a moment at the switch. Otherwise the list belongs to another recording, and a ValueError is raised."""
    rows = _xlsx_rows(path)
    col = {text.strip(): letter for letter, text in rows[0].items()} if rows else {}
    if "EtCO2(mmHg)" not in col:
        hint = (" This is the export in %: use the export in mmHg of the same recording (the factor between them changes from day to "
                "day)." if "EtCO2(%)" in col else "")
        raise ValueError(f"{path}: no column 'EtCO2(mmHg)'; found {', '.join(col) or 'nothing'}.{hint}")
    for name in ("Time", "Pulse(bmp)"):
        if name not in col:
            raise ValueError(f"{path}: no column {name!r}; found {', '.join(col)}")

    def column(name):
        return np.array([float(r.get(col[name], "nan")) for r in rows[1:]])
    t, p, pulse = column("Time") * 86400.0, column("EtCO2(mmHg)"), column("Pulse(bmp)")

    events = events or os.path.join(os.path.dirname(path), "capno-events.csv")
    with open(events, newline="") as fh:
        marks = sorted(((datetime.strptime(r["Time"].strip(), CAPNO_TIME) - _DAY0).total_seconds(), r["Event"].strip())
                       for r in csv.DictReader(fh))
    t0 = next((x for x, name in marks if name == "start"), t[0])     # the clock starts with the baseline
    t = np.round(t - t0, 3)
    if np.isnan(t).any():
        raise ValueError(f"{path}: a row without a time")
    dt = float(np.median(np.diff(t)))
    marks = [(round(x - t0, 3), name) for x, name in marks]

    zero = pulse == 0
    off_finger = t[zero & ~np.r_[False, zero[:-1]]]                  # starts of the runs of zero pulse
    onsets, offsets = [], []
    for x, name in marks:
        if name not in ("CO2", "air"):
            continue
        if not (np.abs(off_finger - x) <= dt + 1e-6).any():
            raise ValueError(f"{events}: event {name!r} at {x:g} s has no zero pulse within {dt:g} s in {path}; the list does not "
                             f"belong to this recording")
        if name == "CO2" and len(onsets) == len(offsets):
            onsets.append(x)
        elif name == "air" and len(offsets) < len(onsets):
            offsets.append(x)
        else:
            raise ValueError(f"{events}: CO2 and air do not alternate at {x:g} s")
    if len(offsets) < len(onsets):
        raise ValueError(f"{events}: no 'air' after the last 'CO2'")
    later = [x for x, _ in marks if x > 0]
    used = t >= 0
    return _capno_recording(path, t[used], p[used], onsets, offsets, min(later + [CAPNO_BASELINE]), dt)


def read_capno_phases(prefix):
    """Phase files of one volunteer (spec 7.36): <prefix>_baseline.csv, <prefix>_co2-0.csv, <prefix>_air-0.csv, <prefix>_co2-1.csv,
    ... with the header time,etco2_mmhg,respiration_rate; the time starts at 0 in every file. The files are joined end to end: the
    next phase starts one sampling period after the last sample."""
    def phase(name):
        path = f"{prefix}_{name}.csv"
        with open(path, newline="") as fh:
            rows = [r for r in csv.reader(fh) if any(c.strip() for c in r)]
        if not rows or [c.strip() for c in rows[0]] != ["time", "etco2_mmhg", "respiration_rate"]:
            raise ValueError(f"{path}: the header must be 'time,etco2_mmhg,respiration_rate'")
        a = np.array([[float(c) if c.strip() else np.nan for c in r[:2]] for r in rows[1:]])
        return a[:, 0] - a[0, 0], a[:, 1]

    tb, pb = phase("baseline")
    dt = float(np.median(np.diff(tb)))
    t, p, end = [tb], [pb], tb[-1] + dt
    t_baseline, onsets, offsets, k = end, [], [], 0
    while os.path.exists(f"{prefix}_co2-{k}.csv"):
        for name, starts in (("co2", onsets), ("air", offsets)):
            if name == "air" and not os.path.exists(f"{prefix}_air-{k}.csv"):
                starts.append(end)
                continue
            tk, pk = phase(f"{name}-{k}")
            starts.append(end)
            t.append(end + tk)
            p.append(pk)
            end = end + tk[-1] + dt
        k += 1
    return _capno_recording(prefix, np.round(np.concatenate(t), 3), np.concatenate(p), np.round(onsets, 3).tolist(),
                            np.round(offsets, 3).tolist(), t_baseline, dt)
