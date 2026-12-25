# Interactive window: user guide

`python run.py ui` opens a window for the new model of cerebral blood flow, blood volume and cerebrospinal fluid (CSF). You set the
conditions with sliders, press **Run**, and see what blood flow, blood volume, intracranial pressure (ICP) and CSF production do over time. You
can keep a run as a grey reference, change one thing, run again and compare.

This guide needs no knowledge of the code. The model itself is described in [NEW_MODEL.md](../NEW_MODEL.md).

![The window](ui_screenshot.png)

*Three inhalations of CO2 with filtration-driven CSF production (blue, orange) and with constant production (grey reference). The figure is made
by `python run.py ui --screenshot`.*

## 1. Install and start

You need Python (tested with 3.14; the packages require at least 3.12) and the packages in `requirements.txt`.

1. Get the code: on the [GitHub page](https://github.com/Grigorij-Shmelev/CBF-CSF-simulation-models/tree/new-model), branch `new-model`, choose
   Code → Download ZIP and unpack it. Or: `git clone -b new-model https://github.com/Grigorij-Shmelev/CBF-CSF-simulation-models.git`
2. Open a terminal in the unpacked folder (the one that contains `run.py`) and type:

| | Windows | macOS, Linux |
| ------ | ------ | ------ |
| once | `py -m venv env` | `python3 -m venv env` |
| once | `env\Scripts\python -m pip install -r requirements.txt` | `env/bin/python -m pip install -r requirements.txt` |
| **start** | `env\Scripts\python run.py ui` | `env/bin/python run.py ui` |

If the program says that it cannot open a window, Tk is missing (it belongs to Python, but some systems leave it out). The message says what to
install; on Debian and Ubuntu it is `sudo apt install python3-tk`. The window has been run on Linux only; Windows and macOS are untested.

**Is my copy correct?** Add `--selftest` to the start command. It repeats known results without a window (20 s on 16 processor cores, longer on a small
computer). The last lines must say `43 pass/fail checks, 0 failed`.

## 2. The first five minutes

1. The window opens with a finished run: the CO2 pressure in the arterial blood rises from 40 to 47.5 mmHg for 10 minutes.
2. Press **Keep as reference**. The curves will stay as grey dashed lines.
3. Move **one** slider, for example MAP to 80 mmHg. The line at the bottom says "Settings changed: press Run."
4. Press **Run**. A run takes 1–2 s with the normal durations and up to 6 s for two hours; the window does not react during that time.
5. Compare the curves, and the numbers in the table: current run, reference, difference.
6. **Save** writes a picture of the window and the curves as a table into `outputs/ui/`.

If you see no grey curve, it lies exactly under the coloured one.

## 3. What one run is

**Every run starts from the same person at rest**, with ICP 9.47 mmHg and a blood flow of 12.5 mL/s. A slider never makes a different person: it
either disturbs this person or changes how strongly the person reacts. So if two curves differ, the changed slider is the only reason. (A person who *lives*
with a pressure of 140 mmHg would have adapted vessels. That needs a new calibration of the model and is not possible here.)

| Time | What happens |
| ------ | ------ |
| 0–2 min | rest |
| 2 min | everything that you set differently from normal starts, within 5–10 s. (The gains and the kind of CSF production hold from the beginning, but they show no effect at rest, because there is nothing to correct.) |
| 2 min + duration | the CO2, the infusion or the occlusion ends (shaded in the panels) |
| to the end | recovery. A changed arterial or sinus pressure **stays** changed until the end |

| Scenario | What is done to the person | Normal duration, then recovery |
| ------ | ------ | ------ |
| Rest | nothing, only the pressures you set | 30 min, no recovery |
| CO2 step | arterial CO2 pressure jumps to the chosen value (10 s) | 10 min, 20 min |
| 3 × CO2, end-tidal shape | three inhalations of 3 min with 90 s of air between them; CO2 rises and falls gradually (time constant 20 s). The shape is a **placeholder**, not measured | fixed, 20 min |
| Lumbar infusion test | fluid is infused into the lumbar CSF space | 10 min, 40 min |
| Left MCA occlusion | the resistance of the left middle cerebral artery (MCA) is multiplied by 1000 | 30 min, 20 min |

## 4. The controls

Grey sliders have no effect in the chosen scenario and are locked. A small red mark shows the normal value.

| Control | Symbol, unit | Normal (range) | What it means | Enters |
| ------ | ------ | ------ | ------ | ------ |
| MAP during the run | $P_a$ [mmHg] | 100 (40–200) | mean arterial pressure, the pressure that drives blood into the brain | Eq. 1 |
| arterial CO2 pressure | $P_{aCO_2}$ [mmHg] | 40 at rest, 47.5 in the CO2 scenarios (40–70) | CO2 widens the arterioles | Eq. 3 |
| lumbar infusion rate | $I_5$ [mL/min] | 1.5 in the infusion test (0–5) | extra fluid, which has to be resorbed | Eq. 7 |
| sinus pressure during the run | $P_{vs}$ [mmHg] | 6 (0–20) | pressure in the large veins of the skull (dural sinuses), where blood and CSF drain to | Eq. 6, 8 |
| duration of the change | – [min] | see the table above (1–120) | how long the CO2, the infusion or the occlusion lasts; in "Rest" the length of the run | – |
| autoregulation gain | × $G_{aut}$ | 1 (0–2) | how strongly the arterioles correct a wrong blood flow; 0 = they do not react ("blocked"), but still stretch passively | Eq. 2 |
| CO2 gain | × $G_{CO_2}$ | 1 (0–2) | how strongly the arterioles react to CO2; 0 = not at all | Eq. 3 |
| CSF production | $q_f$ | filtration-driven | what decides how much CSF is produced: the pressure difference between capillaries and ventricles, or a constant rate | Eq. 5 |

### The equations behind them

In words first: pressure drives blood through the arterioles; the arterioles adjust their width to keep the flow (autoregulation) and widen with
CO2; CSF is filtered out of the capillaries, and resorbed into the sinus. The skull is rigid, so extra blood must push CSF out of the skull, and this
is what moves ICP at first. In the long run ICP settles where resorption equals production plus infusion.

**Arterial pressure** drives blood through the carotid artery of each side $S$ (left $L$, right $R$):

$$q_{ICA,S} = \frac{P_a - P_{N,S}}{R_{ICA}} \qquad (1)$$

**Autoregulation** reacts to a wrong flow, **CO2** to the CO2 pressure (one such pair for each of the four brain territories):

$$\tau_{aut}\,\dot x_{aut} = -x_{aut} + G_{aut}\,\frac{q - q_n}{q_n} \qquad (2)$$

$$\tau_{CO_2}\,\dot x_{CO_2} = -x_{CO_2} + G_{CO_2}\,A\,\log_{10}\frac{P_{aCO_2}}{40},\qquad A = \frac{1}{1+\exp\big[-k_{CO_2}\big(\tfrac{q - q_n}{q_n} - b_{CO_2}\big)\big]} \qquad (3)$$

**The arterioles.** Both reactions change how soft (compliant) the arterioles are. Softer arterioles hold more blood; a fuller arteriole is a wider one and has much less resistance. $C(x)$ is
an S-shaped curve between a stiff and a soft limit (NEW_MODEL.md, Eq. 2); at the soft limit the arterioles are "fully widened" and no reaction is left.

$$V = C(x)\,(P_k - P_2),\qquad x = x_{CO_2} - x_{aut},\qquad R = R_n\Big(\frac{V_n}{V}\Big)^{2} \qquad (4)$$

**CSF** is produced into the ventricles, resorbed into the sinus, and infused into the lumbar space:

$$q_f = \max\Big(0,\ \frac{P_c - P_1}{R_f}\Big)\ \text{(filtration-driven)}\qquad\text{or}\qquad q_f = S_1\ \text{(constant)} \qquad (5)$$

$$F_{out} = \alpha\,\max(P_2 - P_{vs},\,0) \qquad (6)$$

$$C_{5L}\,\dot P_5 = F_{45} + I_5 \qquad (7)$$

**The veins** drain into the sinus. If ICP is above the sinus pressure, it squeezes their end, and the blood has to drain against ICP instead:

$$q_{vs} = \frac{P_v - \max(P_2, P_{vs})}{R_{vs1}} \qquad (8)$$

**The occlusion** multiplies the resistance of the left MCA by 1000 in the inflow of its territory:

$$q_{in} = \frac{P_{N,L} - P_k}{R_{MCA,L} + R/2} \qquad (9)$$

**After a long time** nothing changes any more, and production plus infusion equals resorption. From Eq. 6:

$$\text{ICP} = P_{vs} + \frac{q_f + I_5}{\alpha} \qquad (10)$$

A dot means "change per second". The code computes flows in mL/s; CSF flows are given per minute here and in the window (0.382 mL/min = 0.00637 mL/s, which is what Eq. 5 gives with the values below).
The values at rest are those of the calibrated model; `python run.py new --rest` prints most of them.

| Symbol | Meaning | Unit | At rest | Source | In the code (`cbfcsf/models/new_model.py`) |
| ------ | ------ | ------ | ------ | ------ | ------ |
| $q_{ICA,S}$ | blood flow through the internal carotid artery of side $S$ | mL/s | 6.25 | Eq. 1 | `_flows()`, output `q_ICA` |
| $P_{N,S}$ | pressure in the circle of Willis, side $S$ | mmHg | 96.44 | computed | `solve_algebraic()` |
| $R_{ICA}$ | resistance of that artery | mmHg·s/mL | 0.569 | from its size in Ursino & Giannessi (2010) | `R_ICA` |
| $q$, $q_n$ | blood flow of one territory, now and at rest | mL/s | 3.75 (MCA), 2.50 (rest of the hemisphere) | Ursino & Giannessi, Table 1 | output `q_k`; `q_n` |
| $x_{aut}$, $x_{CO_2}$ | state of autoregulation and of the CO2 reaction | – | 0, 0 | Ursino & Giannessi, Eq. 21–23 | `rhs()` |
| $\tau_{aut}$, $\tau_{CO_2}$ | how fast they react | s | 20, 40 | Ursino & Giannessi, Table 1 | `tau_aut`, `tau_CO2` |
| $G_{aut}$, $G_{CO_2}$ | gains | – | 0.9, 4.0 | Ursino & Giannessi, Table 1 | `G_aut`, `G_CO2` |
| $A$ | switches the CO2 reaction off when the flow falls below about half (ischemia) | – | 1.00 | Ursino & Giannessi, Eq. 23 | `rhs()` |
| $k_{CO_2}$, $b_{CO_2}$ | steepness and position of that switch | – | 15, −0.5 | Ursino & Giannessi: Table 1 (15) and the text on p. 961 (−0.5; Table 1 prints +0.5) | `k_CO2`, `b_CO2` |
| $V$, $V_n$ | blood volume that stretches the arterioles of one territory, now and at rest | mL | 2.91 (MCA), 1.94 (rest of the hemisphere) | Eq. 4 at rest | states `y[0:4]`; `V_n` |
| $C(x)$ | compliance (softness) of these arterioles; at most 1.4 times the resting value | mL/mmHg | 0.060, 0.040 | Ursino & Giannessi, Eq. 24–26, Table 1 | `_wall()`, output `C` |
| $P_k$ | pressure in these arterioles | mmHg | 58.04 | computed | `_flows()`, output `Pk` |
| $R$, $R_n$ | resistance of these arterioles, now and at rest | mmHg·s/mL | 17.60, 26.40 | **calibrated**, so that every territory has its flow $q_n$ at rest | `_wall()`; `R_n` |
| $q_f$ | CSF production | mL/min | 0.382 (550 mL/day) | Eq. 5, adapted from Ursino & Giannessi, Eq. 2 | `_flows()`, output `q_f` |
| $P_c$ | capillary pressure | mmHg | 25.05 | computed | `solve_algebraic()`, output `Pc` |
| $P_1$ | CSF pressure in the ventricles | mmHg | 10.49 | computed | `solve_algebraic()`, output `P1` |
| $P_2$ = ICP | CSF pressure around the brain | mmHg | 9.47 | computed | `solve_algebraic()`, output `ICP` |
| $R_f$ | resistance to CSF formation | mmHg·s/mL | 2286.7 | **calibrated**, so that production at rest is $S_1$ | `_calibrate()` |
| $S_1$ | CSF production at rest | mL/min | 0.382 | Vaněk (2015) | `S1` |
| $F_{out}$ | CSF resorption into the sinus | mL/min | 0.382 | Eq. 6, Vaněk (2015) | `_flows()`, output `F_out` |
| $\alpha$ | resorption conductance; $1/\alpha$ is the outflow resistance that an infusion test measures | mL/(min·mmHg) | 0.11 | Štěpáník's MATLAB code | `alpha` |
| $P_5$ | CSF pressure in the lumbar space | mmHg | 9.47 | computed | `rhs()`, output `P5` |
| $C_{5L}$ | compliance of the lumbar CSF space; falls with rising pressure | mL/mmHg | 0.63 | wall law of Vaněk (2015), **calibrated**: scaled so that the whole spinal storage at rest equals that of Ursino & Giannessi | `rhs()`, `C5L0` |
| $F_{45}$ | CSF flow from the thoracic to the lumbar space | mL/s | 0 | Vaněk (2015) | `rhs()` |
| $q_{vs}$ | blood flow from the veins into the sinus | mL/s | 12.5 | Ursino & Giannessi, Eq. 10 | `_flows()`, output `q_vs` |
| $P_v$ | venous pressure | mmHg | 14.05 | computed | `_flows()`, output `Pv` |
| $R_{vs1}$ | resistance of the squeezed end of the veins | mmHg·s/mL | 0.366 | Ursino & Giannessi, Table 1 | `R_vs1` |
| $q_{in}$ | blood flow through the left MCA into its territory | mL/s | 3.75 | Eq. 9 | `_flows()`, output `q_in` |
| $R_{MCA,L}$ | resistance of the left MCA | mmHg·s/mL | 1.44 (occluded: 1440) | from its size in Ursino & Giannessi (2010) | `R_MCA`, input `occlusion` |

**Assumed, calibrated, unknown.** Most values come from the two source models, not from patients. The values marked "calibrated" are computed so that the resting state is in balance; nothing is fitted to data. That
CSF production is driven by filtration is a **provisional assumption**; whether it holds in people is unknown, which is why the window can switch to a
constant rate. 47.5 mmHg for the inhalation of 5 % CO2 is assumed as well.

## 5. The panels and the table

| Panel | Shows | At rest | How it is computed (`NewModel.observe()`) |
| ------ | ------ | ------ | ------ |
| Input | what is done: $P_{aCO_2}$, $I_5$, the resistance $R_{MCA,L}$ as a multiple of its resting value, or (Rest) $P_a$ and $P_{vs}$ | | the inputs themselves |
| Cerebral blood flow, ΔCBF [%] | change of the total blood flow | 12.5 mL/s | sum of $q$ over the four territories, output `CBF` |
| Blood velocity in the left MCA, $\Delta v_{MCA,L}$ [%] | change of what a transcranial Doppler would measure | 60.9 cm/s | $q_{in}$ divided by the cross-section of the artery, whose radius follows its pressure (Ursino & Giannessi, Eq. 19–20), output `v_MCA` |
| Stressed blood volume, ΔCBV [mL] | change of the blood volume that stretches the vessels. Only changes have a meaning, not the total | 14.2 mL | sum of $V$ over the four territories plus the venous volume, output `Vblood` |
| Intracranial pressure, ICP [mmHg] | $P_2$ | 9.47 mmHg | output `ICP` |
| CSF flow [mL/min] | production $q_f$ and resorption $F_{out}$. Where resorption is higher, the CSF volume shrinks | 0.382 mL/min both | Eq. 5 and 6 |

Rows of the table marked * are values at the end of the change (just before the CO2, infusion or occlusion ends; in "Rest" at the end of the run). "Highest" and "lowest" ICP are
taken over the whole run, including the short jerk when a pressure is changed at 2 min.

**The line at the bottom** also says whether the model may be trusted for these settings:
- *Valid: no assumption of the model is violated.*
- *OUTSIDE THE VALID RANGE* (red): the equations were solved, but something happened that the model does not describe, for example arterial blood flowing backwards.
- *THE MODEL BREAKS* (red): the computation failed or contradicts itself. Do not use this run.

"Valid" means valid for the equations. It does not mean that the result is right for a patient.

**Known limits inside the slider ranges.** An infusion near 5 mL/min with a MAP near 40 mmHg is outside the valid range (ICP reaches the arterial pressure). The model breaks when
a raised autoregulation gain meets a high MAP: in steps of 20 mmHg, a gain of × 1.75 broke at 200 mmHg and × 2 from 180 mmHg on, while × 1.5 worked up to 200 mmHg
(`run_case(Settings(scenario='rest', MAP=..., aut=..., duration=20))` in `cbfcsf/ui.py`).

## 6. Experiments to try

For each one: run the first setting, press **Keep as reference**, change the setting, press **Run**. Everything not mentioned stays normal. The numbers are what the
window showed on 25 December 2026; the "Why" lines are interpretations of the equations. Any of them can also be printed without the window, for example
`python -c "from cbfcsf.ui import *; print(run_case(Settings(scenario='rest', MAP=120, aut=0))['key'])"`.

### 6.1 What autoregulation does

Scenario **Rest**. MAP 120 mmHg, then the same with the autoregulation gain at 0. Repeat with MAP 80 mmHg.

| | gain × 1 | gain 0 (blocked) |
| ------ | ------ | ------ |
| MAP 120: blood flow / CSF production / ICP | +1.5 % / 101.5 % of rest / 9.45 mmHg | +58.1 % / 158.1 % / 11.57 mmHg |
| MAP 80: the same | −9.8 % / 90.2 % / 9.22 mmHg | −45.5 % / 54.5 % / 7.71 mmHg |

**Expect:** with autoregulation the flow hardly changes at 120 mmHg; without it the flow follows the pressure steeply. Production goes with the flow. **Why:** working arterioles
narrow or widen until the flow is almost normal again (Eq. 2). At 80 mmHg they are already as wide as they can be, and still 10 % is missing. Blocked vessels do the opposite: a higher pressure stretches them, and a wider vessel has
less resistance.

### 6.2 A stronger infusion

Scenario **Lumbar infusion test**, duration 60 min. Infusion 1.5 mL/min, then 3 mL/min.

| | 1.5 mL/min | 3 mL/min |
| ------ | ------ | ------ |
| ICP after 60 min | 23.04 mmHg | 35.72 mmHg |
| blood flow | −2.1 % | −29.7 % |
| CSF production | 97.9 % of rest | 70.3 % |
| stressed blood volume | +0.93 mL | −1.44 mL |

**Expect:** ICP climbs to a plateau. At 1.5 mL/min the brain does not notice, at 3 mL/min blood flow and production fall. **Why:** ICP rises until resorption carries the extra fluid (Eq. 10). A high ICP lowers the pressure that
drives blood through the brain. Up to an ICP of about 25 mmHg autoregulation makes up for it; at about 30 mmHg the arterioles are fully widened, and from there on the flow falls steeply. Because production falls too, doubling the
infusion does not quite double the rise of ICP (+26.2 instead of 2 × 13.6 mmHg).

### 6.3 Which kind of CSF production? Look at the undershoot

Scenario **3 × CO2, end-tidal shape**. CSF production constant, then filtration-driven. This is the picture at the top of the page.

| | constant | filtration-driven |
| ------ | ------ | ------ |
| ICP at the end of the third inhalation | 10.92 mmHg | 11.53 mmHg |
| lowest ICP afterwards | 8.45 mmHg | 8.80 mmHg |
| blood flow at the end of the third inhalation | +31.4 % | +31.2 % |

**Expect:** the blood flow is almost the same, but ICP falls less below its resting value (9.47 mmHg) afterwards. **Why:** during the inhalations the extra blood pushes ICP up, resorption increases, and CSF is
lost. When the blood volume returns to normal, this CSF is missing and ICP undershoots. With filtration-driven production the higher blood flow produces extra CSF during the inhalations and
replaces part of the loss.

### 6.4 CO2 for a long time

Scenario **CO2 step**, duration 50 min. CSF production constant, then filtration-driven.

| | constant | filtration-driven |
| ------ | ------ | ------ |
| highest ICP | 12.19 mmHg | 12.35 mmHg |
| ICP after 50 min | 9.50 mmHg | 10.58 mmHg |
| CSF production after 50 min | 100 % of rest | 131.7 % |

**Expect:** almost the same peak, but only constant production lets ICP return to normal while CO2 is still high. **Why:** blood volume moves ICP only for a while, until resorption has removed the displaced CSF. A lasting change of
production moves ICP for good (Eq. 10). A long recording of ICP in hypercapnia could therefore tell the two assumptions apart.

### 6.5 More CO2 does not always do more

Scenario **CO2 step**. $P_{aCO_2}$ 47.5, then 55, then 70 mmHg.

| | 47.5 mmHg | 55 mmHg | 70 mmHg |
| ------ | ------ | ------ | ------ |
| blood flow | +31.6 % | +50.9 % | +51.0 % |
| stressed blood volume | +3.54 mL | +5.77 mL | +5.78 mL |

**Expect:** no further rise above about 55 mmHg. **Why:** the arterioles are then as soft and wide as the model allows (Eq. 4). This comes from the source model of Ursino & Giannessi; whether real vessels saturate like this was not tested.

### 6.6 CO2 when the arterial pressure is low

Scenario **CO2 step** at MAP 100, then at MAP 80 mmHg. Then **Rest**, duration 10 min, at MAP 80 mmHg.

| | CO2, MAP 100 | CO2, MAP 80 | no CO2, MAP 80 |
| ------ | ------ | ------ | ------ |
| blood flow | +31.6 % | −10.6 % | −10.6 % |
| stressed blood volume | +3.54 mL | +0.53 mL | +0.53 mL |

**Expect:** at MAP 80 mmHg CO2 does nothing. **Why:** autoregulation has already widened the arterioles completely to keep the flow, so there is nothing left for CO2. In the model a missing CO2 response is a sign that the
reserve is used up.

### 6.7 An occluded artery needs pressure

Scenario **Left MCA occlusion**. MAP 100, then 140, then 70 mmHg.

| | MAP 100 | MAP 140 | MAP 70 |
| ------ | ------ | ------ | ------ |
| flow in the territory of the left MCA | 12.2 % of rest | 19.3 % | 7.2 % |
| total blood flow | −26.4 % | −22.7 % | −54.7 % |

**Expect:** the territory keeps a small flow, and this flow grows with the arterial pressure. **Why:** the artery itself is closed (Eq. 9), and the only way in are thin connections from the neighbouring territory. The vessels behind the
occlusion are already fully widened, so the flow rises and falls with the pressure.

### 6.8 A high pressure in the sinus

Scenario **Rest**. Sinus pressure 15 mmHg against the normal 6 mmHg (keep a normal Rest run as reference).

| | 6 mmHg | 15 mmHg |
| ------ | ------ | ------ |
| ICP after 30 min | 9.47 mmHg | 18.42 mmHg |
| blood flow | 0 % | −1.1 % |
| stressed blood volume | 0 mL | +0.61 mL |

**Expect:** ICP rises by almost as much as the sinus pressure (+8.95 of 9 mmHg), and the blood flow hardly notices. **Why:** CSF can be resorbed only while ICP is above the sinus pressure (Eq. 6). In the long run ICP therefore stays 3.4–3.5 mmHg above it:
that is the pressure difference that carries away the normal production. Autoregulation keeps the flow. (After *lowering* the sinus pressure ICP needs more than an hour to settle.)

## 7. The saved files

`outputs/ui/ui_<date>_<time>_<scenario>.png` is a picture of the whole window, with the settings. The `.csv` with the same name has the curves (one row per second, for runs longer than 1 h one per 5 s). Its first lines start with `#` and hold the settings, the validity and the key
numbers; `pandas.read_csv(file, comment="#")` skips them. A reference gets its own `_reference.csv`. The folder is not part of the repository.

## 8. How the window was checked

`python run.py ui --selftest` compares the window with results obtained in other ways:

| Check | What is compared | Result |
| ------ | ------ | ------ |
| U0 | the window's integration with the model's own `simulate()`, five scenarios | largest difference 5e-6 (mmHg, mL/s or mL); the exact size depends on the computer |
| U1 | rest stays at rest | ICP and flow constant to round-off |
| U2, U3 | CO2, infusion, occlusion, arterial and sinus pressure, both kinds of CSF production, against results recorded earlier by `python run.py new` and its options `--csf-production`, `--limits`, `--production-sweeps` | all equal to the last printed digit |
| U4 | three points of the production sweeps (`python run.py new --production-sweeps`) | the same to the printed digit (71.9, 158.3 and 101.5 % of rest) |
| U5 | the buttons: Run, Keep as reference, Clear reference, Save | all as intended |
| U6 | violated assumptions of the model in all these runs | none |

The window uses the equations of `cbfcsf/models/new_model.py` unchanged. Only the numerical helper of the solver (its Jacobian matrix) is computed in a faster way than in `simulate()`.
