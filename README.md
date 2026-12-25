### Model Comparison: Cerebrovascular Hemodynamics vs. Craniospinal CSF Hydrodynamics
**A Mathematical & Clinical Comparison of Ursino (2010), Štěpáník (2009), and Vaněk (2015) Models**

*Prepared for Bachelor Thesis*

**The new model** (one model built from the physics of Ursino and Vaněk; this README covers the three source models) is described
in full in **[NEW_MODEL.md](NEW_MODEL.md)**: structure and diagram, variables, equations, parameters, results of the CO2, LIT and
stroke scenarios, comparison with the source codes, limits, and how to run it.

--------------------------------------------------------------------------------

#### How to run (layout since 20 Nov 2026)

Python 3.14, packages in `requirements.txt` (`pip install -r requirements.txt`). Run from the repository root:

```
python run.py --list                    models, flags and experiments
python run.py new                       new 0D model: default run (all scenarios, cross-checks, figures; ~30 s)
python run.py new --rest --co2 --lit    only these parts of the default run
python run.py new --all                 + calibration, sensitivity, options, LIT fit, parameter sensitivity (~20 min)
python run.py new --etco2               only: 5 % CO2 3 x 3 min, end-tidal-shaped input (placeholder shape; not in --all; ~30 s)
python run.py new --etco2-csv FILE ...  only: the model driven by a measured end-tidal curve (--etco2-unit, --cycles; see --help)
python run.py new --etco2-preset all    only: the same with measured population values against the placeholder (not in --all; ~25 s)
python run.py new --etco2-capno PATH    only: the model driven by a capnometer recording; PATH = synthetic: checks of the reader (~40 s)
python run.py new --csf-production      only: constant vs filtration-driven CSF production (the default), q_f = max(0, (P_c - P_1)/R_f),
                                        adapted from Ursino & Giannessi (2010, Eq. 2) (not in --all; ~1 min)
python run.py new --limits              only: limits of validity, one input swept at a time (not in --all; ~2 min, 8 processes)
python run.py new --limits-extra        only: second part (epidural, respiration, occlusion + MAP/CO2, MAP x CO2; ~4 min)
python run.py new --production-sweeps   only: what CSF production depends on, one quantity at a time (~20 s, 8 processes)
python run.py ui                        interactive window for the new model: sliders, Run, compare (guide: docs/ui_guide.md)
python tools/explain_numbers.py         prints the numbers needed to follow the new model by hand (resting state step by step, one
                                        evaluation of the equations, the scenarios over time; writes no file)
python run.py ursino --all              Ursino 2010: baseline, steal figure, node-pressure check
python run.py vanek --all               Vanek 2015: baseline, lumbar infusion test
python run.py stepanik --all            Stepanik: baseline, lumbar infusion test
python run.py exp <name> [args]         analyses in experiments/
python run.py <model> --help            every flag explained
```

Figures and tables go to `outputs/<model>/` (new, ursino, vanek, stepanik, compare, coupling); the interactive window saves to `outputs/ui/` (not in the repository).

| Folder | Content |
| ------ | ------ |
| `cbfcsf/models/` | `ursino_2010.py`, `vanek_2015.py`, `stepanik_2009.py`, `new_model.py` (`Inputs`, `NewModel`) |
| `cbfcsf/checks/` | the checks of each model (`new.py`: tests of the new model and its main run) |
| `cbfcsf/` | `crosscheck.py` (new model vs the source codes), `fit_lit.py` (LIT fitting tool), `plots.py`, `ui.py` (interactive window), `common/` (shared helpers), `cli.py` (behind `run.py`) |
| `experiments/` | analyses (not checks) |
| `tools/` | `explain_numbers.py`: the new model with real numbers, step by step |
| `mat_models/` | thin wrappers: every old command still works |
| `tests/` | `test_regression.py`: re-runs every command and compares with `tests/golden/` exactly |

Old commands (from `mat_models/`) and their new form (from the repository root):

| Old command | New command |
| ------ | ------ |
| `python new_model.py` and its flags (`--calibrate`, `--sensitivity`, `--params`, `--options`, `--fit`, `--all`, `--fit-csv FILE --rate R --t-on A --t-off B`) | `python run.py new` with the same flags |
| `python ursino_2010_model.py` | `python run.py ursino --baseline` |
| `python urs_steal_test.py` | `python run.py ursino --steal` |
| `python urs_dynamic_pa_test.py check` | `python run.py ursino --aux-check` |
| `python vanek_2015_model.py` | `python run.py vanek --baseline` |
| `python run_vanek_lumbar_infusion.py` | `python run.py vanek --lit` |
| `python stepanik_2009_csf_model.py` | `python run.py stepanik --baseline` |
| `python stepanik_run_lumbar_infusion.py` | `python run.py stepanik --lit` |
| `python urs_dynamic_pa_test.py` (or `full`, `table`, `profile`, `export`) | `python run.py exp urs_dynamic_pa_test` (same mode) |
| `python urs_cd_sigmoid.py` | `python run.py exp urs_cd_sigmoid` |
| `python urs_occlusion_stiffness_test.py` | `python run.py exp urs_occlusion_stiffness_test` |
| `python vanek_icp_sensitivity_tests.py` | `python run.py exp vanek_icp_sensitivity_tests` |
| `python vanek_c2b0_sweep.py` | `python run.py exp vanek_c2b0_sweep` |
| `python vanek_pb_step_test.py` | `python run.py exp vanek_pb_step_test` |
| `python compare_all_models.py` | `python run.py exp compare_all_models` |
| `python vanek_driven_by_ursino.py` (or `D80`) | `python run.py exp vanek_driven_by_ursino` (same argument) |
| `python VU_unified_brain_model.py` | `python run.py exp VU_unified_brain_model` |
| `python unified_brain_model.py` | removed (superseded by `VU_unified_brain_model.py`) |

Parts 1-6 below were written before this layout; the file names in Part 6 are the old ones (still valid as commands).

--------------------------------------------------------------------------------

#### Part 1: Ursino & Giannessi (2010) Model
##### Core Biophysical Purpose
*   **Primary Domain:** Regional Cerebral Blood Flow (CBF), Circle of Willis collateral redistribution, active autoregulation, and $\mathrm{CO}_2$ reactivity.
*   **State Vector:** 23 Ordinary Differential Equations (ODEs).
##### Key Architectural Features
1.  **Anatomical Grid:**
    *   6 regional brain territories: Left/Right Middle ($ml, mr$), Anterior ($al, ar$), and Posterior ($pl, pr$) Cerebral Arteries.
    *   Circle of Willis collateral bridges: Anterior Communicating Artery ($\mathrm{ACoA}$) and Posterior Communicating Arteries ($\mathrm{PCoA}$).
    *   Distal cortical anastomoses ($R_{c,ams}, R_{c,pms}, R_{c,aa}, R_{c,pp}$).
2.  **Active Control Mechanisms:**
    *   **Autoregulation ($x_{\mathrm{aut}}$):** 1st-order low-pass filter ($\tau = 20\text{ s}$) driving vasomotion based on relative flow error $\mathrm{rel\_q} = (q - q_n)/q_n$.
    *   **$\mathrm{CO}_2$ Reactivity ($x_{\mathrm{CO}_2}$):** Vasodilation/vasoconstriction response ($\tau = 40\text{ s}$) driven by $P_a\mathrm{CO}_2$ fluctuations.
    *   **Ischemic Acidosis Suppression ($A_{\mathrm{CO}_2}$):** Sigmoidal switch suppressing $\mathrm{CO}_2$ reactivity when flow drops below $-50\%$ of normal ($\mathrm{rel\_q} < -0.5, b_{\mathrm{CO}_2} = -0.5$).
3.  **Active Resistance & Compliance Coupling:**

$$C_d(x) = C_{dn} \cdot \left[ \left(1 - \frac{\Delta C}{2}\right) + \frac{(1 + \frac{\Delta C}{2}) e^{x/k_{Cd}}}{1 + e^{x/k_{Cd}}} \right]$$

$$R_d = k_R \cdot \frac{C_{dn}^2}{V_d^2}$$

##### Key Simulation Benchmark: Unilateral ICA Occlusion & Steal Phenomenon
*   **Baseline Left MCA Flow:** $3.75\text{ mL/s}$
*   **100% Left ICA Occlusion (Pre-Hypercapnia):** Drops to $1.53\text{ mL/s}$ (Ischemic territory maximally dilates via autoregulation).
*   **Hypercapnia Challenge ($P_a\mathrm{CO}_2 = 60\text{ mmHg}$):**
    *   **Healthy Right MCA Flow:** Surges from $3.79\text{ mL/s} \rightarrow 5.77\text{ mL/s}$ (+52%).
    *   **Ischemic Left MCA Flow:** Drops from $1.53\text{ mL/s} \rightarrow 1.43\text{ mL/s}$ (**Steal Phenomenon confirmed**).
    *   **Mechanism:** Vasodilation on the healthy side lowers Circle of Willis perfusion pressure, actively stealing blood away from the ischemic territory.

--------------------------------------------------------------------------------

#### Part 2: Zbyšek Štěpáník (2009) Model
##### Core Biophysical Purpose
*   **Primary Domain:** Craniospinal CSF transport, pressure distribution across 5 anatomical compartments, and lumbar infusion test diagnostics.
*   **State Vector:** 5 Differential Equations for relative pressure differentials.
##### Compartmental Layout
1.  **Compartment 1:** Ventricles ($P_1$)
2.  **Compartment 2:** Intracranial Subarachnoid Space ($P_2 / \mathrm{ICP}$)
3.  **Compartment 3:** Cervical Subarachnoid Space ($P_3$)
4.  **Compartment 4:** Thoracic Subarachnoid Space ($P_4$)
5.  **Compartment 5:** Lumbar Subarachnoid Space ($P_5$)
##### Architectural Characteristics & Native Boundaries ($P_V = 2.0\text{ mmHg}$)
*   **Single Boundary Interface:** Driven primarily by an arterial boundary ($a$) with baseline compliance $C_{2A0} = 0.20\text{ mL/mmHg}$.
*   **Compressed Venous Bed:** At native $P_V = 2.0\text{ mmHg}$, the transmural pressure $p_{2V} = P_2 - P_V = 8.0\text{ mmHg}$ compresses venous compliance down to $0.074\text{ mL/mmHg}$.
*   **Pressure Elevation:** Reaches a high 5-minute peak ICP of **$24.32\text{ mmHg}$ ($330.8\text{ mmH}_2\mathrm{O}$)**, yielding a calculated outflow resistance $R_{\mathrm{out}} \approx 9.51\text{ mmHg/(mL/min)}$. These values depend on the solver tolerance (see the caveat in Part 4); the analytic steady state is $23.64\text{ mmHg}$.

--------------------------------------------------------------------------------

#### Part 3: Petr Vaněk (2015) 3rd Generation Model
##### Core Biophysical Purpose
*   **Primary Domain:** Extended craniospinal CSF transport, multi-frequency (cardiac + respiratory) boundary forcing, and clinical long-term ICP recording.
*   **State Vector:** 5 Differential Equations with explicit dual arterial/venous driving terms.
##### Structural Upgrades Over Štěpáník (2009)
1.  **Explicit Intracranial Venous Sub-Compartment ($b$ / mozkové žíly):**
    *   Štěpáník's model used a single arterial interface ($a$). Vaněk explicitly split the boundary into arterial ($a$) and venous ($b$) sub-compartments.
    *   Added venous compliances: $C_{1b0} = 0.60\text{ mL/mmHg}$ (Ventricles) and $C_{2b0} = 0.60\text{ mL/mmHg}$ (Intracranial SAS).
2.  **Physiological Compliance Adjustment:**
    *   Reduced maximum arterial compliance by 10x ($C_{2a0} = 0.02\text{ mL/mmHg}$ vs. Štěpáník's $0.20\text{ mL/mmHg}$) to reflect realistic arterial stiffness.
    *   Shifted ~85–90% of spatial volume buffering onto the highly compressible venous bed ($C_{2b0} = 0.60\text{ mL/mmHg}$).
3.  **Damped Pressure Derivative & Time Constant:**

$$\frac{dP_2}{dt} = \frac{dV_2/dt + C_{2a}\frac{dP_a}{dt} + C_{2b}\frac{dP_b}{dt}}{C_{2a} + C_{2b}}$$

The compressible venous cushion increases the overall system time constant ($\tau = R \cdot C$), preventing artificial pressure spikes during fluid infusion.

##### Lumbar Infusion Test Results ($P_b = 10.0\text{ mmHg}$)
*   **5-Minute Peak ICP ($P_2$):** Reaches **$16.76\text{ mmHg}$ ($227.9\text{ mmH}_2\mathrm{O}$)**; the analytic steady state $23.64\text{ mmHg}$ is reached after about 15 min of infusion.
*   **Damping Effect:** Shows a ~$102.9\text{ mmH}_2\mathrm{O}$ lower pressure than Štěpáník after 5 minutes due to venous cushioning (part of this gap is Štěpáník's solver error, see Part 4).

--------------------------------------------------------------------------------

#### Part 4: Quantitative Side-by-Side Comparison
##### Lumbar Infusion Test Metrics ($1.5\text{ mL/min}$ for 300 seconds, Native Boundaries)
Numbers from `python run.py exp compare_all_models` (re-run 20 Nov 2026); "5-min" values are the mean over 300–350 s, i.e. 4–4.8 min after the infusion starts at 60 s.

**Caveat (Štěpáník):** its values depend on the solver tolerance of `run_stepanik_simulation()` (RK45, `RelTol` = 1e-3). With `RelTol` = 1e-6 the 5-min ICP is $20.38\text{ mmHg}$ instead of $24.32$, and during a longer infusion the default run overshoots the analytic plateau ($36\text{ mmHg}$ after 15 min instead of $23.64$). Vaněk's model (Radau, `rtol` = 1e-5) reaches the plateau.

| Metric / Parameter | Štěpáník (2009) | Vaněk (2015) | Difference / Biophysical Impact |
| ------ | ------ | ------ | ------ |
| **Intracranial Boundary** | Single Arterial ($a$) | Dual Arterial ($a$) + Venous ($b$) | Venous bed added for vascular cushioning |
| **Native Boundary Pressure** | $P_V = 2.0\text{ mmHg}$ | $P_b = 10.0\text{ mmHg}$ | Native baseline venous drainage pressure |
| **Max Arterial Compliance ($C_{2a0}$)** | $0.20\text{ mL/mmHg}$ | $0.02\text{ mL/mmHg}$ | 10x reduction reflecting arterial stiffness |
| **Max Venous Compliance ($C_{2b0}$)** | Unformalized ($0.60$) | $0.60\text{ mL/mmHg}$ | Handles 85–90% of intracranial volume buffering |
| **Baseline ICP ($P_{2,0}$)** | $10.05\text{ mmHg}$ | $9.96\text{ mmHg}$ | Normal baseline resting pressure |
| **5-Min Peak Infusion ICP ($P_{2,\text{inf}}$)** | **$24.32\text{ mmHg}$** | **$16.76\text{ mmHg}$** | **$7.56\text{ mmHg}$ lower in Vaněk** |
| **5-Min Peak ICP in $\text{mmH}_2\mathrm{O}$** | **$330.8\text{ mmH}_2\mathrm{O}$** | **$227.9\text{ mmH}_2\mathrm{O}$** | **$102.9\text{ mmH}_2\mathrm{O}$ lower in Vaněk** |
| **Full Steady-State ICP (analytic)** | **$23.64\text{ mmHg}$ ($321.5\text{ mmH}_2\mathrm{O}$)**, not reached by the simulation (see caveat) | **$23.64\text{ mmHg}$ ($321.5\text{ mmH}_2\mathrm{O}$)**, reached after about 15 min | Same linear resorption in both: $P_{eq} + I_{inf}/\alpha = 10 + 1.5/0.11$ |
| **ICP Elevation ($\Delta P$)** | $14.27\text{ mmHg}$ | $6.80\text{ mmHg}$ | Vaněk dampens transient pressure rise |
| **Apparent $R_{\text{out}}$ at $t=5\text{ min}$** | $9.51\text{ mmHg/(mL/min)}$ | $4.53\text{ mmHg/(mL/min)}$ | Longer time constant delays plateau in Vaněk |

--------------------------------------------------------------------------------

#### Part 5: Comprehensive 3-Model Summary Matrix
| Feature / Dimension | Ursino & Giannessi (2010) | Štěpáník (2009) | Petr Vaněk (2015) |
| ------ | ------ | ------ | ------ |
| **Primary Domain** | **Cerebral Hemodynamics & Blood Flow** | **Craniospinal CSF Hydrodynamics** | **Craniospinal CSF Hydrodynamics** |
| **Anatomical Scope** | 6 Regional Territories + Circle of Willis | 5 Spatial Compartments (Ventricles to Lumbar) | 5 Spatial Compartments + Dual Vascular Boundaries |
| **Active Regulation** | **Autoregulation & $\mathrm{CO}_2$ Reactivity** | None (Passive tissue compliances) | None (Passive non-linear compliances) |
| **Vascular Mechanics** | Active $R_d(x)$ & $C_d(x)$ state functions | Single arterial boundary ($a$) | Dual arterial ($a$) + venous ($b$) sub-compartments |
| **Key Clinical Phenomenon** | Hypercapnia, Steal, Carotid Stenosis | Lumbar Infusion Test, $R_{\text{out}}$ | Lumbar Infusion Test, Venous Cushioning |
| **Suitability for RL Agent** | **Primary Engine** (Native control variables) | Benchmark model | Benchmark model |

--------------------------------------------------------------------------------

#### Part 6: Repository File Structure & Execution Guide

This repository contains core mathematical model definitions, standalone clinical test runners, parameter sensitivity suites, and unified multi-scale integration pipelines.

##### 1. Core Model Definition Libraries
*   **`ursino_2010_model.py`**
    *   **Description:** Implements Ursino & Giannessi's (2010) 23-ODE lumped-parameter model of cerebral hemodynamics, Circle of Willis collateral circulation, active autoregulation, and $\mathrm{CO}_2$ reactivity across 6 regional brain territories.
    *   **Usage:** Run standalone validation test via `python ursino_2010_model.py` or import `Ursino2010Model` into higher-level simulation scripts.
*   **`stepanik_2009_csf_model.py`**
    *   **Description:** Implements Zbyšek Štěpáník's (2009) 2nd-generation 5-compartment craniospinal CSF model, capturing non-linear tissue compliances and pressure-dependent dural resorption across ventricles and spinal subarachnoid spaces.
    *   **Usage:** Run baseline 10s craniospinal simulation via `python stepanik_2009_csf_model.py` or import `Stepanik2009Model` / `run_stepanik_simulation`.
*   **`vanek_2015_model.py`**
    *   **Description:** Implements Petr Vaněk's (2015) 3rd-generation 5-compartment craniospinal CSF model featuring explicit dual arterial ($a$) and venous ($b$) sub-compartments for realistic vascular cushioning.
    *   **Usage:** Core library file imported by downstream infusion and unified simulation scripts.

##### 2. Integrated Multi-Scale & Benchmarking Pipelines
*   **`VU_unified_brain_model.py`**
    *   **Description:** Primary 28-ODE sequential multi-scale pipeline coupling Ursino's active vascular engine ($\Delta V_{\mathrm{blood}}, P_v$) as dynamic boundary conditions into Vaněk's 5-compartment CSF solver. Supports combined clinical stress tests (ICA occlusion, hypercapnia, lumbar infusion) and exports standardized CSV datasets formatted for a PC-MRI validation pipeline.
    *   **Usage:** Execute via `python VU_unified_brain_model.py`.
*   **`unified_brain_model.py`**: removed on 20 Nov 2026 (initial prototype, superseded by `VU_unified_brain_model.py`; its outputs stay in `outputs/coupling/`).
*   **`compare_all_models.py`**
    *   **Description:** Multi-model comparison script executing Ursino (2010), Štěpáník (2009), and Vaněk (2015) side-by-side under identical challenges to output comparative summary metrics ($R_{\mathrm{out}}$, peak ICP) and 4-panel publication plots.
    *   **Usage:** Execute via `python compare_all_models.py`.

##### 3. Clinical Diagnostic Test Runners
*   **`run_vanek_lumbar_infusion.py`**
    *   **Description:** Standalone clinical simulation executing a standard 500-second Lumbar Infusion Test ($1.5\text{ mL/min}$ for 300s into lumbar SAS) on Vaněk's (2015) model. Calculates outflow resistance ($R_{\mathrm{out}}$) and outputs a 6-panel clinical diagnostic plot.
    *   **Usage:** Execute via `python run_vanek_lumbar_infusion.py`.
*   **`stepanik_run_lumbar_infusion.py`**
    *   **Description:** Standalone clinical simulation executing a standard 500-second Lumbar Infusion Test on Štěpáník's (2009) model, evaluating CSF pressure elevation without venous cushioning and generating matching 6-panel diagnostic figures.
    *   **Usage:** Execute via `python stepanik_run_lumbar_infusion.py`.

##### 4. Specialized Diagnostic & Sensitivity Analysis
*   **`urs_steal_test.py`**
    *   **Description:** Diagnostic script simulating Ursino's microvascular response during hypercapnia, visualizing the **microvascular steal phenomenon**, Starling resistor terminal venous collapse, and dynamic venous pressure backup ($P_v > P_{\mathrm{ic}}$).
    *   **Usage:** Execute via `python urs_steal_test.py`.
*   **`urs_occlusion_stiffness_test.py`**
    *   **Description:** Sensitivity test script evaluating how altering pial microvascular compliance ($C_{dn}$ at $0.5\times, 1.0\times, 2.0\times$) modulates the height of the intracranial pressure (ICP) spike during hypercapnia and unilateral carotid occlusion.
    *   **Usage:** Execute via `python urs_occlusion_stiffness_test.py`.
*   **`vanek_icp_sensitivity_tests.py`**
    *   **Description:** Parameter sensitivity suite evaluating how variations in Vaněk's venous compliance ($C_{2b0}$), dural sinus pressure ($P_b$), and CSF outflow resistance ($R_o$) alter peak plateau ICP and time constants during fluid infusion.
    *   **Usage:** Execute via `python vanek_icp_sensitivity_tests.py`.

--------------------------------------------------------------------------------

#### Part 7: Specific Questions
1.  **Data Formats for Validation:** 
*	For the MRI project, what specific clinical data channels will be provided for model validation? Are we targeting Phase-Contrast MRI flow velocities (mL/s) in the internal carotid arteries, or time-resolved ventricular volume changes?*
2. **Sampling Frequency &amp; Time Grid:**
*	"Our differential equation solver (* *solve\_ivp* *) outputs data on an* **adaptive time grid** *with sub-millisecond precision during pressure transients. Does your PC-MRI processing pipeline prefer our raw adaptive time steps, or should we export the CSV resampled to a fixed frequency (e.g., 50 Hz or 100 Hz) matching your scanner's cardiac cine frame rate?"*
3. **Target Patient Parameters:**
*	"Is primary goal to overlay our simulated $F_{23}$ flow curves onto patient MRI scans to estimate non-invasive craniospinal compliance ($C = \frac{dV}{dP}$) and outflow resistance ($R_{\mathrm{out}}$)?"
