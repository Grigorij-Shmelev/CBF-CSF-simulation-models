# A new 0D model of cerebral blood volume and CSF dynamics

*Model description and README · Bachelor's thesis: 0D model of cerebral blood flow and CSF dynamics · state of 25 December 2026 (branch `new-model`)*

All numbers below come from the current code: `python run.py new` and its stages (Section 6). The regression test
`tests/test_regression.py` checks that they do not change. *(inference)* marks an interpretation, not a code result.
"Ursino's code" and "Vaněk's code" mean the Python implementations of the two published models in this repository
(`cbfcsf/models/ursino_2010.py`, `vanek_2015.py`), not the authors' own programs.

> **Summary**
>
> 1. **One model, not a coupling.** It takes the vessel walls, autoregulation and CO2 reactivity from Ursino & Giannessi (2010)
>    and the CSF compartments and spinal walls from Vaněk (2015), and puts them inside one rigid skull:
>    4 arterial compartments (MCA territory and rest of brain, left and right), 1 venous compartment, 5 CSF compartments.
> 2. **Volumes are the states, ICP is solved.** 18 differential equations (blood and CSF volumes, spinal CSF pressures,
>    control states). ICP and four other pressures are algebraic: at every instant they take the values at which the volume
>    balance of the full, rigid skull holds.
> 3. **The resting state uses literature values only, nothing is fitted:** ICP 9.47 mmHg, CBF 12.5 mL/s, stressed blood volume 14.2 mL.
> 4. **The three required scenarios.** 5 % CO2: CBF +31.6 %, stressed CBV +3.5 mL. Lumbar infusion test (1.5 mL/min for 10 min):
>    CBV **rises** by 0.9 mL. Left MCA occlusion (30 min): residual flow 12 % of rest in the territory, CBV −2.5 mL.
> 5. **It agrees with the source models** (as implemented in this repository) on the scenarios each of them can run: within 0.3 percentage
>    points of Ursino's code in flow (MCA occlusion, 5 % CO2, arterial pressure 100 → 80 mmHg; 1.3 points at 60 mmHg CO2) and within 9 % of
>    Vaněk's code in the ICP rise after 5 min of infusion.
> 6. **CSF production is driven by filtration, for now.** The more the capillary pressure exceeds the ventricular pressure, the more
>    CSF is produced; in practice production follows blood flow, so a lasting change of CBF also moves ICP. This is a provisional
>    assumption; constant production is available as an option (Section 4.10).
> 7. **Known limits:** no patient data yet; stressed (not absolute) volumes; the ICA occlusion is not validated (no basilar
>    inlet); the cardiac ICP pulse is about 1.8× too large.

---

## How to read this model

Begin with the diagram (Fig. 1): blood is black, CSF is blue, and every bulge stores something. The rest follows from three kinds of equations:
a flow is a pressure difference divided by a resistance; a volume changes by inflow minus outflow; a wall law says which pressure belongs to a
volume. **What a symbol means**, its unit and its name in the code: Table 1 in [Section 2](#2-variable-declaration). **Where a number comes from**
(literature, computed at rest, chosen, or only a placeholder): the parameter table in [Section 3.7](#37-parameters). For a first reading take the
summary, Fig. 1, [Section 3.1](#31-why-the-states-are-volumes-and-icp-is-solved) (why ICP is solved and not integrated),
[Section 3.6](#36-resting-state-newmodel_calibrate) (how the resting pressures follow from each other) and the results in
[Section 4.1](#41-overview). `python tools/explain_numbers.py` prints the resting state step by step and one evaluation of the equations with all
intermediate values, so that both can be followed by hand.

Abbreviations: CBF, CBV = cerebral blood flow, cerebral blood volume; CSF = cerebrospinal fluid; ICP = intracranial pressure; SAS = subarachnoid
space; MCA, ICA = middle cerebral, internal carotid artery; LIT = lumbar infusion test.

## 1. Purpose and requirements

The model simulates the **time course of the intracranial volumes** (cerebral blood volume CBV and CSF volume; the volume of the brain is
assumed constant) together with ICP and the regional blood flows, in three scenarios:

| Scenario | Question | Minimal mechanism needed |
| ------ | ------ | ------ |
| Hypercapnic challenge (CO2) | By how many percent does CBV rise? | CO2 → arteriolar dilation (Ursino's control of the compliance) |
| Lumbar infusion test (LIT) | How does cerebral volume change when CSF pressure rises? | Spinal CSF chain and resorption (Vaněk), ICP acting on the vessels |
| Ischemic stroke (MCA occlusion) | Does CBV of the territory collapse or stagnate? | At least two blood compartments per side with a collateral path |

Design choices and why:

| Choice | Why |
| ------ | ------ |
| A new model from the physics of both, not Ursino → CSV → Vaněk | The coupled pipeline passed pressures between two models that each lacked half of the picture (Vaněk has no blood compartments, Ursino has no CSF volumes). One model can conserve volume across blood and CSF. |
| 4 arterial compartments: MCA territory + rest of brain, per side | A stroke needs more than one blood compartment per side, so that blood can reach the occluded territory by another route (anastomosis $R_c$). Finer anatomy would add parameters that cannot be measured. |
| Circle of Willis lumped into 5 resistances | Enough to occlude an MCA or an ICA; all values follow from Ursino's geometry or his resistances (Section 3.7). |
| 1 shared venous compartment with a collapsible outlet | It holds about a third of the stressed CBV (4.5 of 14.2 mL) and takes half of the stroke drop. Ursino also uses one shared venous bed. |
| Vaněk's 5 CSF compartments and spinal walls | Needed for the LIT (infusion into the lumbar compartment). Where Ursino and Vaněk disagree, Vaněk is followed unless that goes against physiology. |
| Blood walls use Ursino's laws, CSF walls Vaněk's | Vaněk has no autoregulation or CO2 mechanism, and his venous-wall parameters are untuned placeholders. |
| CSF production driven by filtration from the capillaries, not constant (provisional) | An exception to following Vaněk: production should be able to react to pressure and flow. The form is Ursino's, the resting value Vaněk's (Section 4.10). |
| Volumes as states, the skull rigid, brain volume constant | The quantity of interest is volume over time, with real initial volumes. A rigid skull filled with incompressible contents turns the cranial pressures into algebraic unknowns (Section 3.1). Edema and brain deformation are left for later. |
| Pulsatile-capable equations, scenarios run with mean inputs | CBV varies within each heartbeat, so a recorded arterial waveform must be accepted as input; the slow scenarios do not need it. |

The source models (`cbfcsf/models/ursino_2010.py`, `vanek_2015.py`, `stepanik_2009.py`) are not modified: the new model is a
separate file, `cbfcsf/models/new_model.py`.

## 2. Variable declaration

![Hydraulic analog of the new model](docs/new_model_diagram.svg)

**Fig. 1.** Hydraulic analog of the new model as implemented in `cbfcsf/models/new_model.py` (drawn in the style of
Ursino & Giannessi 2010, Fig. 1). Every bulge is one state: a blood volume inside the skull, a CSF pressure in the spinal
canal. Junctions without a bulge are algebraic nodes. The skull is rigid and has no compliance of its own; the cranial
SAS fills the space around the vessels, and its pressure $P_2$ (= ICP) is algebraic too. Black: blood; blue: CSF. An open circle is a
connection to the SAS ($P_2$) or to the capillaries ($P_c$): CSF production $q_f$ is driven by the capillary pressure through $R_f$, but its volume is
not taken from the blood (Section 4.10).

**Table 1.** Symbols, code names, meanings and units. $k \in \lbrace mL, rL, mR, rR \rbrace$ ($m$ = MCA territory, $r$ = rest of brain;
$L$, $R$ = side); $S \in \lbrace L, R \rbrace$.

| Symbol | Code name | Meaning | Unit |
| ------ | ------ | ------ | ------ |
| **Inputs** (functions of time, class `Inputs`) | | | |
| $P_a$ | `Pa` | arterial pressure at both ICA inlets (100 at rest) | mmHg |
| $P_{aCO_2}$ | `PaCO2` | arterial CO2 partial pressure (40 at rest) | mmHg |
| $P_{vs}$ | `Pvs` | dural sinus pressure (6) | mmHg |
| $P_C, P_T, P_L$ | `PC`, `PT`, `PL` | epidural pressures, cervical, thoracic, lumbar (2) | mmHg |
| $I_1 \dots I_5$ | `infusion(t)` | infusion rates into the CSF compartments (LIT: $I_5$) | mL/s |
| – | `occlusion(t)` | multipliers of $R_{MCA,L}, R_{MCA,R}, R_{ICA,L}, R_{ICA,R}$ (1 = open, 1000 = occluded) | – |
| **State variables** `y` (18) | | | |
| $V_k$ | `y[0:4]` | arterial (arteriolar) stressed volumes, order mL, rL, mR, rR | mL |
| $V_v$ | `y[4]` | venous stressed volume | mL |
| $V_1, V_2$ | `y[5]`, `y[6]` | CSF volume of the ventricles and of the cranial SAS | mL |
| $P_3, P_4, P_5$ | `y[7:10]` | CSF pressure, cervical, thoracic, lumbar | mmHg |
| $x_{aut,k}$ | `y[10:14]` | autoregulation state | – |
| $x_{CO_2,k}$ | `y[14:18]` | CO2 reactivity state | – |
| **Algebraic unknowns** (5, solved at every call of `solve_algebraic()`) | | | |
| $P_1$ | `P1` | ventricular CSF pressure | mmHg |
| $P_2$ | `P2`, output `ICP` | cranial SAS pressure = **ICP** | mmHg |
| $P_c$ | `Pc` | capillary pressure (all four compartments drain here) | mmHg |
| $P_{N,L}, P_{N,R}$ | `PNL`, `PNR` | node pressures of the lumped Circle of Willis | mmHg |
| **Derived quantities** (computed from states and unknowns) | | | |
| $P_k$ | `Pk` | pressure in arterial compartment $k$: $P_2 + V_k/C_k$ | mmHg |
| $P_v$ | `Pv` | venous pressure | mmHg |
| $q^{in}_k$, $q_k$ | `q_in`, `q_k` | inflow into and outflow from compartment $k$; $q_k$ is sensed by the controllers | mL/s |
| $q^c_S$ | `q_c` | anastomotic flow rest → MCA territory of side $S$ | mL/s |
| $q_{ICA,S}$, $q_{pv}$, $q_{vs}$ | `q_ICA`, `q_pv`, `q_vs` | ICA inflow; capillary → venous; venous → sinus | mL/s |
| $F_{23}$, $F_{out}$ | `F23`, `F_out` | CSF flow from the skull into the spinal canal; resorption into the sinus | mL/s |
| $F_{12}$, $F_{34}$, $F_{45}$ | `F12`; `F34`, `F45` | other CSF flows along the chain. Used inside `_flows()` and `rhs()`, not among the outputs of `observe()` | mL/s |
| $q_f$ | `q_f` | CSF production: flow of new CSF into the ventricles (0.00637 at rest = 550 mL/day) | mL/s |
| CBF | `CBF` | total flow $\sum_k q_k$ | mL/s |
| $V_{blood}$ | `Vblood`; at rest `Vblood0` | stressed CBV $= \sum_k V_k + V_v$; its arterial part is `Va_total` | mL |
| – | `Vcranial` | $V_{blood} + V_1 + V_2$, constant because the skull is rigid (checked in every run) | mL |
| $\Delta V_{spinal}$, $\Delta V_{CSF}$ | `dVspinal`, `dVcsf` | change of the spinal and of the whole CSF volume. The absolute spinal volume is not modelled | mL |
| – | `csf_net_in` | $\int (q_f + \sum I - F_{out})\,dt$; must equal $\Delta V_{CSF}$ (checked in every run; $\sum I$ is `I_total`) | mL |
| CBV % | `CBV_pct` | change of $V_{blood}$ in % of a total CBV at rest (placeholder 56 mL) | % |
| $v_{MCA}$, $r_{MCA}$ | `v_MCA`, `r_MCA` | flow velocity in the MCA (as a transcranial Doppler would see it) and its radius | cm/s, cm |
| – | `res` | largest residual of the five algebraic equations | mL/s |
| **Variable elements** | | | |
| $C_k(x_k)$ | `C` | arteriolar compliance, sigmoid of $x_k = x_{CO_2,k} - x_{aut,k}$ | mL/mmHg |
| $R_k$ | `R` | arteriolar resistance $R_{n,k}(V_{n,k}/V_k)^2$ | mmHg·s/mL |
| $P_v - P_2$ | `wv` | venous transmural pressure, grows exponentially with $V_v$ | mmHg |
| $C_{3C}, C_{4T}, C_{5L}$ | `wall_compliance(...)` | spinal wall compliances, fall with the transmural pressure | mL/mmHg |
| $R_{vs1}$ | `R_vs1` | resistance of the collapsible outlet (Starling resistor), which drains to $\max(P_2, P_{vs})$; the resistance itself is constant | mmHg·s/mL |

## 3. Methods

### 3.1 Why the states are volumes and ICP is solved

Think of the skull as a **rigid box that is completely full** of brain (constant volume), blood and CSF, all incompressible.
If 1 mL more blood is in the box, 1 mL of CSF must leave it at the same moment. The only ways out are:

- CSF moves down into the **spinal canal**, whose walls give way;
- CSF is **resorbed** into the dural sinus;
- **venous blood** leaves the skull.

So the volumes are the natural states: each has a conservation law $\dot V = \text{inflow} - \text{outflow}$. ICP is different:
the box cannot store anything, so at every instant

$$\underbrace{q_{ICA,L} + q_{ICA,R}}_{\text{blood in}} - \underbrace{q_{vs}}_{\text{blood out}} + q_f + I_1 + I_2 - F_{23} - F_{out} = 0 \qquad \text{(S)}$$

(Monro–Kellie in rate form; $q_f$ is the CSF production, $F_{23}$ the CSF flow into the spinal canal, $F_{out}$ the resorption, $I_1$ and
$I_2$ infusions into the two cranial CSF compartments). ICP is the pressure at which this holds. It is not integrated in time but **solved** at every
step, together with four other pressures (Section 3.5).

This is the main difference from the two source models *(inference from their equations)*:
- Ursino lumps all craniospinal storage into one intracranial compliance $C_{ic}$, which makes ICP a state. Here the same
  storage sits in the spinal walls, scaled to his value at rest (Section 3.6).
- Vaněk has no blood compartments, only walls to blood at a prescribed pressure.

### 3.2 Pressures from volumes (wall laws)

All blood walls face the cranial SAS ($\varphi_a = \varphi_v = 1$ in the code, Section 3.7), so the outside pressure of every
blood compartment is $P_2$.

Arterial compartments (Ursino Eq. 13 integrated, Eq. 24–26), `NewModel._wall()`:

$$P_k = P_2 + \frac{V_k}{C_k(x_k)}, \qquad x_k = x_{CO_2,k} - x_{aut,k} \qquad (1)$$

$$C_k(x) = C_{n,k} \frac{(1-\text{sat}) + (1+\text{sat}) e^{x/k_C}}{1+e^{x/k_C}}, \qquad k_C = \tfrac12 C_{n,k} \cdot \text{sat} \qquad (2)$$

with $\text{sat} = \text{sat}_1 = 7$ for $x < 0$ (constriction) and $\text{sat} = \text{sat}_2 = 0.4$ for $x > 0$ (dilation), and the bound $C_k \ge 0.05 C_{n,k}$ (Ursino's $\text{sat}_1 = 7$ would allow a negative compliance; the bound was never
active in any scenario). One number, the compliance, sets both how much blood the compartment holds and how easily blood flows
through it:

$$R_k = R_{n,k}\left(\frac{V_{n,k}}{V_k}\right)^{2} \qquad (3)$$

(Ursino's $R = k_R C_n^2/V^2$ written around the resting state). A fuller vessel is a wider vessel and has much less resistance.

Venous compartment (Ursino Eq. 11–12 integrated: $C_v = 1/(k_{ven} u)$ gives an exponential law):

$$P_v = P_2 + P_{v1} + u_n e^{ k_{ven}(V_v - V_{vn})}, \qquad u_n = P_{v,n} - P_{2,n} - P_{v1} = 7.075\ \text{mmHg} \qquad (4)$$

The vein stiffens as it fills.

Spinal walls (Vaněk Eq. 5.2.2, with the exponents of Štěpáník's MATLAB code), e.g. cervical:

$$C_{3C} = C^0_{3C} e^{-r \lvert P_3 - P_C\rvert^{a}}, \qquad a = r = 0.6 \qquad (5)$$

### 3.3 Flows

Half of $R_k$ lies on each side of the compartment, as in Ursino's districts (`NewModel._flows()`):

$$q^{in}_{mS} = \frac{P_{N,S} - P_{mS}}{R_{MCA,S} + R_{mS}/2}, \qquad q^{in}_{rS} = \frac{P_{N,S} - P_{rS}}{R_{rest} + R_{rS}/2}, \qquad q_k = \frac{P_k - P_c}{R_k/2} \qquad (6)$$

$$q^{c}_{S} = \frac{P_{rS} - P_{mS}}{R_c}, \qquad q_{ICA,S} = \frac{P_a - P_{N,S}}{R_{ICA,S}} \qquad (7)$$

Venous inflow, and outflow through the collapsible terminal veins (Ursino Eq. 10; it collapses when ICP exceeds the sinus
pressure, and then the outflow depends on $P_v - P_2$, not on $P_{vs}$):

$$q_{pv} = \frac{P_c - P_v}{R_{pv}}, \qquad q_{vs} = \frac{P_v - \max(P_2, P_{vs})}{R_{vs1}} \qquad (8)$$

CSF (Vaněk Eq. 5.2.6; resorption is linear above the sinus pressure):

$$F_{12} = \frac{P_1-P_2}{R_{12}},\quad F_{23} = \frac{P_2-P_3}{R_{23}},\quad F_{34} = \frac{P_3-P_4}{R_{34}},\quad F_{45} = \frac{P_4-P_5}{R_{45}},\quad F_{out} = \alpha \max(P_2 - P_{vs}, 0) \qquad (9)$$

### 3.4 Differential equations (`NewModel.rhs()`)

Blood volumes (mass conservation):

$$\dot V_{mS} = q^{in}_{mS} - q_{mS} + q^{c}_{S},\qquad \dot V_{rS} = q^{in}_{rS} - q_{rS} - q^{c}_{S},\qquad \dot V_v = q_{pv} - q_{vs} \qquad (10)$$

Cranial CSF volumes (Vaněk Eq. 5.2.5; CSF is produced into the ventricles by filtration from the capillaries, adapted from Ursino &
Giannessi 2010, Eq. 2, explained in Section 4.10; the option of constant production has $q_f = S_1$):

$$q_f = \max\!\Big(0,\ \frac{P_c - P_1}{R_f}\Big),\qquad \dot V_1 = q_f - F_{12} + I_1,\qquad \dot V_2 = F_{12} - F_{23} - F_{out} + I_2 \qquad (11)$$

Spinal CSF (Vaněk Eq. 5.2.7; the epidural pressures are inputs):

$$C_{3C}(\dot P_3 - \dot P_C) = F_{23} - F_{34} + I_3,\qquad C_{4T}(\dot P_4 - \dot P_T) = F_{34} - F_{45} + I_4,\qquad C_{5L}(\dot P_5 - \dot P_L) = F_{45} + I_5 \qquad (12)$$

Control (Ursino Eq. 21–23), for each compartment $k$:

$$\tau_{aut} \dot x_{aut,k} = -x_{aut,k} + G_{aut} \frac{q_k - q_{n,k}}{q_{n,k}} \qquad (13)$$

$$\tau_{CO_2} \dot x_{CO_2,k} = -x_{CO_2,k} + G_{CO_2} A_k \log_{10}\frac{P_{aCO_2}}{P_{aCO_2,n}},\qquad A_k = \frac{1}{1+\exp\big[-k_{CO_2}\big(\tfrac{q_k-q_{n,k}}{q_{n,k}} - b_{CO_2}\big)\big]} \qquad (14)$$

Autoregulation constricts when the flow is above normal; CO2 dilates; $A_k$ switches the CO2 response off when the flow falls
below about half of normal (ischemia). In hypercapnia the two pull against each other.

### 3.5 Algebraic equations and how one time step is computed

Five unknowns, $z = (P_1, P_2, P_c, P_{N,L}, P_{N,R})$, and five equations (`NewModel.solve_algebraic()`):

$$\frac{P_a - P_{N,S}}{R_{ICA,S}} + \frac{P_{N,Z} - P_{N,S}}{R_{com}} = q^{in}_{mS} + q^{in}_{rS} \quad (S = L, R;\ Z = \text{other side}) \qquad (15)$$

$$\sum_k q_k = q_{pv} \qquad \text{(capillary node)} \qquad (16)$$

$$\dot V_1 = 0, \qquad \dot V_2 = -\Big(\sum_k \dot V_k + \dot V_v\Big) \qquad \text{(rigid skull, wall by wall)} \qquad (17)$$

Equation (17) says that the blood volume entering the skull pushes the same volume of CSF out of the SAS. Its sum with (10)
and (11) gives (S). Because the blood walls face the SAS only, the ventricular volume stays constant and
$P_1 = P_2 + R_{12}(q_f + I_1)$.

For given states, all five equations are **linear** in $z$, apart from three switches: whether the outlet veins are collapsed
($P_2 \ge P_{vs}$), whether resorption is active ($P_2 > P_{vs}$) and whether CSF is produced ($P_c > P_1$). So every evaluation of the right-hand side solves one
5 × 5 linear system, and solves again if the solution contradicts an assumed switch (at most 4 solves in all). In all scenario runs the switches were self-consistent.

**Fig. 2.** What happens at every evaluation of the right-hand side:

```mermaid
flowchart TD
  Y["states y (18)<br/>V_k, V_v, V_1, V_2,<br/>P_3..P_5, x_aut, x_CO2"] --> W["_wall()<br/>C_k(x), R_k,<br/>P_k − P_2, P_v − P_2"]
  W --> A["solve_algebraic()<br/>5 linear equations:<br/>2 nodes, capillary node,<br/>rigid skull"]
  A --> Z["P_1, P_2 = ICP,<br/>P_c, P_N,L, P_N,R"]
  Z --> F["_flows()<br/>all blood and<br/>CSF flows"]
  F --> R["rhs()<br/>dV/dt, dP_spinal/dt,<br/>dx/dt"]
  R --> I["Radau integrator<br/>(scipy solve_ivp)"]
  I --> Y
  I --> O["observe()<br/>ICP, CBF, CBV,<br/>v_MCA, CSF volumes"]
```

### 3.6 Resting state (`NewModel._calibrate()`)

Computed from the literature values of Section 3.7 with four conditions: $P_a$ = 100 mmHg, every compartment carries its
basal flow, no flow through the anastomoses ($P_m = P_r$), CSF production = resorption. Nothing is fitted.

| Quantity | Value | How it follows |
| ------ | ------ | ------ |
| ICP $P_2$ | 9.47 mmHg | $P_{vs} + S_1/\alpha$ (production = resorption; Ursino's basal value 9.5) |
| Ventricular pressure $P_1$ | 10.49 mmHg | $P_2 + R_{12} S_1$ |
| Venous pressure $P_v$ | 14.05 mmHg | $P_2 + q_n R_{vs1}$ (Ursino 14) |
| Capillary pressure $P_c$ | 25.05 mmHg | $P_v + q_n R_{pv}$ (Ursino 25) |
| Node pressure $P_N$ | 96.44 mmHg | $P_a - R_{ICA}(q_{n,m} + q_{n,r})$ |
| Arterial compartment pressure $P_k$ | 58.04 mmHg | from the resistances at basal flow (Ursino 58.5) |
| Basal flows $q_{n,m}$, $q_{n,r}$ | 3.75, 2.50 mL/s | territory weights 0.30, 0.20 × 12.5 mL/s |
| $R_{n,m}$, $R_{n,r}$ | 17.60, 26.40 mmHg·s/mL | pressure drop $P_N \to P_c$ at basal flow; $P_r = P_m$ |
| $R_{rest}$ | 2.16 mmHg·s/mL | closes the "rest" branch (Ursino's ACA and PCA paths in parallel: 2.42) |
| Arterial stressed volumes $V_{n,m}$, $V_{n,r}$ | 2.91, 1.94 mL (total 9.71) | $C_n \times (P_k - P_2)$ (Ursino $V_{dn}$: 10.1 mL) |
| Venous stressed volume $V_{vn}$ | 4.5 mL | Ursino "4–5 mL"; an offset only |
| Spinal compliance scale $s$ | 2.09 | storage at rest = Ursino's $1/(k_E P_2)$ = 1.37 mL/mmHg (Vaněk's raw values: 0.66) |
| MCA velocity | 60.9 cm/s | $q_{n,m}/(\pi r_{MCA,n}^2)$ |

**Key fact:** in any steady state production plus infusion equals resorption, so ICP $= P_{vs} + (q_f + I)/\alpha$ ($I$: infusion).
**Blood volume does not appear:** a change of blood volume moves ICP only temporarily, until resorption has removed or replaced the
displaced CSF. **Blood flow does appear**, through production: $q_f = S_1\,\text{CBF}/\text{CBF}_n$ (Section 4.10), so a lasting change of CBF
moves ICP for good, by $S_1/\alpha$ = 3.47 mmHg per 100 % of CBF. With constant production (the option) ICP always returns to 9.47 mmHg.

Why the spinal storage is scaled: Vaněk's own model stores volume also in its venous walls ($C_{1b}$, $C_{2b}$), which do not
exist here. Scaling his three spinal compliances by one factor gives the storage of Ursino's model at rest. It changes ICP, not
CBV (CBV results differ by less than 0.06 mL between the two). `NewModel.vanek_values()` gives the raw values.

### 3.7 Parameters

Units: pressure mmHg, volume mL, flow mL/s, resistance mmHg·s/mL, compliance mL/mmHg. Any parameter can be overridden by
keyword, e.g. `NewModel(kC_scale=3.0)`; the resting state is then recomputed.

| Parameter | Code name | Value | Category | Source |
| ------ | ------ | ------ | ------ | ------ |
| $\tau_{aut}$, $G_{aut}$ | `tau_aut`, `G_aut` | 20 s, 0.9 | known | Ursino Table 1 |
| $\tau_{CO_2}$, $G_{CO_2}$ | `tau_CO2`, `G_CO2` | 40 s, 4.0 | known | Ursino Table 1 |
| $\text{sat}_1$, $\text{sat}_2$ | `sat1`, `sat2` | 7, 0.4 | known (sat1 doubtful) | Ursino Table 1 |
| $k_{CO_2}$, $P_{aCO_2,n}$ | `k_CO2`, `PaCO2_n` | 15, 40 mmHg | known | Ursino Table 1 |
| $b_{CO_2}$ | `b_CO2` | −0.5 | known (sign: see note) | Ursino, text on p. 961; Table 1 prints +0.5 |
| $R_{pv}$, $R_{vs1}$ | `R_pv`, `R_vs1` | 0.880, 0.366 | known | Ursino Table 1 |
| $k_{ven}$, $P_{v1}$ | `k_ven`, `P_v1` | 0.155 mL⁻¹, −2.5 mmHg | known | Ursino Table 1 |
| $P_{vs}$ at rest | `Pvs_n` | 6 mmHg | known | Ursino Table 1 |
| $P_a$ at rest | `Pa_n` | 100 mmHg | known | Ursino p. 962 |
| $q_n$, $C_n$ (totals) | `q_n_total`, `C_n_total` | 12.5 mL/s, 0.200 | known | Ursino Table 1 |
| Territory weights (MCA, rest) | `w` | 0.30, 0.20 per side | known | Ursino Table 1 ($W_{MCA}$; $W_{ACA2}+W_{PCA2}$) |
| $R_{ICA}$, $R_{MCA}$ | `R_ICA`, `R_MCA` | 0.569, 1.44 | derived | Hagen–Poiseuille, $R = 8\eta l/(\pi r^4)$, with Ursino's Table 1: radius 0.205 and 0.14 cm, length 13.15 and 7.25 cm, viscosity 0.04 Poise |
| $R_c$ (MCA ↔ rest) | `R_c` | 56 | known | Ursino's $R_{c,am}$ = 105 and $R_{c,pm}$ = 120 in parallel |
| $k_E$ | `k_E` | 0.077 mL⁻¹ | known | Ursino Table 1 (storage target only) |
| $r_{MCA,n}$, $k_{MCA}$ | `r_MCA_n`, `k_MCA` | 0.14 cm, 12 | known | Ursino Table 1, Eq. 19–20 (output $v_{MCA}$ only) |
| $R_{12}$, $R_{23}$, $R_{34}$, $R_{45}$ | `R12` … `R45` | 160, 0.30, 0.40, 0.30 | known | Vaněk Tab. 6.2.1 |
| $C^0_{3C}$, $C^0_{4T}$, $C^0_{5L}$ | `C3C0`, `C4T0`, `C5L0` | 1.125, 1.5, 2.25, each × $s$ | known × derived | Vaněk Tab. 6.2.1; the attributes hold the scaled values 2.351, 3.134, 4.702 |
| $s$ | `c_sp_scale` | 2.090 | derived | storage at rest $= 1/(k_E P_{2,n})$ (Section 3.6); 1 gives Vaněk's values |
| $a$, $r$ (spinal walls) | `a_sp`, `r_sp` | 0.6, 0.6 | unknown | Štěpáník's MATLAB code only |
| $S_1$ | `S1` | 550 mL/day | known | Vaněk; CSF production at rest |
| $\alpha$ | `alpha` | 0.11 mL·min⁻¹·mmHg⁻¹ | known, estimable | Štěpáník's MATLAB code; $1/\alpha$ is the outflow resistance of a LIT |
| $V_{10}$, $V_{20}$ | `V10`, `V20` | 30, 90 mL | known | Štěpáník's MATLAB code |
| $P_C$, $P_T$, $P_L$ (mean) | `P_epi_n` | 2 mmHg | known | Vaněk |
| $\varphi_a$, $\varphi_v$ | `phi_a`, `phi_v` | 1, 1 | decided | share of a blood wall facing the SAS (the rest faces the ventricles); $\varphi_v$ = 0.5 makes the ventricular pressure unstable |
| $R_{com}$ | `R_com` | 15 | unknown | start value: Ursino's ACoA (14.9); matters only for an ICA occlusion |
| $V_{vn}$ | `V_vn` | 4.5 mL | unknown | Ursino "4–5 mL"; shifts $V_v$ by a constant |
| $C_{min}$ | `C_min_frac` | 0.05 $C_n$ | unknown | bound against a negative compliance |
| – | `Pc_target` | 25 mmHg | not used | Ursino's basal capillary pressure (p. 962), kept only for comparison with $P_c$ = 25.05 |
| Total CBV at rest | `CBV_total_n` | 56 mL | placeholder | 4 mL/100 g × 1400 g, not from the project sources; sets the % output only |
| $s_C$ | `kC_scale` | 1 | option | off by default (Section 4.9) |
| CSF production | `csf_production` | `"ursino"` | decided, provisional | `"ursino"`: filtration-driven, $q_f = \max(0, (P_c - P_1)/R_f)$, adapted from Ursino & Giannessi (2010, Eq. 2); option `"constant"`: $q_f = S_1$ (Section 4.10) |
| $R_f$ | `R_f` (not with `"constant"`) | 2286.7 mmHg·s/mL | derived | $(P_{c,n} - P_{1,n})/S_1$: production $S_1$ at rest (Ursino's Table 1 value 2380 would give 528 mL/day) |

Note on $b_{CO_2}$: Ursino & Giannessi print $b_{CO_2}$ = +0.5 (Table 1) and place it outside the bracket of their Eq. 23, which would give $A$ = 0.62
at rest. Their text (p. 961) says that $A$ stays close to 1 while the flow is above about half of normal. Eq. (14) with $b_{CO_2}$ = −0.5 follows the text,
here and in `ursino_2010.py`. The literal reading changes no scenario result.

### 3.8 Scenarios, solver and checks

| Scenario | Protocol (all start from the resting state) |
| ------ | ------ |
| Rest | constant inputs, 600 s |
| CO2 challenge | $P_{aCO_2}$ 40 → 60 mmHg (10 s ramp) at 120 s, held 600 s, back to 40; run to 3600 s |
| 5 % CO2 | as above with 47.5 mmHg (an assumed value for 5 % CO2 inhalation, not from the model sources); run to 1920 s |
| LIT | 1.5 mL/min into compartment 5 from 120 s for 10 min; run to 3120 s. Plateau check: constant infusion for 5000 s |
| MCA occlusion (stroke) | $R_{MCA,L}$ × 1000 (5 s ramp) at 120 s for 30 min, then reopened; run to 3120 s |
| ICA occlusion | $R_{ICA,L}$ × 1000, same timing |
| Pulsatile | $P_a = 100 + 10\sin(2\pi\cdot 1.2 t)$ for 30 s |
| Repeated 5 % CO2, end-tidal-shaped (opt-in, `--etco2`) | 3 × 180 s of 5 % CO2 from 120 s with 90 s of air between them (an upper bound; the exact value is not known yet), 1200 s of air after; run to 2040 s. Input: the inhaled-gas schedule through a first-order lag, $\tau$ = 20 s, plateau 47.5 mmHg (**placeholder shape**, Section 4.2.1); compared with the same schedule with 10 s ramps; sweeps $\tau$ = 5, 20, 40 s and air 30, 60, 90 s |
| Repeated 5 % CO2, measured population values (opt-in, `--etco2-preset`) | 5 × 180 s of 5 % CO2 from 120 s with 180 s of air between them, 1200 s of air after; run to 2940 s; two sets of measured values and, for comparison, the placeholder values on both schedules (Section 4.2.2) |

Solver: `scipy.integrate.solve_ivp`, Radau, rtol $10^{-7}$, atol $10^{-9}$, maximum step 5 s in the scenarios. Exceptions: rest (no
maximum), the infusion plateau (20 s), the runs behind the $s_C$ table and the $P_a$ 100 → 80 comparison (2 s); pulsatile runs: rtol $10^{-6}$, atol $10^{-8}$,
maximum step 0.02 s (sine) and 0.01 s (recorded waveform); LIT fit: rtol $10^{-6}$, atol $10^{-8}$, 10 s.

The bounds of the scenario checks were written down before each scenario was coded; those of the later cross-checks X3,
X4 and X2c after exploratory runs, so they are regression bounds around a known agreement. Every run is checked for:
- the rigid skull ($\lvert\Delta(\sum V_k + V_v + V_1 + V_2)\rvert$ below $10^{-3}$ mL);
- the algebraic residual (below $10^{-8}$ mL/s);
- the CSF bookkeeping (volume change = production + infusion − resorption, within 0.05 mL);
- left–right symmetry where the inputs are symmetric.

The default run has **77 pass/fail checks, all pass, plus 5 informational rows** (Appendix A). The opt-in run
`python run.py new --etco2` has its own **51 pass/fail checks, all pass, plus 4 informational rows** (Section 4.2.1); `--etco2-preset all`
has 45 (Section 4.2.2) and `--etco2-capno synthetic` 53 plus 1 informational row (Section 4.2.3), all pass.

## 4. Results

### 4.1 Overview

Stressed CBV = $\sum_k V_k + V_v$; changes are from rest to the end of the intervention (`python run.py new`).

| Scenario | CBF | Stressed CBV | of which arterial / venous | ICP [mmHg] (rest 9.47) |
| ------ | ------ | ------ | ------ | ------ |
| 5 % CO2 (47.5 mmHg, 10 min) | +31.6 % | **+3.54 mL** | +2.34 / +1.20 | peak 12.35, end 11.27 |
| CO2 60 mmHg (10 min) | +51.0 % | +5.78 mL | +3.94 / +1.84 | peak 14.66, end 12.48 |
| LIT 1.5 mL/min (10 min) | −1.9 % | **+0.88 mL** | +0.96 / −0.08 | 22.26 at the end of infusion (plateau 23.04) |
| Left MCA occlusion (30 min) | −26.4 % | **−2.49 mL** | −1.28 / −1.21 | dips to 7.40, 8.46 after 30 min, 12.54 on reopening |
| Left ICA occlusion (30 min), not validated | −29.9 % | −2.29 mL | −0.90 / −1.39 | dips to 7.40, 8.37 after 30 min |

All scenarios are reversible: after the intervention, flows, volumes and ICP return to rest within the checked bounds.

### 4.2 CO2 challenge

![5 % CO2](outputs/new/new_model_co2_5pct.png)

**Fig. 3.** 5 % CO2 ($P_{aCO_2}$ 47.5 mmHg for 10 min, shaded). Same panel layout in Figs. 3–5.

What happens, step by step:
1. CO2 rises → $x_{CO_2}$ rises → the arterioles get more compliant (dilate).
2. More compliant means more volume **and** less resistance (Eq. 3) → flow rises (+31.6 %); autoregulation partly pulls back.
3. Higher flow → higher venous pressure → the veins fill (+1.2 mL).
4. More blood in the skull (+3.5 mL) → the same volume of CSF is pushed into the spinal canal → ICP peaks (12.35 mmHg).
5. Over minutes resorption removes the displaced CSF → ICP drifts down (11.27 mmHg after 10 min). It does not return to 9.47 mmHg while
   CO2 stays high: the raised flow also produces more CSF (+32 %), and ICP settles at 10.58 mmHg (Section 4.10).
6. CO2 off → the vessels shrink → the resorbed CSF is now missing → ICP dips below rest (8.66), then refills at the production rate.

Above about 55 mmHg the arterioles are fully dilated ($\text{sat}_2$ = 0.4) and the response saturates: at 60 mmHg CBF rises by
+51.0 %, set by the dilation limit rather than by CO2. Arterioles that cannot dilate further also cannot make up for a higher ICP, so there
the kind of CSF production matters for the flow (+54.8 % with constant production, where ICP is 11.53 instead of 12.48 mmHg).

#### 4.2.1 Repeated 5 % CO2 with an end-tidal-shaped input (opt-in: `python run.py new --etco2`)

In a hypercapnia test in the MRI scanner, 5 % CO2 is inhaled three times for 3 min, and only the **end-tidal** CO2 is recorded,
not the arterial value. The input of this scenario therefore follows an end-tidal-shaped curve instead of a switch: the inhaled-gas
schedule $u(t)$ (a square wave, 40 or 47.5 mmHg) through a first-order lag, in closed form on each segment between switch times $t_s$,

$$P_{aCO_2}(t) = u + \big(P_{aCO_2}(t_s) - u\big)\,e^{-(t - t_s)/\tau},\qquad \tau = 20\ \text{s on the rise and on the decay}.$$

**The shape, $\tau$ and the plateau are placeholders** (from no source). Measured values can be used instead: population values with
`--etco2-preset` (Section 4.2.2), one person's recording with `--etco2-capno` (Section 4.2.3) or any other curve with `--etco2-csv`. End-tidal CO2 is taken as arterial CO2 (an assumption). Air between inhalations: 90 s, an upper
bound; the exact value is not known yet.

![end-tidal CO2](outputs/new/new_model_etco2.png)

**Fig. 3b.** Three 3-min inhalations of 5 % CO2 (shaded). Solid: end-tidal-shaped input (placeholder); dashed: the same schedule
with 10 s ramps, as in Fig. 3. $t_{50}$ and $t_{90}$ of cycle 1 are marked. Bottom panel: volume changes from rest in the shaped
run (arterial, venous, cranial CSF, spinal CSF, and the net CSF that entered the system: production − resorption, cumulative).

![cycle 1 close-up](outputs/new/new_model_etco2_cycle1.png)

**Fig. 3c.** Close-up of cycle 1, time from the start of the inhalation: the 10 s ramps and end-tidal curves with
$\tau$ = 5, 20 and 40 s (all placeholders). Dots: $t_{90}$ of each curve; dotted line: 60 s after the start. The 10 s ramps and
$\tau$ = 5 s give almost the same CBF and CBV; a slower input shifts the rise to the right, and no curve reaches 90 % before 60 s.
Bottom panel: volume changes of the $\tau$ = 20 s run, as in Fig. 3b.

CBF in cycle 1 (times after the start of the inhalation; "rest" = 1 s before the first inhalation):

| Input | $t_{50}$ | $t_{90}$ | Share of the rise at 60 s | CBF 1 s before inhalation 2 (% of the cycle-1 rise) |
| ------ | ------ | ------ | ------ | ------ |
| 10 s ramps | 9.9 s | 68.6 s | 87.5 % | 6.5 % |
| end-tidal, $\tau$ = 5 s | 10.6 s | 68.7 s | 87.5 % | 6.5 % |
| end-tidal, $\tau$ = 20 s (default) | 27.1 s | 88.5 s | 78.7 % | 11.6 % |
| end-tidal, $\tau$ = 40 s | 42.7 s | 115.7 s | 64.2 % | 25.0 % |

What this shows:
1. **Why the onset was switch-like.** The control loop has a high gain, so $x_{aut}$ tracks $x_{CO_2}$ and Eq. 13 gives
   $\Delta q/q_n \approx (x_{CO_2} + \tau_{aut}\dot x_{CO_2})/G_{aut}$. For a step input the autoregulation term makes half of the
   response ($\tau_{aut}/\tau_{CO_2}$) appear at once; the rest follows with $\tau_{CO_2}$ = 40 s. With an end-tidal curve of
   $\tau = \tau_{aut}$ = 20 s the two cancel, and CBF becomes a plain 40 s lag of the inhaled-gas schedule, with no jump.
2. **The smooth input makes the model slower, not faster.** 90 % of the CBF rise takes 69 s with ramps and 88 s with the placeholder
   curve; no input shape gets below $\tau_{CO_2}\ln 5$ ≈ 64 s. If the measured vascular response peaks within about a minute, the
   model is too slow, and the cause is $\tau_{CO_2}$ (Ursino's value), not the input (Section 5).
3. **The cycles overlap.** After 90 s of air, CBF is still 12 % of the cycle-1 rise above rest (CBV 11 %); with 30 s of air it is
   52 %. Measured from their own start, cycles 2 and 3 have the same time course as cycle 1.
4. **No maximum within 3 min.** CBF, CBV and `v_MCA` are still rising when the inhalation ends. ICP peaks inside each cycle
   (12.33 mmHg in cycle 1), dips below rest after the last one (8.80 mmHg) and is still 0.18 mmHg below rest 20 min later.
5. **Where the volume goes** (bottom panel of Fig. 3b; printed by `--etco2`). The skull is rigid and the brain volume constant, so
   every mL of extra blood pushes one mL of CSF out of the skull: at the end of the last inhalation blood is +3.53 mL (arterial
   +2.34, venous +1.19) and cranial CSF −3.53 mL. The CSF goes to the spinal canal (+2.42 mL) and, through the raised ICP, out by
   resorption; the extra production during the inhalations replaces part of that loss (net CSF in −1.11 mL). When the vessels shrink back,
   the cranial CSF returns to rest, but the lost CSF is missing: at the ICP minimum (1010 s) the whole deficit of 0.98 mL sits in the
   spinal canal, so the spinal pressure and ICP are below rest. Production refills it with the time constant storage / $\alpha$ ≈
   1.37 / 0.0018 ≈ 750 s (12.5 min): 0.24 mL are still missing at the end of the run.
6. CBV rises by 3.58 mL in cycle 1 (6.4 % of the placeholder 56 mL); `v_MCA` and CBV reach 90 % of their rise within 3 s of CBF.

#### 4.2.2 Measured values for the input (opt-in: `python run.py new --etco2-preset all`)

The placeholder values of Section 4.2.1 come from no source. End-tidal CO2 has since been measured in 12 volunteers who breathed 5 % CO2 and air in
turns (**measured by J. Šmíd, ČVUT, unpublished**). This option puts his population values into the same curve and shows what changes. The longer schedule is the one of
these measurements, not of the MRI test of Section 4.2.1. **The default stays the placeholder**; whether, and with which set of values, it is replaced is still open.

| Quantity | Symbol, unit | `placeholder` (default) | `smid_median` | `smid_lmem` |
| ------ | ------ | ------ | ------ | ------ |
| end-tidal CO2 at rest | $P_{et,0}$ [mmHg] | 40 | 41.11 | 41.11 |
| rise of the plateau above rest | $\Delta P_{et}$ [mmHg] | 7.5 | 10.79 | 9.68 |
| plateau | $P_{et,0} + \Delta P_{et}$ [mmHg] | 47.5 | 51.90 | 50.79 |
| time constant in CO2 | $\tau_{on}$ [s] | 20 | 47.2 | 60.6 |
| time constant in air | $\tau_{off}$ [s] | 20 | 33.3 | 44.3 |
| schedule, after 120 s of rest | | 3 × (180 s CO2 + 90 s air) | 5 × (180 s CO2 + 180 s air) | 5 × (180 s CO2 + 180 s air) |
| where the values come from | | no source | mean at rest; **medians** of exponential fits to 45 inhalations | mean at rest; a **linear mixed-effects model** of the same fits (ceiling 50.787 mmHg) |

The values are in `ETCO2_PRESETS` (`cbfcsf/common/signals.py`). With $t_s$ the last switch of the gas, the curve (`etco2_curve()`) is

$$P_{aCO_2}(t) = u + \big(P_{aCO_2}(t_s) - u\big)\,e^{-(t - t_s)/\tau},\qquad (u, \tau) = \begin{cases}(P_{et,0} + \Delta P_{et},\ \tau_{on}) & \text{while CO2 is inhaled}\\ (P_{et,0},\ \tau_{off}) & \text{in air}\end{cases}$$

Eq. 14 reacts to the ratio $P_{aCO_2}/P_{aCO_2,n}$, so the model is built with $P_{aCO_2,n} = P_{et,0}$ and starts at rest. After the last inhalation the model breathes air for 1200 s (my choice), long
enough to see ICP return.

| | placeholder | placeholder values on the measured schedule | `smid_median` | `smid_lmem` |
| ------ | ------ | ------ | ------ | ------ |
| input: $t_{90}$ in inhalation 1 | 46.0 s | 46.0 s | 100.1 s | 116.6 s |
| **CBF: $t_{90}$ in inhalation 1** | **88.5 s** | 88.5 s | **120.8 s** | **131.7 s** |
| CBF: rise at the end of inhalation 1 | +31.0 % | +31.0 % | +39.7 % | +35.0 % |
| CBF left at the start of inhalation 2, % of the rise | 11.6 % | 1.3 % | 3.0 % | 5.5 % |
| CBV: rise in inhalation 1 | +3.58 mL | +3.58 mL | +4.65 mL | +4.08 mL |
| **ICP: highest** (in inhalation 1; rest 9.47 mmHg) | **12.33 mmHg** | 12.33 mmHg | **13.40 mmHg** | **12.85 mmHg** |
| ICP: lowest after the last inhalation (time after its end) | 8.80 mmHg (170 s) | 8.77 mmHg (168 s) | 8.60 mmHg (202 s) | 8.73 mmHg (232 s) |
| **ICP undershoot** (rest minus lowest) | **0.67 mmHg** | 0.70 mmHg | **0.87 mmHg** | **0.74 mmHg** |

![measured values](outputs/new/new_model_etco2_presets.png)

**Fig. 3d.** Five 3-min inhalations of 5 % CO2 (shaded). Blue: medians; red: mixed model; dashed: the placeholder values on the same schedule. Measured values: J. Šmíd, ČVUT, unpublished.

![measured values, inhalation 1](outputs/new/new_model_etco2_presets_cycle1.png)

**Fig. 3e.** The first inhalation. Dots: $t_{90}$ of each curve; dotted line: 60 s after the start.

What this shows:
1. **The response becomes slower, because the input is slower.** CBF needs 121 s (medians) or 132 s (mixed model) instead of 88 s to reach 90 % of its rise. Most of this time is in the input: its own $t_{90}$ is 100 and 117 s.
   *By hand:* three time constants are enough: the input follows the gas with $\tau_{on}$, $x_{CO_2}$ follows the input with $\tau_{CO_2}$ = 40 s, and CBF goes with $x_{CO_2} + \tau_{aut}\dot x_{CO_2}$, $\tau_{aut}$ = 20 s
   (point 1 of Section 4.2.1). The share of the final rise reached at time $t$ after the start is then

   $$y(t) = 1 - \frac{\tau_{on} - \tau_{aut}}{\tau_{on} - \tau_{CO_2}}\,e^{-t/\tau_{on}} + \frac{\tau_{CO_2} - \tau_{aut}}{\tau_{on} - \tau_{CO_2}}\,e^{-t/\tau_{CO_2}},$$

   and $y(t_{90}) = 0.9\,y(180\ \text{s})$ gives 88.3, 124.3 and 134.2 s, within 3 % of the model (`t90_by_hand()`). The rest is nonlinearity (the logarithm in Eq. 14, the saturation of the arterioles), which the formula leaves out: with a 50 times smaller CO2 rise model and formula agree within 1 s.
2. **The response becomes larger, because more CO2 arrives.** After 3 min the input is 10.6 mmHg (medians) or 9.2 mmHg (mixed model) above rest instead of 7.5. More blood enters the rigid skull, and the highest ICP is 1.1 or 0.5 mmHg higher.
3. **The undershoot gets 0.1–0.2 mmHg deeper.** A higher ICP during the inhalations drives out more CSF, and this is missing afterwards (point 5 of Section 4.2.1). The longer schedule alone adds only 0.03 mmHg.
4. **3 min of air are nearly enough:** 3.0 % (medians) or 5.5 % (mixed model) of the CBF rise is left at the next inhalation, against 11.6 % with the placeholder and 90 s of air.

**How certain are the measured values?** The medians lie inside the 95 % confidence intervals of the mixed model ($\tau_{on}$ 45.5–75.7 s, plateau 49.48–52.09 mmHg), so the difference between the two sets is no larger than the
uncertainty of the values. With the two limits of $\tau_{on}$ alone, everything else as in `smid_lmem`, $t_{90}$ of CBF is 120 and 139 s. Any other values can be tried in the same way (from the main folder):

```python
from dataclasses import replace
from cbfcsf.checks.new import etco2_metrics, run_etco2
from cbfcsf.common.signals import ETCO2_PRESETS, etco2_curve
from cbfcsf.models.new_model import NewModel

for tau in (45.518, 75.714):                                             # the two limits of tau_on [s]
    p = replace(ETCO2_PRESETS["smid_lmem"], tau_on=tau)
    r = run_etco2(NewModel(PaCO2_n=p.P0), etco2_curve(p), p.t_end)
    print(tau, etco2_metrics(r["t"], r["CBF"], p.onsets, p.t_inhale)[0]["rest"]["t90"])
```

Not included: the slow drift of the resting value during the measurement, the delay after each switch of the gas, and the spread between people. The run has 45 pass/fail checks (PR0–PR7), all pass. The bounds for $t_{90}$,
the CBF rise, the highest ICP and the undershoot were predicted with a small, separately written model and written down before the code.

#### 4.2.3 A recording as the input (opt-in: `python run.py new --etco2-capno PATH`)

The model can also be driven by the recording of one person. The reader takes three things from the files: the CO2 curve, the times at which the gas was switched, and the resting value of that person.
**No recording is part of this repository**, and the figures of such runs go to `outputs/new/measured/`, which git ignores.

| Form | Files | Function (`cbfcsf/common/signals.py`) |
| ------ | ------ | ------ |
| raw export | `.xlsx` with the columns `Time`, `EtCO2(mmHg)`, `Pulse(bmp)`, and a list of events `capno-events.csv` (`Event,Time`; events `start`, `CO2`, `air`) in the same folder or given with `--etco2-events` | `read_capno_xlsx()` |
| one file per phase | `NAME_baseline.csv`, `NAME_co2-0.csv`, `NAME_air-0.csv`, `NAME_co2-1.csv`, … with the header `time,etco2_mmhg,respiration_rate`; PATH is the common beginning `…/NAME` | `read_capno_phases()` |

Rules:
- **Unit:** mmHg only. An export in % is refused, because the factor between the two differs from day to day and is not in the file.
- **Missing samples:** 0 (a dropout), an empty cell, or a value outside 15–65 mmHg. They are left out; the curve between the valid samples is a monotone cubic interpolation (PCHIP).
- **Gaps** between valid samples: up to 30 s bridged; longer ones bridged too, but the inhalation is marked and its $t_{50}$, $t_{90}$ must not be used; more than 120 s ends the recording.
- **Switches of the gas:** from the list of events. Each must fall on the start of a short loss of the pulse signal (the pulse oximeter is taken off the finger at the switch), within one sampling period; otherwise the program stops, because
  the list belongs to another recording.
- **Rest:** $P_{et,0} = \frac{1}{N}\sum_{i=1}^{N} P_{et,i}$ over the $N$ valid samples of the baseline (at most the first 120 s of a raw export); the model is built with $P_{aCO_2,n} = P_{et,0}$. All rises are counted from this resting state.
- **Not done:** smoothing, removal of outliers inside 15–65 mmHg, use of the respiratory rate.

`--etco2-capno synthetic` checks the reader on made-up files with planted faults: 53 pass/fail checks (RD1–RD10), all pass, and 1 informational row, which lies outside its bound (CBF 2.2 %, bound 2 %). The reason shows that **the resting value is the sensitive number:** if a person's CO2 at rest
were perfectly constant, every sample would be rounded the same way by the display (steps of 0.73 mmHg). In the made-up recording $P_{et,0}$ is therefore 0.23 mmHg too low and CBF up to 2.2 % of its resting value off; with the true resting value it is 1.2 %. A resting value
that varies averages the steps out.

### 4.3 Lumbar infusion test

![LIT](outputs/new/new_model_lit.png)

**Fig. 4.** Lumbar infusion test, 1.5 mL/min into compartment 5 for 10 min (shaded).

1. The infused CSF fills the spinal canal (+8.2 mL at the end of the infusion) and raises ICP toward the plateau where
   resorption equals production + infusion: $P_{vs} + (q_f + I)/\alpha$ = 23.04 mmHg (reached in the 5000 s run). Production falls slightly
   with CBF; with constant production the plateau would be 23.11 mmHg.
2. Higher ICP lowers the perfusion pressure → flow would fall → autoregulation dilates the arterioles → flow is almost kept (−1.9 %).
3. Dilated arterioles hold **more** blood (+0.96 mL).
4. The veins hardly change (−0.08 mL): with the collapsed outlet, the venous transmural pressure is $P_v - P_2 = q_{vs} R_{vs1}$
   (Eq. 8), which depends on the flow, not on ICP.
5. Result: CBV **rises** slightly (+0.88 mL).

A fall of CBV during an infusion test is often expected, because a higher ICP should squeeze the veins. In this model the
veins follow the flow, not ICP (point 4), and autoregulation dilates mainly the arterioles, so CBV rises. An earlier option that
added a venous squeeze to reverse the sign had no source and was removed (25 Nov 2026).

### 4.4 MCA occlusion (stroke)

![Stroke](outputs/new/new_model_stroke.png)

**Fig. 5.** Left MCA occluded for 30 min (shaded), then reopened.

1. The territory loses its feeding artery → its pressure falls from 58 to about 30 mmHg → it empties passively (−37.4 % volume)
   although its arterioles are fully dilated ($x$ rises to 0.79).
2. It keeps 12.2 % of its flow, which arrives through the anastomosis $R_c$ from the "rest" compartment of the same side.
3. Total flow −26.4 % → the veins fill less (−1.21 mL).
4. Less blood in the skull (−2.49 mL) → CSF is drawn in from the spinal canal → ICP dips (7.4 mmHg), then recovers as CSF is produced.
   It recovers only to 8.46 mmHg: with less flow, less CSF is produced (−26 %), so ICP stays about 1 mmHg below rest.
5. On reopening the territory is still fully dilated → flow overshoots → a short ICP spike (12.5 mmHg).

The right side is unaffected (flows within 0.1 %); brain tissue is not damaged in this model, so everything returns to rest.

### 4.5 ICA occlusion (not validated)

The lumped circle has two inlets, each carrying 50 % of the flow. The real circle has three: each ICA carries 38 % (MCA 30 % +
ACA 8 %) and the basilar artery 24 % (the posterior cerebral arteries). So $R_{ICA}$ here stands for "ICA plus half of the
basilar". Closing it also cuts the posterior supply of that side. This does not affect an MCA occlusion, because that
blockage is downstream of the node.

| Left ICA occluded 30 min | New model | Ursino code |
| ------ | ------ | ------ |
| MCA$_L$ flow | −59.8 % | −55.6 % |
| rest$_L$ flow | −59.8 % | −10.7 % (his ACA$_L$ −26.5 %, PCA$_L$ −0.2 %) |
| Total CBF | −29.9 % | −18.9 % |
| Arterial stressed volume | −0.90 mL | −0.32 mL |

No value of $R_{com}$ repairs the distribution. A third (basilar) inlet would; it is proposed, not implemented.

### 4.6 Comparison with the source models

Each source model can run some of the scenarios. The new model was compared with their Python implementations in this repository (`cbfcsf/crosscheck.py`):

| Scenario | Quantity | New model | Source model code | Check |
| ------ | ------ | ------ | ------ | ------ |
| CO2 60 mmHg | MCA flow rise | +51.0 % | Ursino: +52.3 % | ratio 0.5…1.5, pass |
| 5 % CO2 | total CBF | +31.6 % | Ursino: +31.9 % | ±3 points, pass |
| | arterial stressed volume | +2.34 mL | Ursino: +2.34 mL | ratio 0.85…1.15, pass |
| $P_a$ 100 → 80 mmHg (autoregulation) | total CBF | −10.6 % | Ursino: −10.7 % | ±3 points, pass |
| | arterial stressed volume | +0.99 mL | Ursino: +0.97 mL | ratio 0.85…1.15, pass |
| Left MCA occlusion | residual flow in the territory | 12.2 % | Ursino: 12.3 % | ratio 0.5…2, pass |
| | stressed volume of the territory | −37.4 % | Ursino: −37.5 % | ±15 points, pass |
| | total CBF | −26.4 % | Ursino: −26.3 % | ±10 points, pass |
| LIT ($P_b$ = 10 mmHg in Vaněk's code) | plateau ICP | 23.04 mmHg | Vaněk: 23.64 mmHg | difference 0.60 (allowed 0.43–0.63), pass |
| | ICP rise after 5 min | 7.14 mmHg | Vaněk: 7.86 mmHg | ratio 0.75…1.25, pass |
| | ICP rise after 10 min | 12.79 mmHg | Vaněk: 13.10 mmHg | ratio 0.5…1.5, pass |

How to read it:
- **Ursino.** Merging six districts into four and the Circle of Willis into five resistances lost nothing for CO2,
  autoregulation and MCA occlusion. Part of the agreement is built in: walls, control and the form of CSF production all come from his model.
- **Vaněk.** The agreement is weaker than it looks. The plateaus differ by the two resorption thresholds (6.53 vs 6 mmHg)
  and by 0.07 mmHg, because production here falls slightly with CBF, while Vaněk's is constant.
  At 10 min both curves are already close to the same analytic plateau, so that comparison can hardly fail. At 5 min they
  differ by 9 %, and this depends on the venous pressure $P_b$ chosen for Vaněk's code: with $P_b$ = 12 mmHg his code gives
  6.14 mmHg. *(inference)* Vaněk's storage depends on $P_b$ through his venous walls, which this model does not have.

### 4.7 Pulsatile input

| Arterial input | ICP pulse (peak-to-peak) | Stressed CBV pulse |
| ------ | ------ | ------ |
| $P_a = 100 + 10\sin(2\pi\cdot 1.2 t)$ | 3.15 mmHg | 0.82 mL |
| Arterial waveform of Štěpáník's input data file (mean 90 mmHg, pulse 48 mmHg) | 6.36 mmHg (the file's ICP: 3.62) | 1.62 mL |

The equations accept a pulsatile input as they are. With a realistic arterial pulse, though, the ICP pulse is about 1.8× too
large. *(inference)* Almost the whole arterial pulse volume is pushed into the spinal canal: the venous outflow barely
pulsates, because with the collapsible-vein law it depends only on the venous transmural pressure, so the veins cannot carry
the pulse out of the skull. No single parameter fixes it. This concerns the within-beat behaviour only; the slow scenarios are
not affected. The data-file comparison is part of `python run.py new --calibrate` and needs the data file, which is not in
the public repository.

### 4.8 What the answers depend on

Normalised sensitivity $S = (\Delta\text{out}/\text{out}) / (\Delta p/p)$ of the stressed-CBV answer, each parameter changed
by ±20 % with the model recalibrated to its own rest (`python run.py new --params`). $\lvert S\rvert \approx 1$: proportional;
$S \approx 0$: no effect.

| Parameter | $S$ CO2 (5 %) | $S$ LIT | $S$ stroke |
| ------ | ------ | ------ | ------ |
| $G_{CO_2}$ | **0.99** | 0.00 | 0.00 |
| $G_{aut}$ | **−0.97** | 0.27 | 0.00 |
| $C_n$ (arteriolar compliance) | 0.63 | **0.90** | **0.52** |
| $k_{ven}$ (venous stiffness) | −0.36 | 0.10 | **−0.51** |
| $\alpha$ (resorption conductance) | −0.03 | **−0.98** | 0.00 |
| $k_E$ (storage target) | 0.01 | 0.46 | 0.00 |
| $R_{pv}$ | 0.23 | 0.35 | 0.06 |
| $R_{vs1}$ | 0.21 | 0.11 | 0.22 |
| $R_c$ | 0.00 | 0.00 | 0.21 |
| $\text{sat}_2$ | 0.02 | 0.17 | −0.14 |
| $S_1$ | 0.01 | 0.12 | 0.00 |
| $\text{sat}_1$, $R_{com}$, $V_{vn}$ | 0.00 | 0.00 | 0.00 |

- The CO2 answer is set by the ratio of the two gains $G_{CO_2}$ and $G_{aut}$ (opposite signs).
- The LIT answer is set by $\alpha$ and $C_n$.
- The stroke answer is set by $C_n$ and $k_{ven}$.
- The parameters without a defensible value ($\text{sat}_1$, $R_{com}$, $V_{vn}$) have no effect on the three required
  scenarios.
- $R_{com}$ matters only for an ICA occlusion, where it decides the result.

### 4.9 Options, outputs and the LIT fitting tool

**Outputs.**
- `CBV_pct`: the change of CBV in % of a total CBV at rest. The 56 mL baseline is a placeholder; 5 % CO2 gives +6.3 %. A
  real baseline needs perfusion imaging (mL per 100 g).
- `v_MCA`: MCA flow velocity (Ursino Eq. 19–20 with the transmural pressure). It is 60.9 cm/s at rest and rises by +32.1 % in
  5 % CO2.

**Sigmoid width $s_C$ (option, default 1).** It widens Ursino's $C(x)$ curve so that the CO2 response starts more slowly. The
price is weaker autoregulation: the abrupt onset and the strong autoregulation come from the same steep curve.

| $s_C$ | share of the 10-min CBF rise after 10 s | CBF rise at 60 mmHg | CBF fall at $P_a$ = 80 |
| ------ | ------ | ------ | ------ |
| 1 (Ursino, default) | 78 % | +51.0 % | −10.6 % |
| 3 | 67 % | +50.9 % | −12.4 % |
| 10 | 47 % | +45.9 % | −20.2 % |
| 30 | 32 % | +31.6 % | −30.2 % |

**LIT fitting tool** (`cbfcsf/fit_lit.py`). It takes a measured lumbar pressure curve, the infusion rate and the times when
the infusion starts and stops, and fits three numbers with their standard errors:
- the outflow resistance $R_{out} = 1/\alpha$;
- the spinal storage scale $s$;
- the resting ICP $P_0$.

![LIT fit](outputs/new/new_model_fit.png)

**Fig. 6.** Fit of a synthetic LIT (truth: $R_{out}$ = 13 mmHg·min/mL, $s$ = 2.5, $P_0$ = 11 mmHg; noise 0.3 mmHg).

| Synthetic data | $R_{out}$ | $s$ | $P_0$ [mmHg] |
| ------ | ------ | ------ | ------ |
| noiseless | 13.00 | 2.50 | 11.00 |
| noise 0.3 mmHg, seed 1 | 13.07 (SE 0.2 %) | 2.49 (SE 0.3 %) | 10.97 (SE 0.02) |
| 8 noise seeds, mean error (sd) | +0.1 % (0.3 %) | −0.1 % (0.4 %) | −0.01 (0.02) |

The data come from the model itself, so this is the best case: the standard errors measure noise, not model error. Only real
recordings can show the real uncertainty.

### 4.10 CSF production: filtration-driven (default) and constant (`python run.py new --csf-production`)

**The idea.** Pressure drives the production of CSF: fluid is filtered from the capillaries into the ventricles, and the more the capillary
pressure exceeds the ventricular pressure, the more CSF is produced. This text calls it **filtration-driven CSF production**. It is a
modelling assumption, not an established physiological law. The option `NewModel(csf_production="constant")` produces CSF at the constant
rate $S_1$ = 550 mL/day instead (as in Vaněk), whatever happens to the blood flow or to ICP. It was the default until 23 December 2026.

**The equation**, adapted from Ursino & Giannessi (2010, Eq. 2):

$$q_f = \max\!\Big(0,\ \frac{P_c - P_1}{R_f}\Big),\qquad \dot V_1 = q_f - F_{12} + I_1,\qquad R_f = \frac{P_{c,n} - P_{1,n}}{S_1}.$$

The maximum with 0 means that production stops, and never reverses, when the ventricular pressure exceeds the capillary pressure. With
constant production, $q_f = S_1$. The index $n$ marks the value at rest.

| Symbol | Meaning | Unit | At rest | Source | In the code |
| ------ | ------ | ------ | ------ | ------ | ------ |
| $q_f$ | CSF production: flow of new CSF into the ventricles | mL/s | 0.00637 (= 550 mL/day) | the equation above | `NewModel._flows()`, output `q_f` |
| $P_c$ | capillary pressure | mmHg | 25.05 | solved at every instant from the flow balance | `solve_algebraic()`; at rest `_calibrate()` |
| $P_1$ | CSF pressure in the ventricles | mmHg | 10.49 | solved at every instant from the rigid-skull condition | `solve_algebraic()`; at rest `_calibrate()` |
| $P_2$ | CSF pressure in the cranial subarachnoid space, called ICP here | mmHg | 9.47 | solved at every instant from the rigid-skull condition | `solve_algebraic()`; at rest `_calibrate()` |
| $R_f$ | resistance to CSF formation | mmHg·s/mL | 2286.7 | **calibrated** so that $q_f = S_1$ at rest (Ursino & Giannessi, Table 1: 2380, which would give 528.4 mL/day here) | `_calibrate()`, `R_f` |
| $S_1$ | CSF production at rest; with the option, at all times | mL/s | 0.00637 (= 550 mL/day) | Vaněk | `S1` |
| $V_1$ | CSF volume in the ventricles | mL | 30 | Štěpáník's MATLAB code | state `y[5]` of `rhs()`, `V10` |
| $F_{12}$ | CSF flow from the ventricles to the subarachnoid space, $(P_1 - P_2)/R_{12}$ | mL/s | 0.00637 | Eq. (9) | `F12` inside `_flows()` |
| $R_{12}$ | resistance of that path | mmHg·s/mL | 160 | Vaněk Tab. 6.2.1 | `R12` |
| $I_1$ | infusion into the ventricles | mL/s | 0 (in every scenario here) | input | `Inputs.infusion` |
| $P_{vs}$ | pressure in the dural sinuses | mmHg | 6 | Ursino & Giannessi, Table 1 | `Inputs.Pvs` |
| $R_{pv}$, $R_{vs1}$ | resistances of the veins and of their collapsed outlet | mmHg·s/mL | 0.880, 0.366 | Ursino & Giannessi, Table 1 | `R_pv`, `R_vs1` |
| CBF | total cerebral blood flow | mL/s | 12.5 | Ursino & Giannessi | output `CBF` |

**Three differences from the paper** (all three are choices of this work):
- $P_1$ is used instead of the intracranial pressure, because this model has separate ventricles and the new CSF enters there;
- $R_f$ is calibrated, so that both kinds of production start from exactly the same resting state;
- the produced CSF is not subtracted from the capillary blood. It is 0.05 % of CBF.

**What is known and what is not.** The form of the equation comes from the paper, $R_f$ is calibrated to the resting production, and whether
human CSF production really follows this pressure difference is unknown: no measurement was used. **The choice is provisional:** it is the
default for now, and changing it back is one word in `NewModel.__init__()`, since both kinds start from the same resting state.

**What it does in this model.** One might expect that a high ICP pushes against the filtration and lowers production. Here it hardly
does, as long as autoregulation keeps the blood flow, because the capillary pressure rises together with ICP. Whenever ICP is above the
sinus pressure, it partly collapses the outlet of the veins, and blood can leave only against ICP. The venous pressure, and the
capillary pressure behind it, therefore sit on top of ICP. In a steady state (without infusion into the ventricles, $F_{12} = q_f$):

$$P_c - P_2 = (R_{vs1} + R_{pv})\,\text{CBF},\qquad P_1 - P_2 = R_{12}\,q_f.$$

Subtracting the two removes ICP. With $P_c - P_1 = R_f\,q_f$ this gives

$$q_f = \frac{R_{vs1} + R_{pv}}{R_f + R_{12}}\,\text{CBF} = S_1\,\frac{\text{CBF}}{\text{CBF}_n}\qquad\text{(steady state).}$$

Production follows the blood flow, not ICP. It rises in hypercapnia and falls in an occlusion, but hardly changes in an infusion test.
The formula holds only while the venous resistance is constant and ICP is above the sinus pressure, and the infusion test is spared only
because autoregulation keeps CBF; Section 4.12 varies one quantity at a time.

![CSF production, scenarios](outputs/new/new_model_csf_production_scenarios.png)

**Fig. 7.** ICP (top) and CSF production (bottom) with constant (solid) and filtration-driven production (dashed): 5 % CO2 held for
50 min, the infusion test, and a 30-min MCA occlusion (shaded).

| | constant (option) | filtration-driven (default) |
| ------ | ------ | ------ |
| 5 % CO2 held 50 min: production at the end | 550 mL/day | 724.5 mL/day (+31.7 %) |
| ICP at the end (rest 9.47 mmHg) | 9.50 mmHg | 10.58 mmHg |
| LIT plateau, 1.5 mL/min | 23.11 mmHg | 23.04 mmHg |
| LIT, ICP at the end of the 10-min infusion | 22.32 mmHg | 22.26 mmHg |
| 3 × 5 % CO2 (Section 4.2.1): ICP minimum after the last inhalation | 8.45 mmHg | 8.80 mmHg |
| MCA occlusion: ICP change at the end of the occlusion | −0.18 mmHg | −1.01 mmHg (production −26 %) |
| CBV changes (5 % CO2, LIT, MCA occlusion) | +3.38, +0.88, −2.46 mL | +3.48, +0.88, −2.49 mL |

1. **Sustained hypercapnia keeps ICP raised** (+1.1 mmHg), because the extra blood flow produces more CSF and resorption must
   carry it at a higher pressure. With constant production ICP returns to rest.
2. **The infusion test is almost unchanged**: production falls only with CBF (−1.9 %), so the plateau is 0.07 mmHg lower and the
   test still measures the resorption conductance $\alpha$.
3. **Repeated hypercapnia:** the extra production during the inhalations fills part of the CSF deficit, so the undershoot after
   the last inhalation is 0.67 instead of 1.03 mmHg below rest.
4. **Blood volume barely depends on the kind of production** in these scenarios (at most 0.1 mL). It matters once the arterioles are fully
   dilated and cannot make up for the higher ICP: with CO2 at 60 mmHg for 10 min, CBF rises by 51.0 instead of 54.8 % and CBV by 5.78
   instead of 6.06 mL.

![CSF production, 3 cycles](outputs/new/new_model_csf_production.png)

**Fig. 8.** Three 3-min inhalations of 5 % CO2 (end-tidal-shaped placeholder input), constant (solid) vs filtration-driven
production (dashed). Bottom panel: volume changes of both runs.

### 4.11 Limits of validity (`python run.py new --limits`)

To find where the model stops working, one input at a time is moved from rest (10-s ramp) and held for 30 min: mean arterial
pressure 20–300 mmHg, $P_{aCO_2}$ 15–100 mmHg, lumbar infusion 0–20 mL/min and sinus pressure 0–40 mmHg. Arterial pressure and
infusion are run with both kinds of CSF production (Section 4.10), $P_{aCO_2}$, sinus pressure and the whole second part with constant
production only. The values below are for constant production unless stated. A separate trial with filtration-driven production (not part of
the command) gave the same limits for $P_{aCO_2}$ (19.4 ± 0.6 mmHg) and sinus pressure (none). The range is deliberately wider than physiology. The model is not changed; every run is
checked on its 1-s output grid for three classes of events:
1. **the model breaks:** the solver fails or stalls (more than 150 000 right-hand-side evaluations; normal runs need 3 000–14 000),
   NaN, a conservation check fails (rigid skull, algebraic residual, CSF bookkeeping), a symmetric input gives an asymmetric solution,
   or a switch of the algebraic solve contradicts its own solution;
2. **an assumption is violated:** a compliance at its lower bound, a volume at its floor, a flow against its assumed direction
   (e.g. blood flowing back out of the arterial inlet), a switch flipping more than 4 times;
3. **outside physiology** (information only): CBF more than ±10 % from rest, ICP above 40 mmHg, perfusion pressure below 50 mmHg.

The boundaries between valid and failing grid values are located by bisection.

![limits](outputs/new/new_model_limits.png)

**Fig. 9.** Steady output at the end of the hold against the input. Shaded: not valid; x: the model breaks; circles: not settled
after 30 min; dotted: the analytic steady ICP.

| Input (range tested) | Valid range | What fails first | The model still runs up to |
| ------ | ------ | ------ | ------ |
| arterial pressure 20–300 mmHg | whole range | nothing (CBF −99 % at 20, +4.8 % at 300 mmHg) | whole range |
| $P_{aCO_2}$ 15–100 mmHg | ≥ 19.4 ± 0.6 mmHg | the venous-outlet and resorption switches chatter | 18.1 ± 0.6 mmHg (below: the solver stalls, in some runs after the left–right symmetry has broken) |
| infusion 0–20 mL/min | ≤ 9.7 ± 0.3 mL/min (10.3 with filtration-driven production) | arterial inflow reverses: ICP has reached the arterial node pressure (≈ 96 mmHg) | whole range |
| sinus pressure 0–40 mmHg | whole range | nothing (at ≥ 30 mmHg ICP is not settled after 30 min) | whole range |

What this shows:
1. **No upper limit of autoregulation within 300 mmHg.** CBF rises by only 4.8 % at 300 mmHg while the arteriolar compliance falls
   to 0.16 of its resting value. With Ursino's $\text{sat}_1$ = 7 the constriction never saturates; only the numerical lower bound
   $C_{min}$ = 0.05 $C_n$ would end it (estimated near 580 mmHg). Below about 80 mmHg the dilation is saturated and CBF falls steeply.
2. **The hypocapnia limit comes from the veins.** Constriction removes 6–7 mL of blood; CSF from the spinal canal takes its place and
   ICP falls to the sinus pressure. There the collapsible venous outlet and the resorption threshold, both at the sinus pressure,
   switch every second, and CBF oscillates by about ±4 %. A smooth version of these two switches would probably remove it.
3. **The infusion limit is ICP reaching the arterial pressure at the circle of Willis**: then the arteries can no longer be filled,
   CBF is zero and blood is pushed back out through the inlets. Up to that point the ICP plateau follows $P_{vs} + (S_1 + I)/\alpha$
   within 0.005 mmHg. Further up the equations can still be solved, but the result has no physiological meaning: CBF is zero and blood
   flows backwards.
4. **The compliance lower bound was never reached** in any run (smallest $C/C_n$ = 0.16), and the conservation checks never failed.

The runs give the solver a Jacobian computed with a fixed relative step (1e-6). SciPy's automatic step control shrinks the steps to
round-off level for this model, which costs up to 100 times more evaluations and made infusions above 12.8 mL/min stall in an earlier
version of this test. The model's own `simulate()` still uses SciPy's Jacobian; five normal scenarios computed both ways agree within 1e-5
(mmHg, mL/s, mL).

**Second part** (`python run.py new --limits-extra`): the epidural pressures, respiration (sinus and epidural pressures oscillating
in phase at 0.25 Hz), a left MCA occlusion combined with arterial pressure or $P_{aCO_2}$, and a grid of arterial pressure ×
$P_{aCO_2}$, with the same classes. Added criterion: a negative spinal transmural pressure (the dural sac squeezed), because Vaněk's
wall law is symmetric in the transmural pressure and does not describe a collapsed sac.

![limits, second part](outputs/new/new_model_limits_extra.png)

**Fig. 10.** Second part: ICP against the epidural pressure, the ICP oscillation against the respiratory amplitude, the collateral
flow of the occluded MCA territory against arterial pressure and $P_{aCO_2}$, and the class of every point of the arterial pressure ×
$P_{aCO_2}$ grid with its CBF change.

| Input (range tested) | Valid range (30-min exposure) | What fails first |
| ------ | ------ | ------ |
| mean epidural pressure 0–40 mmHg | ≤ 9.4 ± 0.6 mmHg in steady state (6-h runs), i.e. below the resting ICP 9.47 mmHg; within 30 min up to 14.4 | the spinal sac is squeezed (transmural pressure < 0) |
| respiration amplitude 0–20 mmHg | whole range | nothing (ICP oscillates by 1.77 × the amplitude) |
| arterial pressure 40–200 mmHg, MCA occluded | whole range | nothing (collateral flow 2 % at 40, 29 % at 200 mmHg) |
| $P_{aCO_2}$ 20–80 mmHg, MCA occluded | ≥ 23.1 ± 0.6 mmHg | the venous switches chatter, then the solver stalls |
| arterial pressure × $P_{aCO_2}$ | all except $P_{aCO_2}$ = 20 mmHg at arterial pressure ≥ 120 mmHg | the left–right symmetry breaks |

The occlusion shows a weak steal (collateral flow 12.1 % at 40 mmHg CO2, 11.4 % at ≥ 60 mmHg) and no inverse steal. CO2 has no effect
on CBF when arterial pressure is ≤ 60 mmHg (flow below half, the CO2 effect is switched off) and no hypercapnic effect at 80 mmHg
(dilation already used by autoregulation). The epidural runs are held for 6 h: near zero transmural pressure the spinal wall is at
its most compliant and the CSF relaxes over hours (after 30 min at 5 mmHg ICP was still 0.47 mmHg above its steady value).
The spinal volume output of `observe()` uses the closed-form volume of the wall law,
$V(u) = \text{sign}(u)\,\frac{C_0}{a}\,r^{-1/a}\,\Gamma(1/a)\,P(1/a,\ r|u|^a)$ ($P$: regularized incomplete gamma function),
wherever the transmural pressure comes within 0.5 mmHg of zero; the quadrature used elsewhere loses accuracy at the cusp of $|u|^a$
there (up to 0.36 mL over a run). No other scenario comes that close.

### 4.12 What CSF production depends on (`python run.py new --production-sweeps`)

With filtration-driven CSF production (the default, Section 4.10), one quantity at a time is moved from rest (10-s ramp, held for 2 h) while
everything else stays at its resting value: arterial pressure 60–140 mmHg, ICP 5–50 mmHg (set by a constant infusion or withdrawal) and four resistances (× 0.5 to × 2). Every point is run with
autoregulation working and blocked ($G_{aut}$ = 0; the vessels still distend passively): 104 runs. The dashed line is the limit of rigid
vessels, where production is proportional to the perfusion pressure $P_a - \text{ICP}$.

![production sweeps](outputs/new/new_model_production_sweeps.png)

**Fig. 11.** Steady CSF production when one quantity is changed.

| Production, % of rest | autoregulation working | autoregulation blocked |
| ------ | ------ | ------ |
| arterial pressure 60 / 80 / 120 / 140 mmHg | 40.9 / 90.4 / 101.5 / 102.5 | 22.9 / 54.1 / 158.3 / 226.0 |
| ICP 20 / 30 / 50 mmHg | 98.6 / 87.7 / 35.6 | 71.9 / 49.8 / 19.1 |
| arteriolar resistance × 0.5 / × 2 | 101.6 / 96.0 | 157.1 / 57.4 |
| venous resistance × 0.5 / × 2 | 50.0 / 199.4 | 50.2 / 187.7 |
| formation resistance $R_f$ × 0.5 / × 2 | 187.1 / 51.8 | 174.0 / 54.1 |
| outflow resistance $1/\alpha$ × 0.5 / × 2 | 100.2 / 99.6 | 104.8 / 91.8 |

In every steady state

$$q_f = \frac{P_c - P_1}{R_f} = \frac{\max(P_2, P_{vs}) - P_2 + (R_{vs1} + R_{pv})\,\text{CBF}}{R_f + R_{12}}.$$

1. **Above the sinus pressure ICP lowers production only through the blood flow.** With autoregulation working, ICP up to 25 mmHg changes production by less
   than 3 %; at about 30 mmHg the arterioles are fully dilated, and from there on production falls steeply with CBF. With autoregulation
   blocked it falls from the start (−28 % at 20 mmHg).
2. **"Production follows CBF" is not general**: the venous resistance changes production in proportion while CBF stays within 0.3 %.
3. **Below the sinus pressure** the venous outlet is open and ICP acts directly (+6.8 % at 5 mmHg with CBF +0.4 %).
4. **The outflow resistance** changes ICP but hardly production, so the infusion test still measures $\alpha$.

![production over time](outputs/new/new_model_production_sweeps_time.png)

**Fig. 12.** Production during the first hour after the change, one curve per step.

![production, correlation](outputs/new/new_model_production_correlation.png)

**Fig. 13.** Steady production of all runs against five quantities. $r^2$ = 1 for $P_c - P_1$ (without the $R_f$ points) is the production
equation itself, not a finding; the other values depend on the chosen grid.

The steady states are computed twice, by simulation and by solving the steady-state equations directly; the two agree within 0.1 % of
the resting production. The result describes the model, not physiology: whether CSF production behaves like this needs measured data.

### 4.13 Interactive exploration (`python run.py ui`)

A window for trying the model without writing code: set the conditions with sliders, press Run, keep the result as a grey reference, change one
thing, run again and compare. It is meant for the question "what does this parameter do?", where a table of results is hard to read.

![Interactive window](docs/ui_screenshot.png)

**Fig. 14.** The window with three inhalations of CO2 (shaded): filtration-driven CSF production (coloured) against constant production (grey,
dashed). Blood flow and volume are almost the same, but ICP falls less below its resting value afterwards (lowest 8.80 instead of 8.45 mmHg).

**What can be changed:** the scenario (rest, CO2 step, 3 × CO2 with the end-tidal shape, lumbar infusion test, left MCA occlusion), arterial pressure, $P_{aCO_2}$,
infusion rate, sinus pressure, duration, the gains of autoregulation and of the CO2 reaction (× 0 to × 2), and the kind of CSF production.

**Every run starts from the same calibrated resting state** (Section 3.6). A slider is a disturbance that starts at 2 min, or a changed strength of the reaction; it never creates a
person with another resting state. The gains can be changed freely for this reason: in Eq. (13) and (14) they multiply terms that are zero at rest, so the resting state does not depend on them. The two kinds of CSF production share the resting
state because $R_f$ is calibrated to it (Section 4.10). A steady point set in the window (arterial pressure, or ICP raised by an infusion) is therefore the same as in the production
sweeps (Section 4.12), where autoregulation "blocked" is the gain × 0. The four resistances of the sweeps are not in the window.

**Is it the same model?** The window calls `NewModel` unchanged. `python run.py ui --selftest` runs 43 checks without a display, all pass: the integration against `simulate()` in all
five scenarios (largest difference 5e-6 mmHg, mL/s or mL), the resting state, and the recorded results of the CO2, infusion and occlusion scenarios, of both kinds of production, and of three
points of the production sweeps. Every run is also tested with the criteria of Section 4.11, and the window says so in red when an assumption is violated or the model breaks.

**A limit found with it:** a raised autoregulation gain makes the model break at high arterial pressure. In steps of 20 mmHg (20-min runs), × 1.5 worked up to 200 mmHg, × 1.75 broke at 200 and × 2 from 180 mmHg on.
The literature value (× 1) is not affected.

How to install and use it, what each control means and eight experiments with their results: **[docs/ui_guide.md](docs/ui_guide.md)**.

## 5. Limitations and open questions

1. **CSF production is an assumption.** Whether it follows filtration, stays constant or does something else in humans is not settled by
   anything in this model. It decides where ICP settles when CBF changes for a long time: +1.1 mmHg in lasting 5 % CO2, −1.0 mmHg at the
   end of an MCA occlusion, against +0.03 and −0.18 mmHg with constant production (Section 4.10).
2. **No patient data.** All parameters are from Ursino, Vaněk and Štěpáník. The results show direction and size, not
   predictions. Next steps: real LIT recordings (for $\alpha$ and the storage, with the fitting tool), and an arterial pressure
   recording with ICP (for the pulse).
3. **Stressed volume only.** The model gives volume changes in mL. A percentage of total CBV needs a baseline from perfusion
   imaging; the 56 mL in `CBV_pct` is a placeholder.
4. **ICA occlusion not validated:** there is no basilar inlet (Section 4.5). Adding a third inlet is open.
5. **The ICP pulse is too large** (6.4 vs 3.6 mmHg with the data-file waveform), probably because the venous outflow cannot
   pulsate (Section 4.7). Likely remedies: a pulsatile venous outflow path, or large-artery compliance upstream.
6. **The CO2 response is switch-like and saturates.** It has a fast onset (78 % of the response to 60 mmHg after 10 s) and saturation above
   about 55 mmHg, both inherited from Ursino's steep sigmoid. $s_C$ trades the onset against autoregulation (Section 4.9).
   An end-tidal-shaped input removes the jump but makes the response slower: 90 % of the CBF rise takes at least about 64 s for any
   input, set by $\tau_{CO_2}$ (Section 4.2.1); with measured end-tidal values it is 121–132 s (Section 4.2.2). Whether that is too slow needs
   measured response times of the blood flow.
7. **The storage equals Ursino's only at rest.** Vaněk's wall law falls faster with pressure: at 22 mmHg (end of the LIT) the
   model has 0.27 mL/mmHg against Ursino's 0.58.
8. **Brain volume is constant:** no edema and no tissue damage, so the stroke is fully reversible.
9. **Not every volume drives the dynamics.** Only the arterial volumes do ($P = V/C$, $R \propto 1/V^2$). The venous
   resting volume $V_{vn}$ is an arbitrary offset. With the blood walls facing the SAS only, $V_1$ stays at 30 mL and $V_2$ is
   90 mL minus the change of blood volume.
10. **The sigmoid allows a negative compliance.** Ursino's $\text{sat}_1 = 7$ lets $C(x)$ go negative; it is bounded here.
    Whether 7 is a misprint in the paper is unknown. It does not affect the scenarios ($S$ = 0).

## 6. Reproducibility

Python 3.14 with the packages in `requirements.txt`. Run from the repository root (the old form `python new_model.py [flags]`
from `mat_models/` takes the same flags).

| Command | What it does | Time |
| ------ | ------ | ------ |
| `python run.py new` | default run: rest, CO2 60 mmHg, 5 % CO2, LIT, MCA and ICA occlusion, pulsatile input, cross-checks, outputs; 77 checks; figures `outputs/new/new_model_{co2,co2_5pct,lit,stroke,ica}.png` | 30 s |
| `python run.py new --rest --co2 --lit …` | only these parts of the default run (`--help` lists them) | |
| `python run.py new --calibrate` | + Vaněk's raw spinal compliances, pulse check with Štěpáník's data file (needs the local file) | 3 min |
| `python run.py new --sensitivity` | + test of $\varphi_v$ | 7 min |
| `python run.py new --params` | + parameter sensitivity (Section 4.8) | 2 min |
| `python run.py new --options` | + $s_C$ (Section 4.9) | 30 s |
| `python run.py new --fit` | + LIT fitting tool on synthetic data, figure `new_model_fit.png` (8 processes) | 7 min |
| `python run.py new --fit-csv FILE --rate 1.5 --t-on 300 --t-off 900` | fit a measured LIT (CSV with the header `time_s, pressure_mmHg`) | |
| `python run.py new --all` | default + calibrate + sensitivity + options + fit + params | 20 min |
| `python run.py new --etco2` | only (not in `--all`): repeated 5 % CO2 with the end-tidal-shaped input (placeholder shape), the 10 s ramps for comparison, sweeps of $\tau$ and of the air interval; 51 checks; volume balance table; figures (with a volume panel) `new_model_etco2.png` and `new_model_etco2_cycle1.png` (Section 4.2.1) | 30 s |
| `python run.py new --csf-production` | only (not in `--all`): constant vs filtration-driven (default) CSF production in sustained 5 % CO2, the LIT, 3 × 5 % CO2 and an MCA occlusion; 63 checks (Q0–Q8); figures `new_model_csf_production.png` and `new_model_csf_production_scenarios.png` (Section 4.10) | 1 min |
| `python run.py new --limits` | only (not in `--all`): limits of validity, one input swept at a time, every run classified, thresholds by bisection; 9 checks; figure `new_model_limits.png` (Section 4.11); 8 processes | 2 min |
| `python run.py new --limits-extra` | only (not in `--all`): second part of the limits (epidural pressure, respiration, MCA occlusion with arterial pressure or CO2, arterial pressure × CO2); 7 checks (Section 4.11); figure `new_model_limits_extra.png`; 8 processes | 4 min |
| `python run.py new --production-sweeps` | only (not in `--all`): what CSF production depends on, one quantity at a time, autoregulation working and blocked; 11 checks (W1–W7); figures `new_model_production_{sweeps,sweeps_time,correlation}.png` (Section 4.12); 8 processes | 20 s |
| `python run.py ui` | interactive window (Section 4.13, guide `docs/ui_guide.md`); saves to `outputs/ui/` (not in the repository) | 1–6 s per run |
| `python run.py ui --selftest` | 43 checks of the window without a display (U0–U6); 8 processes | 20 s |
| `python run.py ui --screenshot` | the figure `docs/ui_screenshot.png` (Fig. 14) | 9 s |
| `python run.py new --etco2-csv FILE --etco2-unit mmHg --cycles 120,390,660 --cycle-length 180` | only: the model driven by a measured end-tidal curve (CSV with the header `time_s, etco2`; unit `mmHg`, `kPa` or `percent`, never guessed; onsets in the file's own time); figure `new_model_etco2_csv.png` | |
| `python run.py new --etco2-preset all` | only: repeated 5 % CO2 with measured population values against the placeholder; 45 checks; figures `new_model_etco2_presets.png` and `new_model_etco2_presets_cycle1.png` (Section 4.2.2). `placeholder`, `smid_median` or `smid_lmem` instead of `all`: one set, with the table of every inhalation, the volume balance and the figure `new_model_etco2_NAME.png` | 25 s |
| `python run.py new --etco2-capno PATH` | only: the model driven by one recording of the capnometer (raw `.xlsx` or phase files, Section 4.2.3); figure in `outputs/new/measured/` (not in the repository) | 30 s |
| `python run.py new --etco2-capno synthetic` | only: the checks of the reader on made-up files, no data needed | 40 s |
| `python tools/explain_numbers.py` | prints the numbers needed to follow the model by hand: every symbol at rest, the walls, the algebraic system, the resting state step by step, one evaluation of `rhs()` with all intermediate values, the scenarios over time; 5 checks; writes no file. `--section 5` prints one part, `--all` adds the long studies (sweeps, limits, sensitivity, fit) | 20 s; `--all` 12 min |
| `python tests/test_regression.py` | re-runs every command and compares with the golden outputs exactly | 25–40 min |

The times are approximate, for one computer with 16 threads.

Where to find each part in the code:

| File → function | Contents |
| ------ | ------ |
| `cbfcsf/models/new_model.py` → `Inputs` | inputs as functions of time (Table 1) |
| `NewModel.__init__()` | parameters (Section 3.7) |
| `NewModel._calibrate()` | resting state (Section 3.6) |
| `NewModel._wall()` | wall laws, Eq. 1–4 |
| `NewModel._flows()` | flows, Eq. 6–9, and the residuals of Eq. 15–17 |
| `NewModel.solve_algebraic()` | the 5 × 5 solve with the three switches (Section 3.5) |
| `NewModel.rhs()` | the differential equations, Eq. 10–14 |
| `NewModel.simulate()`, `observe()` | integration; outputs (ICP, CBF, CBV, `CBV_pct`, `v_MCA`, CSF volumes) |
| `cbfcsf/checks/new.py` | the scenarios, the checks and their bounds, `main()` |
| `cbfcsf/common/signals.py` | input signals; `EtCO2Protocol`, `etco2_curve()`, `read_etco2_csv()` (Section 4.2.1); `ETCO2_PRESETS` (Section 4.2.2); `CapnoRecording`, `read_capno_xlsx()`, `read_capno_phases()` (Section 4.2.3) |
| `cbfcsf/checks/etco2_data.py` | the runs and checks with measured CO2 (Sections 4.2.2, 4.2.3) |
| `cbfcsf/common/physics.py` | wall law of the spinal canal (Eq. 5), its volume in closed form (Section 4.11), Hagen–Poiseuille resistance |
| `cbfcsf/crosscheck.py` | the runs of Ursino's and Vaněk's code used in Section 4.6 |
| `cbfcsf/fit_lit.py` | LIT fitting tool |
| `cbfcsf/ui.py` | interactive window: `run_case()` computes one run, `Window` draws the controls and panels (Section 4.13); checks in `cbfcsf/checks/ui.py` |
| `cbfcsf/plots.py` | figures |

References:
- M. Ursino, M. Giannessi. A model of cerebrovascular reactivity including the Circle of Willis and cortical anastomoses.
  Ann. Biomed. Eng. 38(3):955–974, 2010.
- P. Vaněk, dissertation (Charles University, 2015).
- Z. Štěpáník: 5-compartment CSF model (2009) and its MATLAB implementation (2011).

## Appendix A. Checks of the default run

| Group | What it checks |
| ------ | ------ |
| T1 | rest is an equilibrium: ICP, flows, volumes and control states stay put for 600 s |
| T2, T3, T7, T4 (every run) | rigid skull, algebraic residual, CSF bookkeeping, left–right symmetry |
| T5a–g | CO2 60 mmHg: CBF and volume rise within bounds, positive volumes, recovery, MCA flow rise vs Ursino's code |
| C1–C3 | 5 % CO2: graded CBF rise, no chatter, recovery |
| L1–L6 | LIT: plateau against its formula, ICP at end of infusion, CBF kept, CBV change, recovery |
| S1–S6 | MCA occlusion: residual flow, territory volume, other territories, total CBF, ICP against its steady state, recovery |
| I1 | ICA occlusion: sanity bounds and recovery |
| X1–X4, X2c | comparison with Ursino's and Vaněk's code (Section 4.6) |
| X5 (info) | ICA occlusion vs Ursino's code: recorded as outside (Section 4.5) |
| T6 (info) | pulsatile input: ICP and CBV pulse |
| O1–O4 | outputs `v_MCA` and `CBV_pct` |

The bounds and the expected behaviour were written down before each scenario was coded (X3, X4 and X2c: after exploratory
runs, as regression bounds). Further stages add their own checks: calibration (K1, K2), the $\varphi_v$ test, options
(S0–S2) and fit (F1–F4). The opt-in end-tidal run has E0–E6 (input function, CSV reader, conservation
in every run, graded and repeatable response, recovery) and E7–E8 (informational: response times). The runs with measured CO2 have PR0–PR7 (the
placeholder unchanged, the input against its formula, conservation, predictions for $t_{90}$, CBF and ICP, recovery) and RD1–RD10 (the reader on made-up files with
planted faults, and their effect on the result). The opt-in production
comparison has Q0–Q8 (resting state, sustained CO2, LIT plateau and 3 cycles against formulas and predictions, conservation in every
run, naming the default explicitly changes nothing). The limits study (`--limits`) has L0–L5 (every run classified, the resting points clean, the
autoregulation point at 80 mmHg, the infusion plateaus against their formula). The production sweeps (`--production-sweeps`) have W1–W7
(simulated against directly solved steady states, predictions, the general formula, resting points, no broken assumption). The interactive
window (`python run.py ui --selftest`) has U0–U6 (Section 4.13).
