# REASONING — iteration 1

## What I observed

Geometry (FAG 22205, spherical roller, Z = 15): BPFO 6.185x, BPFI 8.815x, BSF 2.701x, FTF 0.412x. At 500 rpm (fr = 8.33 Hz)
that gives FTF = 3.44 Hz, 2BSF = 45.0 Hz, BPFO = 51.5 Hz, BPFI = 73.5 Hz.

**Why v1 cannot work here.**
1. v1 analyses 0.5 s chunks: the envelope-spectrum resolution is 2 Hz (Hann main lobe about ±4 Hz), and its grid starts at
   5 Hz. At 200-2000 rpm the cage frequency is 1.4-14 Hz, and the lines around 2BSF are only 3.4 Hz apart (FTF
   sidebands). v1 cannot see the cage rate at all, and it smears the rest. Averaging the logits of 8 chunks does not
   recover resolution.
2. v1 measures lines as a z-score of the whole 5-600 Hz spectrum. At low speed almost all bearing lines sit in the
   first 10-20 % of that grid, while the windows contain huge isolated transients (rail joints / track shocks: band
   kurtosis up to about 1900 in the healthy case 2). Those transients give a flat broadband envelope spectrum, which inflates the std.
3. Its grid ends at 600 Hz: at 2000 rpm the IR template (3·BPFI = 882 Hz) has no bin, and `t2w_base.Net(2000)` crashes.
   I checked this.
4. With synthetic impulse trains (OR at BPFO, IR at BPFI with a 1x load-zone modulation, roller at 2BSF with cage-rate
   load-zone modulation) added to the healthy cases, v1 called every fault "Normal" at 200, 500 and 1000 rpm. So the IR/OR
   behaviour I have to keep was already zero on this machine.

**What the faulty window (case 0) contains** (whole 4 s window, Hilbert envelope per band, line amplitude / median of the
envelope spectrum):

| band | FTF | 2FTF | 2BSF (±FTF) | BPFO | 2BPFO | 3BPFO |
|---|---|---|---|---|---|---|
| 2-5 kHz | **8.7-9.0** | **4.7-5.3** | 3.1 (4.1 / 3.4) | 2.3 | 1.7 | 1.5 |
| 5-9 kHz | 3.8 | 5.0 | 1.8 | **11.4** | **8.7-9.5** | 6.8 |
| 9-14 kHz | 2.0 | 3.9 | 1.1 | **9.7** | **7.4** | 6.7 |

In the healthy windows (cases 1-5), above 2 kHz: FTF ≤ 2.0, 2FTF ≤ 3.4, BPFO family ≤ 3.4, BPFI family ≤ 3.2. The shaft
1x line reaches 7x (wheel/rail running vibration). Below 2 kHz the healthy windows also show an FTF-like line (5-7x), so
that band is not reliable for bearing diagnosis.

With zero-padded FFT the measured lines are FTF = 3.41-3.44 Hz and the "BPFO" line = 51.3 Hz = 15 × 3.42 Hz. It is exactly
the roller-pass frequency Z·f_cage at the real (slipping) cage speed. So the roller fault shows up as:
(a) strong cage-rate modulation (FTF, 2FTF) in the low resonance band;
(b) a strongly amplified roller-pass line Z·FTF with harmonics in the mid bands;
(c) weak 2BSF with FTF sidebands.

A naive "fix" that just used the whole window would have called this case **OR**. That would be a new error, not a fix.

## Physics used to arbitrate

- **Outer race** (stationary ring, defect fixed in the load zone): impacts at Z·FTF with constant amplitude. There is no
  modulation at the cage rate or at the shaft rate.
- **Inner race**: the defect turns with the shaft, so the BPFI lines get ±1x sidebands.
- **Rolling element**: the defect turns with the cage, enters and leaves the load zone once per cage revolution, so
  everything it produces is modulated at FTF. It strikes both races once per roller spin, at 2·BSF. A damaged roller in a
  spherical bearing also disturbs load sharing every time it crosses the load zone, which amplifies the roller-pass line
  Z·FTF. That line is then modulated at FTF.
- So cage-rate modulation is the signature that tells whether a Z·FTF line comes from the stationary outer ring or from
  something that rotates with the cage. The network "explains away" the part of the OR evidence that comes with
  cage-rate evidence: `shared = min(OR, CAGE)` moves from OR to B. A clean OR fault (no cage modulation) keeps its whole
  OR score.

## What I changed (iter1.py)

1. The **whole 4 s window** goes through one envelope spectrum: 0.25 Hz resolution, zero-padded ×4 against scalloping.
   The envelope sample rate is 1500 Hz, so lines up to 3·BPFO at 2000 rpm stay below Nyquist. There are no more fixed
   frequency limits, so it works from 200 to 2000 rpm and the 2000 rpm crash is gone.
2. **Bands** 2-5, 5-9, 9-14, 14-20 kHz: housing resonances excited by impacts. Below 2 kHz the response is dominated by
   wheel-rail vibration.
3. **Line strength** = peak inside a kinematic tolerance window (1.5 % slip + 1 bin), divided by the **median** of the
   envelope spectrum between 0.2x and the highest line. The median is a robust noise floor that isolated rail-joint
   transients do not inflate.
4. **Evidence** = ReLU(r − R0) with R0 = 3. For a noise-only bin the ratio to the median is Rayleigh distributed,
   P(r > R) = 2^(−R²). R = 3 gives 0.2 % per bin, under 5 % for the largest bin in a window.
5. **Four families**, each a weighted mean of line evidences, then max over bands. Every frequency comes from
   `fault_orders()`:
   - CAGE: FTF, 2FTF
   - BSF: 2BSF, 2BSF±FTF, 4BSF, BSF
   - OR: BPFO, 2BPFO, 3BPFO
   - IR: BPFI, 2BPFI, BPFI±1x
6. **Logits**:
   - Normal = T = 1. This means one median unit above the noise ceiling on average per line, i.e. all lines ≥ 4x median,
     Rayleigh p = 2^-16.
   - IR = IR family.
   - B = CAGE + BSF + shared.
   - OR = OR − shared, where shared = min(OR, CAGE).

The only constants chosen by me are R0 = 3, T = 1, the 1.5 % slip tolerance and the band edges. Each is justified in a
comment in the code. Nothing is fitted.

## Results

On these cases (`run.py`):

| case | true | CAGE | BSF | OR | IR | logits [N, IR, B, OR] | pred |
|---|---|---|---|---|---|---|---|
| 0 | B | 5.17 | 0.70 | 6.72 | 0 | [1, 0, **11.0**, 1.55] | **B** |
| 1 | N | 0 | 0 | 0.06 | 0.07 | [**1**, 0.07, 0, 0.06] | N |
| 2 | N | 0.34 | 0 | 0 | 0 | [**1**, 0, 0.34, 0] | N |
| 3 | N | 0 | 0.02 | 0 | 0 | [**1**, 0, 0.02, 0] | N |
| 4 | N | 0 | 0.13 | 0.04 | 0.02 | [**1**, 0.02, 0.13, 0.04] | N |
| 5 | N | 0 | 0 | 0.07 | 0 | [**1**, 0, 0, 0.07] | N |

I expect all 6 to be right (balanced accuracy 1.0). The healthy margins are wide: the largest healthy fault logit is
0.34 against a threshold of 1. Case 0 has B 11.0 against OR 1.55.

On synthetic IR/OR/B faults (`synth.py`, two geometries: this spherical roller and a 6205 ball bearing; 200/500/1000/2000
rpm; weak fault amplitudes; three backgrounds):
- 0 confusions between fault classes.
- 0 false alarms.
- Only the weakest faults are missed (called Normal), mostly at 200 rpm.
- v1 detected none of them.

## Risks / next steps

- Cage wear alone (FTF modulation with no spall) will be reported as B. Physically that is a rolling-element/cage defect,
  which is acceptable.
- If an OR fault ever comes together with real cage-rate modulation (for example a loose cage), the explaining-away step
  will move it towards B. Inner- or outer-race examples from the depot would be the best check.
- At 200 rpm, 4 s holds only 5.5 cage revolutions. Weak roller faults may be missed there. Longer windows would help.
