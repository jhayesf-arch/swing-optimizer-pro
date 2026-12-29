# Ground force from phone swings, checked against force plates

74 swings, 8 hitters, filmed with OpenCap on the lab's force plates (Nov 2026).
Each phone swing's centre of mass comes from its scaled OpenSim model; force = m(a + g).
Window: 0.45 s before to 0.25 s after the fastest hands. Vertical, in body weights (BW).

| Method | Typical error | Peak error | Peak bias | Hitter-to-hitter r of peak | Impossible force |
|---|---|---|---|---|---|
| 10 Hz low-pass (what the app uses) | 0.41 | 0.57 | +0.57 | 0.77 | 35 % |
| 5 Hz low-pass | 0.17 | 0.13 | -0.08 | 0.89 | 0 % |
| Physics clean-up, best setting | 0.17 | 0.14 | -0.06 | 0.88 | 0 % |
| Cut-off picked without the tested hitter (4 or 5 Hz) | 0.19 | 0.20 | -0.18 | 0.84 | 0 % |
| Always one body weight | 0.24 | 0.58 | -0.58 | - | 0 % |

- The physics clean-up (nearest path whose force stays within 0-3 BW and changes smoothly,
  `methods.physics`) moved the body 1.4 cm and did no better than a lower cut-off.
- Phone swings passing the app's force check: 1 of 87 at 10 Hz, 53 at 5 Hz, 87 at 4 Hz.
  Passing is not proof; see sideways force below.

## Joint loads (2 hitters, 17 swings, 5 Nov)

Same phone motion and scaled model twice in OpenSim inverse dynamics: once with each foot's
measured force and push point (which lands 6 cm from the foot's centre), once from the phone alone.
Peak moment, typical error; "real" uses 6 Hz motion (10 Hz changes it by 1-8 %).

| | Real | App method, 10 Hz | App method, 5 Hz | Force aimed half-way to the hip |
|---|---|---|---|---|
| Lead hip | 171 Nm | 788 % | 213 % | 8 % |
| Lead knee | 101 Nm | 544 % | 182 % | 10 % |
| Lead ankle | 81 Nm | 125 % | 5 % | 13 % |
| Rear hip | 122 Nm | 243 % | 177 % | 8 % |
| Rear knee | 73 Nm | 225 % | 138 % | 38 % |
| Rear ankle | 71 Nm | 27 % | 14 % | 12 % |

- What the phone gets right: each foot's share of the weight (r 0.96, 0.10 off) and push
  point (5 cm lead, 2 cm rear).
- What breaks it: each foot's sideways push. The feet push against each other (0.71 BW lead,
  0.28 BW rear), but the app gives both feet the same direction, scaled by their weight share.
- Aiming each foot's force from its push point half-way toward the hip fixes most of it.
  Not ready: the half-way factor was picked on these same swings (picked on one hitter, the
  other is 24 % off), it does not track differences between swings (r 0-0.3 at most joints),
  and always answering the average lead-hip moment would be just as close.
- "Real" still uses the phone's joint positions, so it is not a full lab reference.

### Checked on hitters it was not tuned on (11 Nov, 6 hitters)

One plate worked fully that day, so one foot per hitter has real forces: the rear foot for five
hitters (46 swings) and the lead foot for the only left-hander (10 swings). Typical error of the
peak moment. "Guess" is the other hitters' average per kg.

| | App method | Aim half-way to the hip | Guess |
|---|---|---|---|
| Rear hip | 97 % | 9 % | 13 % |
| Rear knee | 61 % | 18 % | 20 % |
| Rear ankle | 22 % | 19 % | 17 % |
| Lead hip (1 hitter) | 215 % | 12 % | 27 % |
| Lead knee (1 hitter) | 203 % | 15 % | 25 % |
| Lead ankle (1 hitter) | 25 % | 15 % | 12 % |

- The fix holds up, but beats a plain guess clearly only at the lead hip and knee, on one hitter.
  One of five rear hips was still less than half its real value.
- Also tried, none better overall: aiming at the body's centre, the push that keeps leg
  moments smallest (with and without the phone's total force, balance and smoothing), and
  the average push pattern of the other hitters.
- What is left: with the real force on each foot, the push point alone leaves 2-17 %. The
  sideways push of each foot is still the missing piece, and part of the fix's accuracy is
  errors cancelling (real weight or real sideways push alone makes the lead hip worse).

## What the app uses

`grf_estimation.peak_vertical_force_bw`: centre of mass from the markers (de Leva fractions),
5 Hz, same window. Peak force through full reports on 75 swings: typically 0.095 BW from the
plates, bias -0.01, 80 % within 0.21. The number it replaced (10 Hz) read 0.44 too high.

## Sideways force (2 hitters, 17 swings, 5 Nov)

The plates peak at 0.67 BW. At 4 Hz the phone's peak is typically within 0.03 and 0.12 BW for
the two hitters, and follows the plates along the stride direction (r 0.91 and 0.96). At 10 Hz
it read 1.37 BW. Two hitters is too few to put this in the app.

## Reading the plates (`anb.py`)

Cortex `.anb` files: 32 channels (4 plates x XAB, YBD, YAC, XDC, ZA-ZD), 150 Hz, volts.
- Zero: the level each plate returns to when nobody is on it, per day (load lowers Z).
- Scale: quiet standing = body weight. Seven hitters gave 10.4-11.3 kg/V on 11 Nov.
- `plates.py` turns volts into newtons with the plate matrices in the session's Cortex `.cal`
  file. A static trial reads 81.5 kg for an 81 kg hitter, and each foot's push point falls
  under that foot's markers.
- The sideways sensors are in a different order in the `.anb` file than the calibration
  expects. Read as filed, sideways force is about five times too small.
- 11 Nov: three of plate 2's four sideways channels recorded nothing, so sideways force is
  only available for 5 Nov (2 hitters, 17 swings).
- One hitter is left out: their standing weight read about a third low, so part of the
  load was probably off the plates.
