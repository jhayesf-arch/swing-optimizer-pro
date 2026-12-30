# What Driveline's OpenBiomechanics swings add

Data: The OpenBiomechanics Project (Driveline Baseball), hitting, 98 hitters, 676 usable swings,
662 with force plates. https://github.com/drivelineresearch/openbiomechanics
Licence: CC BY-NC-SA 4.0 with an added exclusion for professional sports organizations.
**Research only. No data or trained model is stored here, and nothing in the app uses it.**
Shipping a model trained on it in a commercial product needs Driveline's permission.

## Real hip timing (15 Hz, half-peak starts, fastest-hands window as in the app)

- Hips led the torso in all 676 swings: median 56 ms, middle 90 % 34-80 ms, range 4-114.
  5 swings were under 15 ms. Left-handers 61, right-handers 54.
- Same hitter, swing to swing: 4 ms SD. A phone reading that jumps by 30 ms is mostly noise.
- Torso/hip peak speed: median 1.35, 95 % under 1.58, never over 2. The app's 2x limit fits.
- Across hitters, the lead did not track bat speed (r 0.09); nor did hip or torso peak speed.

## Reading the hips from the rest of the body

Ridge regression from shoulder, knee, ankle, thigh and shank motion to hip turn speed, trained
only on Driveline, then run on our OpenCap swings with lab truth (61 swings, 8 hitters).

| | Hip start, typical | 80 % within | Turn | Order of hitters (r) |
|---|---|---|---|---|
| OpenCap hip markers | 68 ms | 121 ms | 17 deg | -0.41 |
| Video method (in the app) | 18 ms | 42 ms | 9 deg | 0.46 |
| Body model, 22 ms early bias removed* | 17 ms | 35 ms | 8 deg | 0.80 |
| Both (30 % video) | 19 ms | 31 ms | 6 deg | 0.83 |

*The bias is taken from the other lab hitters each time. Without it the body model is 25 ms off.
- The hitter with the longest hip turn: lab 114 ms, video 19, body model 111, both 84.
- It does not need a camera angle: 11 ms typical on 6 swings the video method could not use.
- The 30 % mix was chosen after seeing these results.
- **Not shown to beat the video method.** Mean error per hitter: body model 20 ms, video 28;
  difference 8 ms, 95 % interval -11 to +31, better on 4 of 8 hitters. The gain is one hitter:
  without the one with the longest hip turn the two are level (body model 2 ms worse), and the
  video method orders the hitters just as well (r 0.85).
- What it does show is that hip timing can be read about as well with no usable camera angle.

## Each foot's sideways push

- Driveline's average push matches our plates along the stride (r 0.94-0.97 for the two hitters with
  both feet measured), and across it once a sign convention is fixed. An independent check
  that our plate decoding is right.
- Predicting it from the phone's weight split: lead foot 0.15 BW off, against 0.22 for the
  aim-at-the-hip rule. Hip and knee loads still do not improve (lead hip 42 % off).
