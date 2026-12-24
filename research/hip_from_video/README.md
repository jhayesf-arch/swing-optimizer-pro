# Hip turn: phone capture vs lab, and recovering it from video

Working scripts from the 5 and 11 Nov 2026 lab sessions, where Cortex and two phones
(OpenCap, 120 fps) recorded the same swings. Lab trial k is phone trial k-1. Paths
point at a scratch folder; no athlete data is stored here.

- `paired2.py`: aligns a raw (unlabelled) Cortex trial with its phone trial and measures
  the turning rate of the lab hip-marker cluster.
- `train1.py`: builds the training table (phone motion in, lab hip turn out).
- `pix.py`: hip turn rate from the raw video. Dense optical flow across the hips,
  fitted to a turning cylinder. No training. `pixnm.py` erases the lab markers first.
- `combine.py`: compares and combines them, always testing on a hitter left out.

Findings (24 Dec 2026): OpenCap misses the early hip turn (69 full swings, 9 hitters).
Video from the camera 20-30 degrees to the hitter's back side recovers most of it.
Averaged with the trained model, the typical error in when the hips start fell from
74 to 17 ms (65 swings, 8 hitters). Weak on the one left-handed hitter and on how far
the hips turn. OpenCap downloads can have the two cameras' videos swapped: match them
to the keypoints by frame count.
