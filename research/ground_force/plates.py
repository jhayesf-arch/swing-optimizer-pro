"""Newtons from the lab's raw plate volts, using the plate section of the Cortex .cal file.

The .cal file lists each plate's 6x8 matrix (lb and in-lb per volt), centre (cm) and axes.
Its columns are the four Z sensors, then four sideways ones. The sideways columns do NOT
follow the channel order in the .anb file: read in filed order the paired sensors cancel
and sideways force comes out about five times too small. SIDEWAYS_ORDER pairs X with X and
Y with Y; it was found from, and agrees with, how the body moved (r 0.94 along the plates).
"""
import re

import numpy as np

from anb import read

LB_TO_N = 4.4482
SIDEWAYS_ORDER = [1, 3, 0, 2]          # YBD, XDC, XAB, YAC of the file's XAB, YBD, YAC, XDC


def calibration(path):
    """[(matrix 6x8, plate centre in cm, axes 3x3), ...] from a Cortex .cal file."""
    lines = open(path, encoding='latin1').read().split('\n')
    out = []
    for i, line in enumerate(lines):
        if re.match(r'^\d+AMTI', line.strip()):
            row = lambda k: [float(v) for v in lines[i + k].split()]    # noqa: E731,B023
            out.append((np.array([row(2 + j) for j in range(6)]), np.array(row(9)),
                        np.array([row(10 + j) for j in range(3)])))
    return out


def forces(anb_path, cal, unloaded):
    """(frames, plates, 3) force in N, lab axes. unloaded: volts (plates, 8) with nobody on."""
    x = read(anb_path)[2].reshape(-1, len(cal), 8) - unloaded
    out = np.zeros((len(x), len(cal), 3))
    for p, (matrix, _, axes) in enumerate(cal):
        volts = np.column_stack([x[:, p, 4:], x[:, p, :4][:, SIDEWAYS_ORDER]])
        out[:, p] = (volts @ matrix[:3].T) * LB_TO_N @ axes
    return out
