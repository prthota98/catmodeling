# As with example_420, this uses a fixed seed and prints values instead of
# plotting, since R's version is unseeded and plot-only.

import numpy as np
import pandas as pd

from catmodeling.diagnostics import elt_diagnostics_epcurves, elt_diagnostics_epcurves_with_adj

rng = np.random.default_rng(0)

# 1. make elt with mrate and cat columns
nevents = 100
mrate = rng.random(nevents)
cat = rng.integers(1, 8, nevents)  # cats 1..7
elt = pd.DataFrame({"mrate": mrate, "cat": cat})

# 2. make some adjustments by cat and year (a value of 1 does nothing)
nyears = 1000
ncats = 7
adjustmentsbycatyear = np.full((ncats, nyears), 2)

# 3. make the curves
op0 = elt_diagnostics_epcurves(elt)
op1 = elt_diagnostics_epcurves_with_adj(elt, adjustmentsbycatyear)

# 4. add some loss data
loss = np.sort(rng.normal(size=nevents))

# 5. print a summary instead of plotting
# a constant adjustment leaves cep unchanged, doubles eef, and shifts oep accordingly
print("unadjusted: cep[0], eef[0], oep[0] =", op0["cep"][0], op0["eef"][0], op0["oep"][0])
print("adjusted:   cep[0], eef[0], oep[0] =", op1["cep"][0], op1["eef"][0], op1["oep"][0])
print("loss[0], loss[-1] =", loss[0], loss[-1])
