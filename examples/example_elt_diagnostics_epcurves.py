# Note: unlike R's version (which never sets a seed and is a pure plotting
# demo with no numeric output), this uses a fixed seed and prints the
# resulting arrays instead of plotting, so it's actually verifiable the same
# way as the rest of these examples.

import numpy as np
import pandas as pd

from catmodeling.diagnostics import elt_diagnostics_epcurves

rng = np.random.default_rng(0)

# 1. make elt
nx = 100
mrate = rng.random(nx)
elt = pd.DataFrame({"mrate": mrate})

# 2. make the curves
op = elt_diagnostics_epcurves(elt)

# 3. add some loss data
loss = np.sort(rng.normal(size=nx))

# 4. print a summary instead of plotting
print("cep[0], cep[-1] =", op["cep"][0], op["cep"][-1])
print("eef[0], eef[-1] =", op["eef"][0], op["eef"][-1])
print("oep[0], oep[-1] =", op["oep"][0], op["oep"][-1])
print("loss[0], loss[-1] =", loss[0], loss[-1])

