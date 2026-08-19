import numpy as np
import pandas as pd

from catmodeling.diagnostics import elt_diagnostics_aaeaal, elt_diagnostics_aaeaal_with_adj

# create an elt
mrate = np.arange(0.1, 0.51, 0.1)
mloss = np.arange(100, 501, 100)
cat = [1, 1, 1, 2, 2]
elt = pd.DataFrame({"mrate": mrate, "mloss": mloss, "cat": cat})

# make the rate adjustments (two sets, for comparison)
adjustmentsbycatevent1 = np.full((7, 5), 1)
adjustmentsbycatevent2 = np.full((7, 5), 2)

# calculate the AAE and AAL 3 ways
op0 = elt_diagnostics_aaeaal(elt)
op1 = elt_diagnostics_aaeaal_with_adj(elt, adjustmentsbycatevent1)
op2 = elt_diagnostics_aaeaal_with_adj(elt, adjustmentsbycatevent2)

print("no adjustments (from the basic elt_diagnostics routine, for comparison):")
print(" AAE=", op0["AAE"])
print(" AAL=", op0["AAL"])
print("no adjustments (from this routine, but with adjustments all set to 1):")
print(" AAE=", op1["AAE"])
print(" AAL=", op1["AAL"])
print("with adjustments (this routine, with some actual adjustments):")
print(" AAE=", op2["AAE"])
print(" AAL=", op2["AAL"])
