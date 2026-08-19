import numpy as np
import pandas as pd

from catmodeling.diagnostics import elt_diagnostics_aaeaal, elt_diagnostics_aaeaal_by_cat

# create an elt with cat
mrate = np.arange(0.1, 0.51, 0.1)
mloss = np.arange(100, 501, 100)
cat = [1, 1, 1, 2, 2]
elt = pd.DataFrame({"mrate": mrate, "mloss": mloss, "cat": cat})

op1 = elt_diagnostics_aaeaal(elt)
op2 = elt_diagnostics_aaeaal_by_cat(elt)

print("AAE=", op1["AAE"])
print("AAL=", op1["AAL"])
print("AAEbycat=", op2["AAEbycat"])
print("AALbycat=", op2["AALbycat"])
print("AALbycatpc=", op2["AALbycatpc"])
