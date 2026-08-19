import pandas as pd

from catmodeling.diagnostics import ylt_diagnostics_aaeaal
from catmodeling.simulate import yltsim

# 1. create an ELT
evid = [1, 2, 3]
mrate = [1, 1, 1]
mloss = [10, 20, 30]
elt = pd.DataFrame({"evid": evid, "mrate": mrate, "mloss": mloss})

# 2. create a YLT
longylt = yltsim(1000, elt)

# 3. call diagnostics
op = ylt_diagnostics_aaeaal(longylt)

print(" AAE=", op["AAE"])
print(" AAL=", op["AAL"])
print(" SAE=", op["SAE"])
print(" SAL=", op["SAL"])
