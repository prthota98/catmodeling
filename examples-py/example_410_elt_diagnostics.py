import pandas as pd

from catmodeling.diagnostics import elt_diagnostics_aaeaal

# create an elt
mrate = [0.1, 0.2, 0.3]
mloss = [100, 200, 300]
elt = pd.DataFrame({"mrate": mrate, "mloss": mloss})

op = elt_diagnostics_aaeaal(elt)

print("AAE=", op["AAE"])
print("AAL=", op["AAL"])
