import pandas as pd

from catmodeling.checks import input_checks

# make an elt
evid = [1, 2, 3]
mrate = [0.1, 0.2, 0.3]
mloss = [100, 200, 300]
elt = pd.DataFrame({"evid": evid, "mrate": mrate, "mloss": mloss})
print(elt)

# check that it contains the required columns
input_checks(elt, ["evid", "mrate", "mloss"])

# and check what happens if a required column is missing
try:
    input_checks(elt, ["evid", "mrate", "mloss", "wspd"])
except ValueError as e:
    print(f"Got expected error: {e}")