import numpy as np
import pandas as pd

from catmodeling.diagnostics import ylt_diagnostics_nchanges
from catmodeling.simulate import yltsim, yltsurgery

# create an elt with 3 rows
rng = np.random.default_rng(2)

mrate = [0.1, 0.2, 0.3]
mloss = [100, 200, 300]
evid = [1000, 1001, 1002]
region = ["A", "B", "C"]
nevents = len(mrate)
elt = pd.DataFrame({"evid": evid, "mrate": mrate, "mloss": mloss, "region": region})

# simulate ylt1 with 10 years
nyears = 10
longylt1 = yltsim(nyears, elt, columns2copy=["region"], rng=rng)
print("*************************ylt1*************************")
print(longylt1)

# define adjustments
nevents_in_ylt1 = len(longylt1)
rate_adjustments_by_event = np.zeros((nevents_in_ylt1, 2))
rate_adjustments_by_event[:, 0] = 2  # double the rates
rate_adjustments_by_event[:, 1] = 0  # no sd on the changes

# simulate ylt2 with those adjustments (but not referring back to the ELT)
print("*************************ylt2*************************")
longylt2 = yltsurgery(longylt1, rate_adjustments_by_event, columns2copy=["region"], rng=rng)
print(longylt2)

# now look at changes
ylt_diagnostics_nchanges(longylt1, longylt2, maxchange=6)
