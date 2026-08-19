import numpy as np
import pandas as pd

from catmodeling.simulate import yltsim, yltsurgery_groups

# create an elt with 3 rows
rng = np.random.default_rng(2)

evid = [1000, 1001, 1002]
mrate = [0.1, 0.2, 0.3]
mloss = [100, 200, 300]
region = ["A", "B", "C"]
nevents = len(mrate)
elt = pd.DataFrame({"mrate": mrate, "mloss": mloss, "evid": evid, "region": region})

# simulate ylt1 with 10 years
nyears = 10
longylt1 = yltsim(nyears, elt, columns2copy=["region"], rng=rng)
# add an evid flag to the ylt just to test that goes through into ylt2
print("*************************ylt1*************************")
print(longylt1.head(6))

# define adjustments
nevents_in_ylt1 = len(longylt1)
rate_adjustments_by_event = np.zeros((nevents_in_ylt1, 2))
rate_adjustments_by_event[:, 0] = 2  # double the rates
rate_adjustments_by_event[:, 1] = 0
groups = np.ones(nevents_in_ylt1, dtype=int)

# simulate ylt2 with those adjustments (but not referring back to the ELT)
ylt2 = yltsurgery_groups(longylt1, rate_adjustments_by_event, groups, columns2copy=["region"], rng=rng)
print("*************************ylt2*************************")
print(ylt2.head(6))
