import numpy as np
import pandas as pd

from catmodeling.simulate import yltsim, yltsim_inc

# create an elt with 3 rows
rng = np.random.default_rng(1)

evid = [1000, 1001, 1002]
mrate = [0.1, 0.2, 0.3]
mloss = [100, 200, 300]
elt = pd.DataFrame({"evid": evid, "mrate": mrate, "mloss": mloss})
nevents = len(mrate)
print("*************************elt*************************")
print(elt)

# simulate longylt1 with 15 years
nyears = 15
longylt1 = yltsim(nyears, elt, rng=rng)
print("*************************ylt1*************************")
print(longylt1)

# define adjustments
rate_adjustments_by_event = np.zeros((nevents, 2))
rate_adjustments_by_event[:, 0] = 2  # double the rates
rate_adjustments_by_event[:, 1] = 0

# simulate longylt2 with those adjustments
longylt2 = yltsim_inc(elt, longylt1, rate_adjustments_by_event, rng=rng)
print("*************************ylt2*************************")
print(longylt2)
