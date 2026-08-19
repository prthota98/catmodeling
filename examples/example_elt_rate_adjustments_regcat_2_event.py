import numpy as np
import pandas as pd

from catmodeling.diagnostics import elt_rate_adjustments_regcat_2_event

# create an elt
cat_by_event = [1, 2, 2, 3, 3, 3]
reg_by_event = [1, 2, 2, 1, 2, 2]
elt = pd.DataFrame({"cat": cat_by_event, "region": reg_by_event})

# make the adjustments by reg-cat (2 regions, 3 cats)
mean = np.full((2, 3), 1)
sd = np.full((2, 3), 0)
rate_adjustments_by_regcat = {"mn": mean, "sd": sd}

# call
rate_adjustments_by_event = elt_rate_adjustments_regcat_2_event(elt, rate_adjustments_by_regcat)

print("elt=")
print(elt)
print("rate_adjustments_by_event=")
print(rate_adjustments_by_event)
