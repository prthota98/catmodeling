import pandas as pd

from catmodeling.diagnostics import elt_rate_adjustments_cat_2_event

# create an elt
cat = [1, 2, 2, 3, 3, 3]  # only cat is required
elt = pd.DataFrame({"cat": cat})

# make the adjustments by cat
rate_adjustments_by_cat = {"mn": [2, 4, 6], "sd": [0, 0, 0]}

# call
rate_adjustments_by_event = elt_rate_adjustments_cat_2_event(elt, rate_adjustments_by_cat)

print("elt=")
print(elt)
print("rate_adjustments_by_event=")
print(rate_adjustments_by_event)
