import numpy as np
import pandas as pd

from catmodeling.diagnostics import ylt_rate_adjustments_catreg_2_row

# 1. create a 10 year YLT
# -2 regions
# -7 cats
print("1. longylt:")
year = [1, 1, 1, 2, 2, 3, 3, 4, 4, 4]
cat = [-1, 0, 1, 2, 3, 4, 5, 5, 5, 5]
region = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
longylt = pd.DataFrame({"year": year, "cat": cat, "region": region})
print(longylt.head(6))

# 2. make adjustments
cat7 = np.array(cat[:7])
mn = np.array([1, 2])[:, None] * cat7[None, :]
sd = np.zeros((2, 7))
ratesbycatreg = {"mn": mn, "sd": sd}

# 3. convert adjustments
adj = ylt_rate_adjustments_catreg_2_row(longylt, ratesbycatreg)
print(adj[:6])
