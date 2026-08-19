import numpy as np
import pandas as pd

from catmodeling.diagnostics import ylt_diagnostics_aaeaal_by_cat_change_printf

# 1. make YLT1
print("1. make ylt1:")
year = [1, 1, 1, 2, 2, 3, 3, 3]
loss = np.arange(10, 81, 10)
cat = [1, 1, 1, 2, 2, 3, 4, 5]
longylt1 = pd.DataFrame({"year": year, "loss": loss, "cat": cat})

# 2. make YLT2
print("2. make ylt2:")
year = [1, 1, 2, 2, 2, 2, 3, 3]
loss = np.arange(20, 91, 10)
cat = [1, 1, 1, 2, 2, 3, 4, 5]
longylt2 = pd.DataFrame({"year": year, "loss": loss, "cat": cat})

# look at changes
print("calling ylt_diagnostics_aaeaal_by_cat_change_printf:")
ylt_diagnostics_aaeaal_by_cat_change_printf(longylt1, longylt2, mincat=1, maxcat=5)
