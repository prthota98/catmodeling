import numpy as np
import pandas as pd

from catmodeling.diagnostics import ylt_write2results2csv

# 1. create YLT1
year = [1, 1, 2, 2, 3]
cat = [1, 2, 3, 4, 5]
loss = np.arange(10, 51, 10)
longylt1 = pd.DataFrame({"year": year, "cat": cat, "loss": loss})

# 2. create YLT2
year = [1, 1, 2, 2, 3]
cat = [1, 2, 3, 4, 5]
loss = np.arange(110, 151, 10)
longylt2 = pd.DataFrame({"year": year, "cat": cat, "loss": loss})

# 3. do it
rps = [2, 5, 10, 50, 100, 130, 200, 250, 500, 1000, 5000]
ylt_write2results2csv(longylt1, longylt2, rps)

