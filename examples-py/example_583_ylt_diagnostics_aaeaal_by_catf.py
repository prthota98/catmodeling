import numpy as np
import pandas as pd

from catmodeling.diagnostics import ylt_diagnostics_aaeaal_by_catf

# 1. make YLT
print("1. make ylt1:")
year = [1, 1, 1, 2, 2, 3, 3, 3]
loss = np.arange(10, 81, 10)
cat = [1, 1, 1, 2, 2, 3, 4, 5]
longylt = pd.DataFrame({"year": year, "loss": loss, "cat": cat})

# 2. look
op = ylt_diagnostics_aaeaal_by_catf(longylt, mincat=1, maxcat=5)
print(op)
