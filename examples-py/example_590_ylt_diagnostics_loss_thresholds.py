import numpy as np
import pandas as pd

from catmodeling.diagnostics import ylt_diagnostics_loss_thresholds

# 1. create a YLT
print("1. longylt:")
year = [1, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 5, 5]
loss = np.arange(10, 151, 10)
longylt = pd.DataFrame({"year": year, "loss": loss})
print(longylt.head(6))

print("\n2. calculate results by loss thresholds:")
lossthresholds = [10, 30]
maxnumber = 3
op = ylt_diagnostics_loss_thresholds(longylt, lossthresholds, maxnumber)
print(op)
