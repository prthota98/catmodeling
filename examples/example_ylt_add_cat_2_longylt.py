import numpy as np
import pandas as pd

from catmodeling.classify import ylt_add_cat_2_longylt

# 1. create a long YLT
print("1. longylt:")
year = [1, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 5, 5]
wspd = np.arange(10, 151, 10)
longylt1 = pd.DataFrame({"year": year, "wspd": wspd})
print(longylt1)

longylt2 = ylt_add_cat_2_longylt(longylt1, units="knots")

print(longylt2)
