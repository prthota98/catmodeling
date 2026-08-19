import pandas as pd

from catmodeling.regions import ylt_add_region_2_longylt

# 1. create a YLT
print("1. longylt:")
year = [1, 2]
lflat = [40, 10]
lflon = [-40, -40]
loss = [10, 20]
longylt = pd.DataFrame({"year": year, "loss": loss, "lflat": lflat, "lflon": lflon})
print(longylt)

op = ylt_add_region_2_longylt(longylt)
print(op)
