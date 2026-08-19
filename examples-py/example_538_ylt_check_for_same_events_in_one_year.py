import pandas as pd

from catmodeling.diagnostics import ylt_check_for_same_events_in_one_year

# 1. create a long YLT with evid
print("1. make longylt:")
year = [1, 1, 1, 2, 2]
loss = [0] * 5
evid = [1, 2, 3, 4, 5]
longylt = pd.DataFrame({"year": year, "loss": loss, "evid": evid})

# 2. run the check
print("4. run the diagnostics:")
ylt_check_for_same_events_in_one_year(longylt)
