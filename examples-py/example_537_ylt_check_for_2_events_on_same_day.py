import pandas as pd

from catmodeling.diagnostics import ylt_check_for_2_events_on_same_day

# 1. create a long YLT with cat
print("1. make longylt:")
year = [1, 1, 1, 2, 2]
day = [1, 2, 3, 4, 5]
loss = [0] * 5  # needs a loss column for long2short
longylt = pd.DataFrame({"year": year, "loss": loss, "day": day})

# 2. run the check
print("4. run the diagnostics:")
ylt_check_for_2_events_on_same_day(longylt)
