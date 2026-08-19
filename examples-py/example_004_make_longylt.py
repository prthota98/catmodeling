import pandas as pd

# create an long ylt with 4 years and 10 events

# essentials, illustrating:
# -multiple events in one year
# -some events repeat, but could have different losses
yrid = [1, 1, 1, 2, 2, 2, 3, 3, 4, 4]
evid = [1000, 1001, 1002, 1003, 1001, 1004, 1005, 1000, 1006, 1007]
loss = list(range(100, 1001, 100))

# now make the ylt
# column ordering is optional, but the following is standard
longylt = pd.DataFrame({"yrid": yrid, "evid": evid, "loss": loss})

# and have a look at it, in different ways
print(longylt)
print(longylt.head(5))
