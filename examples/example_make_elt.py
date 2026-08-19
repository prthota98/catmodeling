import pandas as pd

# create an elt with 10 rows

# essentials
evid = list(range(1000, 1010))
mrate = [0.1] * 10
mloss = list(range(100, 1001, 100))

# add an optional column
wspd = list(range(50, 60))

# now make the elt
# the ordering of columns isn't important, but the following is standard
elt = pd.DataFrame({"evid": evid, "mrate": mrate, "mloss": mloss, "wspd": wspd})

# and have a look at it, in different ways
print(elt)
print(elt.head(5))
