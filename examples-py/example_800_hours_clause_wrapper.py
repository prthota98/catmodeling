import tempfile

import pandas as pd

from catmodeling.hours_clause import hours_clause_wrapper_ylt

# 1. make filenames
ipfilename = tempfile.mktemp(suffix=".csv")
opfilename = tempfile.mktemp(suffix=".csv")
settingsfilename = tempfile.mktemp(suffix=".csv")

# 2. set the hours clause settings
hcdays = 15
hckm = 200

# 3. make an 8 year ylt with 10 events
print("1. make longylt:")
nyearsinylt = 8
year = [1, 1, 1, 2, 4, 5, 6, 7, 8, 8]
day = [1, 2, 51, 101, 151, 201, 251, 300, 350, 360]
evid = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
lat = [10, 11, 30, 30, 30, 30, 30, 30, 30, 50]
lon = [10, 11, 30, 30, 30, 30, 30, 30, 30, 50]
region = ["A", "A", "B", "B", "B", "B", "B", "B", "B", "B"]
loss = list(range(10, 56, 5))
longylt = pd.DataFrame({
    "year": year, "day": day, "evid": evid, "lat": lat, "lon": lon, "loss": loss, "region": region,
})
longylt.to_csv(ipfilename, index=False)

# 4. apply the hours clause and generate a new ylt
ylts = hours_clause_wrapper_ylt(
    ipfilename, settingsfilename, opfilename, nyearsinylt,
    hcdays, hckm,
    byregion=True,
    rust=False, rrrr=True,
    test=False, verbose=True,
)

longylt1 = ylts["longylt1"]
longylt2 = ylts["longylt2"]

print(longylt1.head(6))
print(longylt2.head(6))
