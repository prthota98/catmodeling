import pandas as pd

from catmodeling.hours_clause import hours_clause

# 1. set the hours clause settings
hcdays = 15
hckm = 200

# 2. make an 8 year ylt with 10 events
print("1. make longylt:")
nyearsinylt = 8
year = [1, 1, 1, 2, 4, 5, 6, 7, 8, 8]
day = [1, 2, 51, 101, 151, 201, 251, 300, 350, 360]
evid = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
lat = [10, 11, 30, 30, 30, 30, 30, 30, 30, 50]
lon = [10, 11, 30, 30, 30, 30, 30, 30, 30, 50]
loss = list(range(10, 56, 5))
longylt1 = pd.DataFrame({"year": year, "day": day, "evid": evid, "lat": lat, "lon": lon, "loss": loss})

# 3. apply the hours clause and generate a new ylt
longylt2 = hours_clause(longylt1, hcdays, hckm, rust=False, rrrr=True, verbose=True)

print(longylt1.head(10))
print(longylt2.head(10))
