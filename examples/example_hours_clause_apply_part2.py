from catmodeling.hours_clause import hours_clause_apply_part2

# 1. set the hours clause settings
hcdays = 15
hckm = 200

# 2. make a single year of a ylt
print("1. make longylt:")
nyearsinylt = 8
nevents_in_year1 = 10
thisyearloss = list(range(10, 56, 5))
thisyearday = [1, 2, 51, 101, 151, 201, 251, 300, 350, 360]
thisyearlat = [10, 11, 30, 30, 30, 30, 30, 30, 30, 50]
thisyearlon = [10, 11, 30, 30, 30, 30, 30, 30, 30, 50]
thisyearregion = ["A"] * nevents_in_year1

# 3. apply the hours clause routine to position 0 (Python is 0-indexed, R's k=1 here)
print("1. apply the hours clause calculator:")
output = hours_clause_apply_part2(
    hcdays, hckm, False, thisyearloss, thisyearday, thisyearlon, thisyearlat, thisyearregion, k=0
)

# 4. look at the output
print("losses=", output["temploss"])
print("hccounter=", output["hccounter"])
