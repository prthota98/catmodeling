import numpy as np

from catmodeling.uncertainty import calc_beta_params

# create inputs
mloss = np.arange(100, 301, 100)
sloss = np.arange(100, 301, 100)
expo = np.full(3, 1000)

params = calc_beta_params(mloss, sloss, expo)

print(params["eventalpha"])
print(params["eventbeta"])
