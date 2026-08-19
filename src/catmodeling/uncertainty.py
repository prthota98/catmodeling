import numpy as np


def calc_beta_params(mloss, sloss, expo) -> dict:
    """Calculate Beta-distribution parameters from by-event mean loss, sd loss, and exposure.

    Uses the method of moments: converts a fractional mean and standard
    deviation (`mloss/expo`, `sloss/expo`) into `alpha`/`beta`
    parameters for a Beta distribution, one per event.
    """
    mloss = np.asarray(mloss, dtype=float)
    sloss = np.asarray(sloss, dtype=float)
    expo = np.asarray(expo, dtype=float)

    if (expo == 0).any():
        raise ValueError("One or more exposures is zero.")

    eps = 1e-14
    fsloss = np.maximum(eps, sloss / expo)  # avoids problems with sd=0
    fmloss = mloss / expo

    # the max() here handles cases where fmloss == 1
    eventnu = np.maximum(0, -1 + (fmloss * (1 - fmloss)) / (fsloss**2))

    eventalpha = eventnu * fmloss
    eventbeta = eventnu * (1 - fmloss)

    return {"eventalpha": eventalpha, "eventbeta": eventbeta}
