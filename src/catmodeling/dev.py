import pandas as pd


def template(x=None) -> None:
    """Print a hello-world message.

    A minimal example of a package function; `x` is accepted but
    unused.
    """
    print("Hello world, from inside the template.")


def filetest(filename: str) -> pd.DataFrame:
    """Read a csv file back in, to confirm file I/O works inside the package."""
    return pd.read_csv(filename)
