import pandas as pd


def input_checks(df: pd.DataFrame, names: list[str], location: str | None = None) -> None:
    """Check that a DataFrame contains all required columns.

    Raises a ValueError listing every missing column if any are absent.
    """
    missing = [name for name in names if name not in df.columns]

    if missing:
        message = f"Missing required column(s): {', '.join(missing)}"
        if location is not None:
            message += f" (called from: {location})"
        raise ValueError(message)
