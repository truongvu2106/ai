"""Use the saved pipeline on a brand-new district, the way an app would:

    python -m src.predict
"""
from __future__ import annotations

import pandas as pd

from .config import PIPELINE_PATH
from .pipeline import HousePricePipeline

NEW_DISTRICT = pd.DataFrame([{
    "income": 5.0, "house_age": 20, "rooms": 5.5, "bedrooms": float("nan"),   # a gap: the pipeline fills it
    "population": 1200, "occupancy": 2.8, "latitude": 34.05, "longitude": -118.25, "ocean": "<1H OCEAN",
}])


def main() -> None:
    pipe = HousePricePipeline.load(PIPELINE_PATH)
    price = float(pipe.predict(NEW_DISTRICT)[0])
    print(NEW_DISTRICT.T.to_string(header=False))
    print(f"predicted median house value: ${price:,.0f}")


if __name__ == "__main__":
    main()
