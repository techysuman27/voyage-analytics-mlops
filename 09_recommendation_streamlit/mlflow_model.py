"""
MLflow "model from code" for the hotel recommender (Phase 11).

MLflow stores THIS FILE and the recommender's JSON state as the model, instead of pickling a
Python object. Loading = running this file and reading the JSON. Used only when the model is
logged to / loaded from the MLflow registry; the API reads the exported JSON directly.

Input:  a table with columns user_code (may be empty for a new user) and origin (city of departure)
Output: one row per input row: the top-3 hotels, best first
"""
import mlflow
import pandas as pd
from mlflow.pyfunc import PythonModel


class HotelRecommenderModel(PythonModel):
    def load_context(self, context):
        from voyage.recommendation import Recommender
        self.rec = Recommender.from_json(context.artifacts["state"])

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        rows = []
        for r in model_input.itertuples():
            recs = self.rec.recommend(getattr(r, "user_code", None), r.origin, k=3)
            rows.append({f"hotel_{i + 1}": x["hotel"] for i, x in enumerate(recs)})
        return pd.DataFrame(rows)


mlflow.models.set_model(HotelRecommenderModel())
