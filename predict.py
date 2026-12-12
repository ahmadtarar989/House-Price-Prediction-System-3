"""
predict.py  -  load the model that was LOGGED in MLflow and predict the price of one house.

    python predict.py                                   # a typical house from the data
    python predict.py --bedrooms 4 --sqft 2400 --zip 98103 --grade 9

The model and its preprocessing are read from the best MLflow run (not from a file in this folder).
"""
import argparse

import pandas as pd

from ml import tracking
from ml.data import load_dataset


def main():
    df = load_dataset()
    med = df.median(numeric_only=True)
    parser = argparse.ArgumentParser(description="Predict a house price with the model logged in MLflow.")
    parser.add_argument("--bedrooms", type=int, default=int(med["bedrooms"]))
    parser.add_argument("--bathrooms", type=float, default=float(med["bathrooms"]))
    parser.add_argument("--sqft", type=int, default=int(med["square_footage"]), help="living area")
    parser.add_argument("--lot", type=int, default=int(med["lot_size"]), help="lot size")
    parser.add_argument("--floors", type=float, default=float(med["floors"]))
    parser.add_argument("--sqft-above", type=int, default=None, help="area above ground (default = living area)")
    parser.add_argument("--age", type=int, default=int(med["property_age"]), help="age of the house in years")
    parser.add_argument("--waterfront", type=int, default=0, choices=[0, 1])
    parser.add_argument("--view", type=int, default=int(med["view"]))
    parser.add_argument("--condition", type=int, default=int(med["condition"]))
    parser.add_argument("--grade", type=int, default=int(med["grade"]))
    parser.add_argument("--zip", default=str(df["zip_code"].mode()[0]))
    a = parser.parse_args()

    best = tracking.best_final_run()
    if best is None:
        raise SystemExit("No trained model in MLflow yet. Run:  python train.py")
    print(f"Loading the model from MLflow run '{best['name']}'  (runs:/{best['run_id']}/model)")
    model, pre = tracking.load_logged_model(best["run_id"])

    house = pd.DataFrame([{"bedrooms": a.bedrooms, "bathrooms": a.bathrooms, "square_footage": a.sqft,
                           "lot_size": a.lot, "floors": a.floors, "sqft_above": a.sqft_above or a.sqft,
                           "property_age": a.age, "waterfront": a.waterfront, "view": a.view,
                           "condition": a.condition, "grade": a.grade, "zip_code": a.zip}])
    print(house.T.to_string(header=False))
    price = tracking.predict_price(model, pre, house)[0]
    print(f"\nPredicted price: ${price:,.0f}   (typical error on the test set: about ${best['metrics.test_mae']:,.0f})")


if __name__ == "__main__":
    main()
