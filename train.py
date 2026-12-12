"""
train.py  -  Phase 3 entry point: train + tune a PyTorch model and track everything with MLflow.

    python train.py                       # 20 Optuna trials (settings are in config.py)
    python train.py --trials 5            # quick test
    python train.py --epochs 40 --patience 6

Then look at the results:   mlflow ui --backend-store-uri <see run_mlflow.bat>   ->  http://127.0.0.1:5000
or in the dashboard:        streamlit run app.py   (pages: Model, Train and tune, Experiments, Predict)
"""
import argparse

from config import MAX_EPOCHS, N_TRIALS, PATIENCE
from ml.tune import run_experiment


def main():
    parser = argparse.ArgumentParser(description="Train and tune the PyTorch house-price model (MLflow tracking).")
    parser.add_argument("--trials", type=int, default=N_TRIALS, help="number of Optuna trials")
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS, help="maximum epochs per run")
    parser.add_argument("--patience", type=int, default=PATIENCE, help="early-stopping patience")
    args = parser.parse_args()

    def show(event):
        print(f"[{event['stage'].upper()}] {event.get('message', '')}")

    s = run_experiment(args.trials, args.epochs, args.patience, progress=show)
    f, b = s["final"], s["baseline"]
    print("\n" + "=" * 70)
    print(f"Baseline   (overfits)   test RMSE ${b['test']['rmse']:,.0f}   test R2 {b['test']['r2']:.3f}")
    print(f"Best model (trial {s['best_trial']:>2})   test RMSE ${f['test']['rmse']:,.0f}   test R2 {f['test']['r2']:.3f}   "
          f"test MAE ${f['test']['mae']:,.0f}")
    print(f"Best hyperparameters: {s['best_params']}")
    print(f"MLflow run id of the best model: {f['run_id']}")
    print("Open the MLflow UI with run_mlflow.bat (Windows) or:  python -m mlflow ui --backend-store-uri "
          "sqlite:///mlflow.db --port 5000")


if __name__ == "__main__":
    main()
