# XGBoost Prediction
This is a project on making predictions on a pre-trained XGBoost model using Rust.

## Current Support
- XGBoost JSON model
- Regression
- Numeric Feature Split
- Parallel batch prediction

## Current Limitations
- Classification / Logistic output
- Missing value default direction
- Categorical split
- Complex XGBoost objective

## Rust demo
```bash
cargo run
```
Demo Prediction should be:
```
Prediction: [19.75, 19.75, 19.75, 24.25, 24.25, 24.25]
```

## Project Structure
`src/model_raw.rs`: JSON parsing structs

`src/node.rs`: runtime model and prediction logic

`src/lib.rs`: PyO3 Python wrapper

`src/main.rs`: Rust demo

## Python usage
```bash
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install maturin
.\.venv\Scripts\python.exe -m maturin develop
```
Then
```python
from boost_pred import BoostPred
model = BoostPred("models/tiny_regression.json")
model.predict([[1.0, 0.0], [5.0,2.0]])
```
Expected output:
```
[19.75, 24.25]
```

## Benchmark
```
cargo run --release --bin bench
```
The benchmark compares serial batch prediction and Rayon parallel batch prediction on repeated demo rows.

The demo model is very small, so parallel speedup is mainly visible with very large batches.