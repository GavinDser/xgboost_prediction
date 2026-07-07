pub mod node;
pub mod model_raw;

use std::fs::read_to_string;

use pyo3::{exceptions::{PyRuntimeError, PyValueError}, prelude::*};
use serde_json::from_str;

use crate::{model_raw::ModelRaw, node::{XGBoostModel, build_model, predict_batch_parallel}};


#[pyclass]
pub struct BoostPred {
    model: XGBoostModel,
}




#[pymodule]
fn boost_pred(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BoostPred>()?;
    Ok(())
}

#[pymethods]
impl BoostPred {
    #[new]
    fn new(model_path: String) -> PyResult<Self> {
        let model_json = read_to_string(&model_path)?;

        let xgb: ModelRaw = from_str(&model_json)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        
        let model = build_model(&xgb)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;


        Ok(Self { model })
    }

    fn predict(&self, rows: Vec<Vec<f32>>) -> PyResult<Vec<f32>> {
        predict_batch_parallel(&self.model, &rows)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}