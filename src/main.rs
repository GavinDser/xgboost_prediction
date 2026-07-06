mod node;
mod model_raw;


use std::error::Error;
use crate::{model_raw::ModelRaw, node::{build_model, predict_batch}};
use std::fs::read_to_string;
use serde_json::from_str;


fn main() -> Result<(), Box<dyn Error>> {
    
    let xgb_file_string = read_to_string("./models/tiny_regression.json")?;
    let xgb: ModelRaw = from_str(&xgb_file_string)?;
    let model = build_model(&xgb)?;

    let rows = vec![
        vec![5.0,2.0],
        vec![1.0,2.0]
        ];
    
    let predict = predict_batch(&model, &rows)?;
    println!("Prediction: {:?}", predict);


    Ok(())

}
