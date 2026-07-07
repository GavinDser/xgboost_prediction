use std::error::Error;
use std::fs::read_to_string;
use serde_json::from_str;

use boost_pred::model_raw::ModelRaw;
use boost_pred::node::{build_model, predict_batch_parallel};


fn main() -> Result<(), Box<dyn Error>> {
    
    let xgb_file_string = read_to_string("./models/tiny_regression.json")?;
    let xgb: ModelRaw = from_str(&xgb_file_string)?;
    let model = build_model(&xgb)?;

    let rows = read_csv_rows("./scripts/data.csv")?;
    
    let predict = predict_batch_parallel(&model, &rows)?;
    println!("Prediction: {:?}", predict);


    Ok(())

}



fn read_csv_rows(path: &str) -> Result<Vec<Vec<f32>>, Box<dyn Error>> {
    let mut reader = csv::Reader::from_path(path)?;
    let mut rows = Vec::<Vec<f32>>::new();
    for record in reader.records() {
        let record = record?;
        let x1 = record[0].parse::<f32>()?;
        let x2 = record[1].parse::<f32>()?;

        rows.push(vec![x1,x2]); 
    }

    Ok(rows)
}