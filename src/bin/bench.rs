use std::{error::Error, time::Instant};

use std::fs::read_to_string;
use serde_json::from_str;
use boost_pred::model_raw::ModelRaw;
use boost_pred::node::{build_model, predict_batch, predict_batch_parallel};

fn main() -> Result<(), Box<dyn Error>> {


    let xgb_file_string = read_to_string("./models/tiny_regression.json")?;
    let xgb: ModelRaw = from_str(&xgb_file_string)?;
    let model = build_model(&xgb)?;
    let rows = read_csv_rows("./scripts/data.csv")?;
    

    let repeat_count = 10_000_000;

    let big_rows: Vec<Vec<f32>> = (0..repeat_count)
    .flat_map(|_| rows.iter().cloned())
    .collect();

    
    
    let parallel_start = Instant::now();
    let _predict = predict_batch_parallel(&model, &big_rows)?;
    let parallel_now = Instant::now();
    let parallel_time = parallel_now.duration_since(parallel_start);
    println!("parallel time: {:?}", parallel_time);

    let serial_start = Instant::now();
    let _predict = predict_batch(&model, &big_rows)?;
    let serial_now = Instant::now();
    let serial_time = serial_now.duration_since(serial_start);

    println!("serial time: {:?}", serial_time);
    println!("row count: {:.1}M", (repeat_count* rows.len()) as f64/1_000_000.0);
    println!("Speed up: {:.2}x", serial_time.as_secs_f64()/parallel_time.as_secs_f64());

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