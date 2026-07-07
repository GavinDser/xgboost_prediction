use crate::model_raw::{ModelRaw, parse_base_score};

use rayon::prelude::*;

#[derive(Debug)]
pub enum Node {
    Split {
        feature_index: usize,
        threshold: f32,
        left_child: usize,
        right_child: usize,
    },
    Leaf {
        value: f32
    }
}


pub struct XGBoostModel {
    pub base_score: f32,
    pub trees: Vec<Vec<Node>>
}

pub fn build_model(raw: &ModelRaw) -> Result<XGBoostModel, String> {
    let base_score = parse_base_score(&raw.learner.learner_model_param)?;
    let mut trees: Vec<Vec<Node>> = Vec::new();

    for tree in &raw.learner.gradient_booster.model.trees {
        trees.push(tree.to_nodes()?);
    }

    Ok(XGBoostModel { base_score, trees })
}


pub fn predict_tree(nodes: &[Node], row: &[f32]) -> Result<f32, String> {
    let mut current = 0;

    loop {
        let node = &nodes[current];
        match node {
            Node::Split {feature_index, threshold, left_child, right_child} => {
                if *feature_index >= row.len() {
                    return Err("feature index out of range for row".to_string());
                }
                let feature_value = row[*feature_index];
                
                if feature_value < *threshold {
                    current = *left_child;
                }
                else {
                    current = *right_child;
                }
            },

            Node::Leaf { value } => return Ok(*value)
        }
    }
}

pub fn predict_model(model: &XGBoostModel, row: &[f32]) -> Result<f32, String> {
    let base_score = model.base_score;
    let trees = &model.trees;

    let mut score = 0.0;

    for tree in trees {
        score += predict_tree(tree, &row)?;
    }

    Ok(base_score + score)
}

pub fn predict_batch(model: &XGBoostModel, rows: &[Vec<f32>]) -> Result<Vec<f32>, String> {
    let mut outputs = Vec::<f32>::new();

    for row in rows {
        outputs.push(predict_model(model, row)?);
    }

    Ok(outputs)
}

pub fn predict_batch_parallel(model: &XGBoostModel, rows: &[Vec<f32>]) -> Result<Vec<f32>, String> {
    rows.par_iter()
    .map(|row| predict_model(model, row))
    .collect()
}







#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_tree() -> Vec<Node> {
        vec![
            Node::Split {
                feature_index: 0,
                threshold: 4.0,
                left_child: 1,
                right_child: 2,
            },
            Node::Leaf { value: -2.25 },
            Node::Leaf { value: 2.25 },
        ]
    }

    #[test]
    fn predict_tree_goes_right() {
        let nodes = tiny_tree();
        let row = vec![5.0, 2.0];

        let pred = predict_tree(&nodes, &row).unwrap();

        assert_eq!(pred, 2.25);
    }

    #[test]
    fn predict_tree_goes_left() {
        let nodes = tiny_tree();
        let row = vec![1.0, 2.0];

        let pred = predict_tree(&nodes, &row).unwrap();

        assert_eq!(pred, -2.25);
    }

    #[test]
    fn predict_batch_two_rows() {
        let model = XGBoostModel {
            base_score: 22.0,
            trees: vec![tiny_tree()],
        };

        let rows = vec![
            vec![5.0, 2.0],
            vec![1.0, 2.0],
        ];

        let preds = predict_batch(&model, &rows).unwrap();

        assert_eq!(preds, vec![24.25, 19.75]);
    }
}