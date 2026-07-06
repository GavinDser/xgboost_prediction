use crate::model_raw::ModelRaw;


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
    let base_score = raw.learner.learner_model_param.base_score[0];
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