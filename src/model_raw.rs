use serde::{Deserialize};

use crate::node::Node;

#[derive(Deserialize, Debug)]
pub struct TreeRaw{
    pub base_weights: Vec<f32>,
    pub left_children: Vec<i32>,
    pub right_children: Vec<i32>,
    pub split_conditions: Vec<f32>,
    pub split_indices: Vec<usize>,
    pub default_left: Vec<i32>
}

#[derive(Deserialize, Debug)]
pub struct GradientBoosterModelRaw {
    pub trees: Vec<TreeRaw>,
}

#[derive(Deserialize, Debug)]
pub struct GradientBoosterRaw {
    pub model: GradientBoosterModelRaw
}

#[derive(Deserialize, Debug)]
pub struct LearnerRaw {
    pub gradient_booster: GradientBoosterRaw,
    pub learner_model_param: LearnerModelParamRaw
}

#[derive(Deserialize, Debug)]
pub struct ModelRaw {
    pub learner: LearnerRaw
}

#[derive(Deserialize, Debug)]
pub struct LearnerModelParamRaw {
    pub base_score: serde_json::Value,
}


impl TreeRaw {
    pub fn to_nodes(&self) -> Result<Vec<Node>, String> {
        if !self.validation_length() {
            return Err("tree arrays have different lengths".to_string());
        }


        let mut node = Vec::<Node>::new();

        //iterate through every node
        for i in 0..self.left_children.len() {
            if self.left_children[i] == -1 && self.right_children[i] == -1 {
                node.push(
                    Node::Leaf { value: self.base_weights[i] }
                );
            }

            // validate if missing child or has node out of range
            else {
                let left = self.left_children[i];
                let right = self.right_children[i];
                let node_count = self.left_children.len();

                if left < 0 || right < 0 {
                    return Err("Split node has missing child".to_string());
                }

                let left = left as usize;
                let right = right as usize;

                if left >= node_count || right >= node_count {
                    return Err("Split node child index out of range".to_string());
                }

                node.push(Node::Split { 
                    feature_index: self.split_indices[i], 
                    threshold: self.split_conditions[i], 
                    left_child: left,
                    right_child: right
                })

            }
        }

        Ok(node)
    }

    // all indicies has to have the same length
    fn validation_length(&self) -> bool {
        self.left_children.len() == self.right_children.len() &&
        self.left_children.len() == self.split_conditions.len() &&
        self.left_children.len() == self.split_indices.len() &&
        self.left_children.len() == self.base_weights.len()
    }
}



pub fn parse_base_score(raw: &LearnerModelParamRaw) -> Result<f32, String> {
    match &raw.base_score {
        serde_json::Value::Array(values) => {
            values[0]
            .as_f64()
            .map(|v| v as f32)
            .ok_or("invalid base_score array".to_string())
        }

        serde_json::Value::String(s) => {
            let values: Vec<f32> =
                serde_json::from_str(s)
                .map_err(|e|e.to_string())?;

            values
                .get(0)
                .copied()
                .ok_or("empty base_score string array".to_string())
        }

        _ => Err("unsupported base_score format".to_string())
    }
}