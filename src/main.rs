use serde_json::Value;
use std::fs::read_to_string;

#[derive(Debug)]
struct Config {
    n_embd: usize,
    n_layer: usize,
    n_head: usize,
    n_positions: usize,
    vocab_size: usize,
    layer_norm_epsilon: f32,
    activation_function: String,
    eos_token_id: usize,
}

fn load_from_config(path: &str) -> Config {
    let text = read_to_string(path).expect("Unable to read file");
    let config: Value = serde_json::from_str(&text).expect("Unable to parse json");

    Config {
        n_embd: config["n_embd"].as_u64().expect("n_embd is missing") as usize,
        n_layer: config["n_layer"].as_u64().expect("n_layer is missing") as usize,
        n_head: config["n_head"].as_u64().expect("n_head is missing") as usize,
        n_positions: config["n_positions"]
            .as_u64()
            .expect("n_positions is missing") as usize,
        vocab_size: config["vocab_size"]
            .as_u64()
            .expect("vocab_size is missing") as usize,
        layer_norm_epsilon: config["layer_norm_epsilon"]
            .as_f64()
            .expect("layer_norm_epsilon is missing") as f32,
        activation_function: config["activation_function"]
            .as_str()
            .expect("activation_function is missing")
            .to_string(),
        eos_token_id: config["eos_token_id"]
            .as_u64()
            .expect("eos_token_id is missing") as usize,
    }
}

fn main() {
    let cfg_file_path = "models/gpt2/config.json";
    let cfg = load_from_config(cfg_file_path);

    println!("{:?}", cfg);
}
