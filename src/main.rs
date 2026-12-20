use safetensors::SafeTensors;
use serde_json::Value;
use std::fs::{read, read_to_string};
use tokenizers::Tokenizer;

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

fn read_weights_file(path: &str) -> Vec<u8> {
    read(path).expect("Unable to read weights file")
}

fn inspect_weights(bytes: &[u8]) {
    let tensors = SafeTensors::deserialize(bytes).expect("Unable to deserialize tensors");
    println!("Number of tensors {}", tensors.len());

    let mut names = tensors.names();
    names.sort();

    // for name in &names { // list gets consumed ownership rule 1
    //     println!("{}", name);
    // }

    let mut total_parameters: usize = 0;

    for name in names {
        let view = tensors.tensor(name).expect("tensor is missing");
        let shape = view.shape();

        let count: usize = shape.iter().product();

        println!("{:<28} {:?} {:?}", name, view.dtype(), shape);

        // skip causal masks
        if name.ends_with(".attn.bias") {
            continue;
        }

        total_parameters += count;
    }

    println!("Total parameters: {}", total_parameters);
}
fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    let mut values = Vec::with_capacity(bytes.len() / 4);

    for chunk in bytes.chunks_exact(4) {
        let four: [u8; 4] = chunk.try_into().expect("chunk not of size 4");
        values.push(f32::from_le_bytes(four));
    }
    values
}

fn load_tensors(tensors: &SafeTensors, name: &str) -> (Vec<f32>, Vec<usize>) {
    let view = tensors.tensor(name).expect("tensor is missing");
    let values = bytes_to_f32(view.data());
    let shape = view.shape().to_vec();

    (values, shape)
}

fn load_tokenizer(path: &str) -> Tokenizer {
    Tokenizer::from_file(path).expect("unable to load tokenizer file")
}

fn encode(text: &str, tokenizer: &Tokenizer) -> Vec<u32> {
    let encoding = tokenizer
        .encode(text, false)
        .expect("unable to encode text");
    encoding.get_ids().to_vec()
}

fn main() {
    let cfg_file_path = "models/gpt2/config.json";
    let _cfg = load_from_config(cfg_file_path);

    // println!("{:?}", cfg);

    let weights_file_path = "models/gpt2/model.safetensors";
    let weights_bytes = read_weights_file(weights_file_path);

    inspect_weights(&weights_bytes);

    let tensors = SafeTensors::deserialize(&weights_bytes).expect("Unable to deserialize tensors");

    let (wte, shape) = load_tensors(&tensors, "wte.weight");
    println!("wte shape: {:?}, number of values: {}", shape, wte.len());
    println!("first value: {}", wte[0]);

    // let n_embd = shape[1];
    // let row = 15496;
    // let start = row * n_embd;
    // println!("row {} starts with: {:?}", row, &wte[start..start + 5]);

    let tokenizer = load_tokenizer("models/gpt2/tokenizer.json");
    let prompts = ["How are you?", "What's up", "I am happy"];

    for prompt in prompts {
        let ids = encode(prompt, &tokenizer);
        println!("{} -> {:?}", prompt, ids);
    }
}
