use rayon::prelude::*;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::time::Instant;
use tfhe::boolean::parameters::PARAMETERS_ERROR_PROB_2_POW_MINUS_165;
use tfhe::boolean::parameters::{BooleanParameters, GlweDimension, LweDimension, PolynomialSize};
use tfhe::boolean::prelude::*;

const MATCHED_PARAMETERS: BooleanParameters = BooleanParameters {
    lwe_dimension: LweDimension(1152), glwe_dimension: GlweDimension(1),
    polynomial_size: PolynomialSize(2048),
    ..PARAMETERS_ERROR_PROB_2_POW_MINUS_165
};

fn emit(value: Value) {
    println!("{value}");
    io::stdout().flush().unwrap();
}

fn bits(value: &Value, name: &str) -> Vec<bool> {
    value[name].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect()
}

fn main() {
    let pool4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let pool8 = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    let start = Instant::now();
    let client = ClientKey::new(&MATCHED_PARAMETERS);
    let server = ServerKey::new(&client);
    emit(json!({"tfhe_rs_version": "1.8.1", "keygen_ms": start.elapsed().as_secs_f64() * 1000.0,
        "parameters": MATCHED_PARAMETERS, "worker_counts": [1, 4, 8]}));
    let mut plain: Vec<Vec<bool>> = Vec::new();
    let mut encrypted: Vec<Vec<Ciphertext>> = Vec::new();
    for line in io::stdin().lock().lines() {
        let request: Value = serde_json::from_str(&line.unwrap()).unwrap();
        if request["op"] == "prepare" {
            plain = ["lhs", "rhs", "exempt"].iter().map(|name| bits(&request, name)).collect();
            assert!(!plain[0].is_empty() && plain.iter().all(|v| v.len() == plain[0].len()));
            let start = Instant::now();
            encrypted = plain.iter().map(|values| values.iter().map(|&v| client.encrypt(v)).collect()).collect();
            emit(json!({"encryption_ms": start.elapsed().as_secs_f64() * 1000.0}));
            continue;
        }
        let workload = request["workload"].as_str().unwrap();
        let depth = request["depth"].as_u64().unwrap() as usize;
        let evaluate = |i: usize| match workload {
            "nand" => server.nand(&encrypted[0][i], &encrypted[1][i]),
            "eligibility" => server.or(&server.and(&encrypted[0][i], &encrypted[1][i]), &encrypted[2][i]),
            "chain" => {
                assert!(depth > 0);
                let mut out = server.nand(&encrypted[0][i], &encrypted[1][i]);
                for _ in 1..depth { out = server.nand(&out, &encrypted[1][i]); }
                out
            }
            _ => panic!("Unknown workload"),
        };
        let workers = request["threads"].as_u64().unwrap();
        let start = Instant::now();
        let outputs: Vec<Ciphertext> = match workers {
            1 => (0..plain[0].len()).map(evaluate).collect(),
            4 => pool4.install(|| (0..plain[0].len()).into_par_iter().map(evaluate).collect()),
            8 => pool8.install(|| (0..plain[0].len()).into_par_iter().map(evaluate).collect()),
            _ => panic!("Expected one, four, or eight CPU workers"),
        };
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        let decrypt_start = Instant::now();
        for (i, out) in outputs.iter().enumerate() {
            let expected = match workload {
                "nand" => !(plain[0][i] && plain[1][i]),
                "eligibility" => (plain[0][i] && plain[1][i]) || plain[2][i],
                "chain" => (0..depth).fold(plain[0][i], |v, _| !(v && plain[1][i])),
                _ => unreachable!(),
            };
            assert_eq!(client.decrypt(out), expected);
        }
        emit(json!({"elapsed_ms": elapsed_ms, "correctness": "passed", "workers": workers,
            "decryption_ms": decrypt_start.elapsed().as_secs_f64() * 1000.0}));
    }
}
