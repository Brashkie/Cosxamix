//! ¿Cuánto del token del borrador se va en la capa de salida? (DECISIONES §49)
//!
//! El 0,5B de Qwen2.5 acierta el 76% de lo que elegiría el 3B, pero cuesta
//! 0,58 de un token del 3B (§48). Su capa de salida tiene 151.936 filas de 896:
//! la cuarta parte de sus parámetros. Un borrador no necesita todo el
//! vocabulario —si el 3B elige un token que el borrador no tiene, el borrador
//! falla y la verificación corrige—, así que se puede recortar.
//!
//! Mide, con el modelo ya cargado y la máquina libre:
//!
//! - el forward de un token con 200 en caché, entero;
//! - la capa de salida sola, completa y con las primeras N filas;
//! - qué parte de los tokens de las respuestas (`chat-3b.txt`, escritas por
//!   el 3B) tiene un id menor que N. En el BPE de Qwen el id sigue el orden
//!   de las fusiones, que es el de la frecuencia en su corpus: recortar por id
//!   es el recorte más simple, sin elegir tokens a mano.
//!
//! Uso:
//!
//!     cargo run --release --example measure_output_cost
//!     cargo run --release --example measure_output_cost -- chico.gguf tokenizer.json conversaciones.txt

use std::path::Path;
use std::time::Instant;

use cosxamix::forward::{Cache, Modelo};
use cosxamix::gguf::{Gguf, Pesos};
use cosxamix::tokenizer_json::TokenizadorJson;

fn mediana(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn main() -> Result<(), String> {
    cosxamix::machine_load::antes_de_medir();
    let a: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize, d: &str| a.get(i).cloned().unwrap_or_else(|| d.into());
    let ruta = arg(0, "modelos/qwen2.5-0.5b-instruct-q4_k_m.gguf");
    let tok = arg(1, "modelos/tokenizer.json");
    let conv = arg(2, "modelos/corpus/chat-3b.txt");
    let tok = TokenizadorJson::para_modelo(Path::new(&ruta), Path::new(&tok))?;

    // ── el forward entero ───────────────────────────────────────────────
    let m = Modelo::abrir(Path::new(&ruta))?;
    let texto = std::fs::read_to_string("README.es.md").map_err(|e| e.to_string())?;
    let ids = tok.codificar(&texto);
    let base = 200;
    let mut cache = Cache::nuevo(&m.cfg);
    m.forward(&ids[..base], &mut cache)?;
    let mut v = Vec::new();
    for i in 0..21 {
        cache.truncar(base);
        let t0 = Instant::now();
        m.forward(&ids[base + i..base + i + 1], &mut cache)?;
        v.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let entero = mediana(v[1..].to_vec());

    // ── la capa de salida sola ──────────────────────────────────────────
    let g = Gguf::abrir(Path::new(&ruta))?;
    let pesos = Pesos::abrir(&g, Path::new(&ruta))?;
    let info = g
        .tensor("output.weight")
        .or_else(|| g.tensor("token_embd.weight"))
        .ok_or("no hay capa de salida")?
        .clone();
    let (k, n) = (info.dims[0] as usize, info.dims[1] as usize);
    let bytes = pesos.de(&info)?;
    let bytes_fila = bytes.len() / n;
    // La entrada: el estado final de verdad no importa para el tiempo.
    let x: Vec<f32> = (0..k)
        .map(|i| ((i * 7919) % 101) as f32 / 50.0 - 1.0)
        .collect();
    let salida = |filas: usize| -> Result<f64, String> {
        let mut d = vec![0f32; filas];
        let w = &bytes[..filas * bytes_fila];
        let mut v = Vec::new();
        for _ in 0..31 {
            let t0 = Instant::now();
            cosxamix::ops::matmul_auto((1, k, filas), &x, w, info.tipo, &mut d)?;
            v.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(mediana(v[1..].to_vec()))
    };
    let completa = salida(n)?;

    // ── cobertura por id en las respuestas ──────────────────────────────
    let conv = std::fs::read_to_string(&conv).map_err(|e| e.to_string())?;
    let mut resp: Vec<u32> = Vec::new();
    for trozo in conv.split("<|im_start|>assistant\n").skip(1) {
        let fin = trozo.find("<|im_end|>").unwrap_or(trozo.len());
        resp.extend(tok.codificar(&trozo[..fin]));
    }

    println!(
        "  {} ({:?}, salida {k} × {n}), 200 tokens en caché, medianas:",
        Path::new(&ruta).file_name().unwrap().to_string_lossy(),
        info.tipo
    );
    println!(
        "  forward de un token: {entero:.1} ms; la salida completa: {completa:.2} ms ({:.0}%)",
        completa * 100.0 / entero
    );
    println!("  filas     salida ms   forward ms   contra el entero   respuestas con id < filas");
    for filas in [4_000, 8_000, 16_000, 32_000, 64_000, n] {
        let filas = filas.min(n);
        let s = salida(filas)?;
        let f = entero - completa + s;
        let dentro = resp.iter().filter(|t| (**t as usize) < filas).count();
        println!(
            "  {filas:>7}   {s:8.2}    {f:8.1}      {:5.2}x            {:5.1}%",
            f / entero,
            dentro as f64 * 100.0 / resp.len().max(1) as f64
        );
    }
    println!("  ({} tokens de respuesta)", resp.len());
    Ok(())
}
