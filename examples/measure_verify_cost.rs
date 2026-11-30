//! ¿Cuánto cuesta verificar K tokens de un borrador? (ROADMAP §5, DECISIONES §48)
//!
//! La decodificación especulativa se borró (§10) porque verificar varias
//! posiciones costaba casi lo mismo que generarlas una por una. ROADMAP §5 pide
//! medir eso en el motor propio antes de escribir código: con un contexto ya
//! en caché, el forward de 1, 2, 3, 4, 5, 6 y 8 tokens nuevos.
//!
//! Con el costo medido, imprime cuántos tokens tiene que acertar un borrador
//! gratis (n-gramas del mismo texto) para que valga: verificar `K` borradores
//! son `K + 1` posiciones, y si cada uno se acepta con probabilidad `a`, cada
//! verificación avanza `(1 − a^(K+1)) / (1 − a)` tokens.
//!
//! `forward` devuelve los logits de la última posición, y verificar de verdad
//! pide la capa de salida en las `K + 1`: con `COSXAMIX_TODAS=1` mide con
//! `forward_ultimos`, que la hace en todas (DECISIONES §50).
//!
//!     cargo run --release --example measure_verify_cost
//!     cargo run --release --example measure_verify_cost -- modelo.gguf tokenizer.json

use std::path::Path;
use std::time::Instant;

use cosxamix::forward::{Cache, Modelo};
use cosxamix::tokenizer_json::TokenizadorJson;

fn main() -> Result<(), String> {
    cosxamix::machine_load::antes_de_medir();
    let a: Vec<String> = std::env::args().skip(1).collect();
    let ruta = a
        .first()
        .cloned()
        .unwrap_or_else(|| "modelos/qwen2.5-3b-instruct-q3_k_m.gguf".into());
    let tok_ruta = a
        .get(1)
        .cloned()
        .unwrap_or_else(|| "modelos/tokenizer-3b.json".into());
    let tok = TokenizadorJson::para_modelo(Path::new(&ruta), Path::new(&tok_ruta))?;
    let m = Modelo::abrir(Path::new(&ruta))?;
    let texto = std::fs::read_to_string("README.es.md").map_err(|e| e.to_string())?;
    let ids = tok.codificar(&texto);
    let base = 200;
    let mut cache = Cache::nuevo(&m.cfg);
    m.forward(&ids[..base], &mut cache)?;

    let todas = std::env::var_os("COSXAMIX_TODAS").is_some();
    let mut medir = |k: usize| -> Result<f64, String> {
        let mut v = Vec::new();
        for i in 0..9 {
            cache.truncar(base);
            let t0 = Instant::now();
            if todas {
                m.forward_ultimos(&ids[base + i..base + i + k], &mut cache, k)?;
            } else {
                m.forward(&ids[base + i..base + i + k], &mut cache)?;
            }
            v.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Ok(v[4])
    };
    medir(1)?;
    let uno = medir(1)?;
    println!(
        "  {} con {base} tokens en caché, mediana de 9:",
        Path::new(&ruta).file_name().unwrap().to_string_lossy()
    );
    println!("  K posiciones   ms     contra 1   ms por posición   aceptación para empatar con K−1 borradores");
    for k in [1, 2, 3, 4, 5, 6, 8] {
        let t = if k == 1 { uno } else { medir(k)? };
        let c = t / uno;
        // La aceptación `a` con la que `(1 − a^k) / (1 − a)` iguala a `c`.
        let avance = |a: f64| (1.0 - a.powi(k as i32)) / (1.0 - a);
        let empate = if k == 1 {
            String::from("—")
        } else if avance(0.999) < c {
            String::from("ninguna")
        } else {
            let (mut lo, mut hi) = (0.0, 0.999);
            for _ in 0..50 {
                let mid = (lo + hi) / 2.0;
                if avance(mid) < c {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            format!("{:.0}%", hi * 100.0)
        };
        println!(
            "  {k:>2}         {t:7.1}   {c:5.2}x     {:7.1}           {empate}",
            t / k as f64
        );
    }
    Ok(())
}
