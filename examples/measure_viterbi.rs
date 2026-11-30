//! El Viterbi del unigram en cada lenguaje (DECISIONES §57): el de `HashMap`
//! de `src/unigram.rs` contra el trie en Rust, C y Zig.
//!
//! Un unigram de 8.192 entrenado con el 90% del Quijote; se codifica el 10%
//! que no vio, palabra por palabra y sin recordar ninguna, que es donde se ve
//! el Viterbi. Mediana de 7. Comprueba que todas den los mismos tokens.
//!
//!     cargo run --release --features zig,c --example measure_viterbi

use std::time::Instant;

use cosxamix::unigram::Unigram;
use cosxamix::viterbi::{disponibles, Copia};

fn main() -> Result<(), String> {
    cosxamix::machine_load::antes_de_medir();
    let q = std::fs::read("modelos/corpus/quijote.txt").map_err(|e| e.to_string())?;
    let q = String::from_utf8_lossy(&q).replace("\r\n", "\n");
    let corte = q[..q.len() / 10 * 9].rfind('\n').unwrap_or(0) + 1;
    let (entreno, prueba) = q.split_at(corte);
    let u = Unigram::entrenar(entreno, 8192);
    let t0 = Instant::now();
    let t = u.trie();
    println!(
        "  unigram de {} piezas; trie de {} nodos en {:.1} ms; {} KB de prueba",
        u.tamano(),
        t.nodos(),
        t0.elapsed().as_secs_f64() * 1e3,
        prueba.len() >> 10
    );
    let referencia = u.codificar_con(Copia::Hash, &t, prueba);
    let mut base = 0.0;
    for copia in disponibles() {
        let mut ms: Vec<f64> = (0..7)
            .map(|_| {
                let t0 = Instant::now();
                let ids = u.codificar_con(copia, &t, prueba);
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                assert_eq!(ids, referencia, "{copia:?} no da los mismos tokens");
                ms
            })
            .collect();
        ms.sort_by(f64::total_cmp);
        let m = ms[3];
        if copia == Copia::Hash {
            base = m;
        }
        println!(
            "  {:<6}{m:>8.2} ms{:>8.1} MB/s{:>7.2}x",
            format!("{copia:?}"),
            prueba.len() as f64 / m / 1e3,
            base / m
        );
    }
    Ok(())
}
