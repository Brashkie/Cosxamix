//! Unigram con Viterbi contra el BPE propio, al mismo tamaño de vocabulario.
//!
//! Tres tokenizadores por tamaño, todos entrenados con el mismo texto y
//! medidos sobre el que no vieron:
//!
//! - **BPE**: el propio (DECISIONES §19), fusiones en orden;
//! - **BPE + Viterbi**: el mismo vocabulario, con una probabilidad por pieza
//!   estimada por EM y cada palabra partida por Viterbi. Separa el efecto de
//!   partir mejor del de tener otro vocabulario;
//! - **unigram**: vocabulario y probabilidades propios (`src/unigram.rs`).
//!
//! Dos corpus: el Quijote, cortado como en `train_daiss` (el 10% final de
//! prueba), y los `.md` del proyecto (el 20% final).
//!
//!     cargo run --release --example measure_unigram

use std::time::Instant;

use cosxamix::tokenizer::{Bpe, BASE};
use cosxamix::unigram::Unigram;

fn cuerpo(t: &str) -> &str {
    let desde = t
        .find("*** START OF")
        .and_then(|i| t[i..].find('\n').map(|j| i + j + 1))
        .unwrap_or(0);
    let hasta = t.find("*** END OF").unwrap_or(t.len());
    &t[desde..hasta]
}

fn documentos() -> String {
    let mut t = String::new();
    let mut rutas: Vec<_> = std::fs::read_dir(".")
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|r| r.extension().is_some_and(|e| e == "md"))
        .collect();
    rutas.sort();
    for r in rutas {
        if let Ok(s) = std::fs::read_to_string(&r) {
            t.push_str(&s.replace("\r\n", "\n"));
            t.push('\n');
        }
    }
    t
}

/// El mismo vocabulario con cada pieza a `-100 + log p / 1000`: Viterbi da
/// la partición con menos tokens, y entre las que empatan, la más probable.
fn menos_tokens(u: &Unigram) -> Unigram {
    let n = u.tamano() as u32;
    let piezas = (0..n).map(|i| u.pieza(i).unwrap().to_vec()).collect();
    let logp = (0..n)
        .map(|i| -100.0 + u.logp(i).unwrap() / 1000.0)
        .collect();
    Unigram::de_piezas(piezas, logp).unwrap()
}

fn medir(nombre: &str, entreno: &str, prueba: &str) {
    println!(
        "\n  {nombre}: {} KB para entrenar, {} KB de prueba",
        entreno.len() >> 10,
        prueba.len() >> 10
    );
    println!(
        "  {:<8}{:<16}{:>9}{:>13}{:>10}{:>12}",
        "vocab", "tokenizador", "tokens", "bytes/token", "entrenar", "codificar"
    );
    let bytes = prueba.len() as f64;
    let tamanos: Vec<usize> = std::env::var("COSXAMIX_TAMANOS")
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_else(|| vec![1024, 4096, 8192]);
    for &v in &tamanos {
        let fila = |t: &str, n: usize, s_entrenar: f64, ms_codificar: f64| {
            println!(
                "  {v:<8}{t:<16}{n:>9}{:>13.3}{s_entrenar:>9.1}s{ms_codificar:>10.1}ms",
                bytes / n as f64
            )
        };
        let t0 = Instant::now();
        let bpe = Bpe::entrenar(entreno, v);
        let s_bpe = t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let n = bpe.codificar(prueba).len();
        fila("BPE", n, s_bpe, t0.elapsed().as_secs_f64() * 1e3);

        let piezas: Vec<Vec<u8>> = (0..bpe.tamano() as u32)
            .map(|i| bpe.pieza(i).unwrap().to_vec())
            .collect();
        assert!((0..BASE).all(|b| piezas[b] == [b as u8]));
        let t0 = Instant::now();
        let bv = Unigram::reestimar(piezas, entreno, 4).unwrap();
        let s = t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let ids = bv.codificar(prueba);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(bv.decodificar(&ids).unwrap(), prueba);
        fila("BPE + Viterbi", ids.len(), s_bpe + s, ms);
        fila(
            "  menos tokens",
            menos_tokens(&bv).codificar(prueba).len(),
            0.0,
            0.0,
        );

        let t0 = Instant::now();
        let u = Unigram::entrenar(entreno, bpe.tamano());
        let s = t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let ids = u.codificar(prueba);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(u.decodificar(&ids).unwrap(), prueba);
        fila("unigram", ids.len(), s, ms);
        fila(
            "  menos tokens",
            menos_tokens(&u).codificar(prueba).len(),
            0.0,
            0.0,
        );
        if let Ok(dir) = std::env::var("COSXAMIX_GUARDAR") {
            let r = std::path::Path::new(&dir).join(format!("{nombre}-{}.unigram", u.tamano()));
            u.guardar(&r).unwrap();
        }
    }
}

fn main() -> Result<(), String> {
    cosxamix::machine_load::antes_de_medir();
    let q = std::fs::read("modelos/corpus/quijote.txt").map_err(|e| e.to_string())?;
    let q = String::from_utf8_lossy(&q).replace("\r\n", "\n");
    let q = cuerpo(&q);
    let corte = q[..q.len() / 10 * 9].rfind('\n').unwrap_or(0) + 1;
    medir("quijote", &q[..corte], &q[corte..]);

    let d = documentos();
    let corte = d[..d.len() / 5 * 4].rfind('\n').unwrap_or(0) + 1;
    medir("documentos", &d[..corte], &d[corte..]);
    Ok(())
}
