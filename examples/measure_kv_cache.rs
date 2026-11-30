//! El caché de claves y valores en Q8_0 contra f16 (DECISIONES §53).
//!
//! Tres cachés avanzan juntas sobre el mismo texto: 64 tokens de una vez,
//! como el prefill de un system prompt, y después de a 8, el camino del
//! decode, que lee el caché sin pasarlo a f32. Una en f16, de referencia;
//! otra con solo los valores en Q8_0; otra con claves y valores en Q8_0. En
//! cada posición, la KL de cada una contra la de f16, y si el máximo
//! coincide. Al final, lo que ocupa cada caché y el decode de un token con
//! todo ese contexto (mediana de 9), alternando los formatos.
//!
//!     cargo run --release --example measure_kv_cache
//!     cargo run --release --example measure_kv_cache -- modelo.gguf tokenizer.json texto.txt tokens

use std::path::Path;
use std::time::Instant;

use cosxamix::forward::{Cache, FormatoKv, Modelo};
use cosxamix::tokenizer_json::TokenizadorJson;

/// log-softmax de una fila de logits.
fn log_probs(l: &[f32]) -> Vec<f64> {
    let m = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let z: f64 = l.iter().map(|x| (*x as f64 - m).exp()).sum::<f64>().ln() + m;
    l.iter().map(|x| *x as f64 - z).collect()
}

fn maximo(l: &[f32]) -> usize {
    (0..l.len()).max_by(|a, b| l[*a].total_cmp(&l[*b])).unwrap()
}

const FORMATOS: [(FormatoKv, &str); 3] = [
    (FormatoKv::F16, "f16"),
    (FormatoKv::ValoresQ8, "valores en Q8_0"),
    (FormatoKv::Q8, "claves y valores en Q8_0"),
];

fn main() -> Result<(), String> {
    cosxamix::machine_load::antes_de_medir();
    let a: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize, d: &str| a.get(i).cloned().unwrap_or_else(|| d.into());
    let ruta = arg(0, "modelos/qwen2.5-3b-instruct-q3_k_m.gguf");
    let tok = arg(1, "modelos/tokenizer-3b.json");
    let texto = arg(2, "modelos/corpus/chat-3b.txt");
    let n: usize = arg(3, "1024").parse().map_err(|_| "tokens: un número")?;
    let tok = TokenizadorJson::para_modelo(Path::new(&ruta), Path::new(&tok))?;
    let texto = std::fs::read_to_string(&texto).map_err(|e| e.to_string())?;
    let ids = tok.codificar(&texto);
    let ids = &ids[..n.min(ids.len())];
    let m = Modelo::abrir(Path::new(&ruta))?;
    let vocab = m.cfg.vocab;

    let mut caches: Vec<Cache> = FORMATOS
        .iter()
        .map(|(f, _)| Cache::nuevo_con(&m.cfg, *f))
        .collect();
    if caches[2].formato() != FormatoKv::Q8 {
        return Err("este modelo no admite el caché en Q8_0 (cabezas no múltiplo de 32)".into());
    }

    // Por formato: (suma de KL, peor KL, máximos iguales).
    let mut cuentas = [(0f64, 0f64, 0usize); 3];
    let mut posiciones = 0usize;
    let t0 = Instant::now();
    // El primero, de 64 de una vez, como el prefill de un system prompt: es
    // de donde sale la escala por canal de las claves. Después, de a 8.
    // `COSXAMIX_PRIMERO` lo cambia: con 16, un prompt corto.
    let primero = std::env::var("COSXAMIX_PRIMERO")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64usize)
        .min(ids.len());
    let tramos = std::iter::once(&ids[..primero]).chain(ids[primero..].chunks(8));
    for tramo in tramos {
        let logits: Vec<Vec<f32>> = caches
            .iter_mut()
            .map(|c| m.forward_ultimos(tramo, c, tramo.len()))
            .collect::<Result<_, _>>()?;
        for p in 0..tramo.len() {
            let fila = |i: usize| &logits[i][p * vocab..(p + 1) * vocab];
            let ref_ = log_probs(fila(0));
            for (i, c) in cuentas.iter_mut().enumerate().skip(1) {
                let l = log_probs(fila(i));
                let k: f64 = ref_.iter().zip(&l).map(|(p, q)| p.exp() * (p - q)).sum();
                c.0 += k;
                c.1 = c.1.max(k);
                c.2 += usize::from(maximo(fila(0)) == maximo(fila(i)));
            }
            posiciones += 1;
        }
    }
    println!(
        "  {} ({} capas, {} cabezas de kv de {}), {posiciones} posiciones en {:.0} s",
        Path::new(&ruta).file_name().unwrap().to_string_lossy(),
        m.cfg.capas,
        m.cfg.cabezas_kv,
        m.cfg.dim_cabeza(),
        t0.elapsed().as_secs_f64()
    );
    let largo = caches[0].largo();
    for (i, (_, nombre)) in FORMATOS.iter().enumerate() {
        let kb = caches[i].bytes() as f64 / 1024.0 / largo as f64;
        if i == 0 {
            println!("  {nombre:<26} {kb:5.1} KB por token");
        } else {
            let (s, peor, iguales) = cuentas[i];
            println!(
                "  {nombre:<26} {kb:5.1} KB por token  KL {:.5} de media, {:.4} la peor; máximo igual en el {:.2}%",
                s / posiciones as f64,
                peor,
                iguales as f64 * 100.0 / posiciones as f64
            );
        }
    }

    // El decode de un token con todo el contexto, alternando los formatos.
    let siguiente = [ids[ids.len() - 1]];
    let mut tiempos = vec![Vec::new(); FORMATOS.len()];
    for _ in 0..9 {
        for (i, c) in caches.iter_mut().enumerate() {
            let t0 = Instant::now();
            m.forward(&siguiente, c)?;
            tiempos[i].push(t0.elapsed().as_secs_f64() * 1e3);
            c.truncar(largo);
        }
    }
    let ms: Vec<String> = tiempos
        .iter_mut()
        .zip(FORMATOS)
        .map(|(t, (_, nombre))| {
            t.sort_by(f64::total_cmp);
            format!("{nombre} {:.1} ms", t[4])
        })
        .collect();
    println!("  decode con {largo} tokens de contexto: {}", ms.join(", "));
    Ok(())
}
