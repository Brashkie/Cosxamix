//! ¿Cuánto acierta un borrador? (DECISIONES §48)
//!
//! La otra mitad de la cuenta de la especulativa: `measure_verify_cost` dice
//! cuánto cuesta verificar, esto dice cuánto se acepta. Sobre conversaciones
//! que el mismo modelo escribió (`measure_lattice conversar`), en cada
//! posición de las respuestas:
//!
//! - lo que el modelo grande elegiría (el máximo de sus logits);
//! - el borrador de **n-gramas**: se busca el final del texto (3 tokens, si
//!   no 2) más atrás en el mismo texto y se propone lo que vino después. No
//!   cuesta nada, pero no siempre encuentra;
//! - el borrador de un **modelo chico**: el máximo de sus logits, con el
//!   vocabulario entero y recortado a los primeros N ids (la capa de salida
//!   recortada de DECISIONES §49: si el grande elige un token de afuera, el
//!   chico falla).
//!
//! Se cuenta cuántas veces el borrador coincide con el grande. Las
//! conversaciones salieron con temperatura 0,7, así que el texto no es el que
//! el grande elegiría siempre; con el borrador y la verificación en voraz, lo
//! que importa es que el borrador acierte el máximo del grande, que es lo que
//! se mide.
//!
//!     cargo run --release --example measure_draft_acceptance -- \
//!         grande.gguf tokenizer.json chico.gguf conversaciones.txt

use std::path::Path;

use cosxamix::forward::{Cache, Modelo};
use cosxamix::tokenizer_json::TokenizadorJson;

fn maximo(l: &[f32]) -> u32 {
    (0..l.len()).max_by(|a, b| l[*a].total_cmp(&l[*b])).unwrap() as u32
}

/// Lo que viene después de la última vez que apareció el final de `t` (de
/// largo 3, si no 2), sin contar el final mismo.
fn ngrama(t: &[u32]) -> Option<u32> {
    ngrama_de(t, &[3, 2]).map(|(b, _)| b)
}

/// Lo mismo con los largos de `largos`, en orden: el propuesto y con qué
/// largo se encontró.
fn ngrama_de(t: &[u32], largos: &[usize]) -> Option<(u32, usize)> {
    for &n in largos {
        if t.len() <= n {
            continue;
        }
        let fin = &t[t.len() - n..];
        for i in (0..t.len() - n).rev() {
            if &t[i..i + n] == fin {
                return Some((t[i + n], n));
            }
        }
    }
    None
}

/// Los recortes de la capa de salida que se prueban; el último es entera.
const RECORTES: [usize; 5] = [8_000, 16_000, 32_000, 64_000, usize::MAX];

/// El máximo de los logits tras cada token de `ids`, de a uno con la caché,
/// con la salida recortada a cada uno de [`RECORTES`].
fn maximos(m: &Modelo, ids: &[u32]) -> Result<Vec<[u32; 5]>, String> {
    let mut cache = Cache::nuevo(&m.cfg);
    ids.iter()
        .map(|id| {
            m.forward(&[*id], &mut cache)
                .map(|l| RECORTES.map(|n| maximo(&l[..n.min(l.len())])))
        })
        .collect()
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [grande, tok, chico, texto] = a.as_slice() else {
        return Err(
            "uso: measure_draft_acceptance grande.gguf tokenizer.json chico.gguf conversaciones.txt"
                .into(),
        );
    };
    let tok = TokenizadorJson::para_modelo(Path::new(grande), Path::new(tok))?;
    let texto = std::fs::read_to_string(texto).map_err(|e| e.to_string())?;
    let g = Modelo::abrir(Path::new(grande))?;
    // `COSXAMIX_SIN_CHICO`: solo los n-gramas, en la mitad del tiempo.
    let sin_chico = std::env::var_os("COSXAMIX_SIN_CHICO").is_some();
    let c = Modelo::abrir(Path::new(chico))?;
    // Por largo del n-grama (4, 3, 2): (encontró, acertó).
    let mut por_largo = [(0usize, 0usize); 5];
    let inicio = "<|im_start|>assistant\n";

    // (posiciones, el n-grama encontró, el n-grama acertó, el chico acertó)
    let (mut total, mut hay, mut ng) = (0usize, 0usize, 0usize);
    let mut ch = [0usize; 5];
    let t0 = std::time::Instant::now();
    for (n, conv) in texto.split("<|im_start|>system").skip(1).enumerate() {
        let conv = format!("<|im_start|>system{conv}");
        let Some(corte) = conv.find(inicio) else {
            continue;
        };
        let pre = tok.codificar(&conv[..corte + inicio.len()]).len();
        let ids = tok.codificar(&conv);
        let mg = maximos(&g, &ids)?;
        let mc = if sin_chico {
            vec![[0u32; 5]; ids.len()]
        } else {
            maximos(&c, &ids)?
        };
        // La posición `p` predice el token `p + 1`: desde el último del
        // prompt hasta el penúltimo de la respuesta.
        for p in pre - 1..ids.len() - 1 {
            total += 1;
            if let Some(b) = ngrama(&ids[..=p]) {
                hay += 1;
                ng += usize::from(b == mg[p][4]);
            }
            if let Some((b, n)) = ngrama_de(&ids[..=p], &[4, 3, 2]) {
                por_largo[n].0 += 1;
                por_largo[n].1 += usize::from(b == mg[p][4]);
            }
            for (c, m) in ch.iter_mut().zip(mc[p]) {
                *c += usize::from(m == mg[p][4]);
            }
        }
        println!(
            "  {:>2} conversaciones, {total} posiciones, {:.0} s",
            n + 1,
            t0.elapsed().as_secs_f64()
        );
    }
    let pc = |a: usize, b: usize| a as f64 * 100.0 / b.max(1) as f64;
    println!("  en {total} posiciones de las respuestas:");
    println!(
        "  n-gramas: encuentra en el {:.0}%, y ahí acierta el {:.0}%: {:.0}% del total",
        pc(hay, total),
        pc(ng, hay),
        pc(ng, total)
    );
    for n in [4, 3, 2] {
        let (h, a) = por_largo[n];
        println!(
            "  n-grama de {n} (el más largo que encontró): en el {:.1}% de las posiciones, acierta el {:.0}%",
            pc(h, total),
            pc(a, h)
        );
    }
    println!("  modelo chico, por filas de la salida:");
    for (n, c) in RECORTES.iter().zip(ch) {
        let n = if *n == usize::MAX {
            String::from("todas")
        } else {
            n.to_string()
        };
        println!("    {n:>6}: acierta el {:.1}%", pc(c, total));
    }
    Ok(())
}
