// SPDX-License-Identifier: GPL-3.0-or-later
//! ¿Cuánto se pierde con los puntos de v12 en menos bits? (DECISIONES §67)
//!
//! Las dos tablas de `codebook::par_12` (4.096 puntos de 8 en i8) pesan 32 KB
//! cada una, y juntas no caben en la L1 (§66). Con puntos de 4 bits serían
//! 16 KB cada una. Acá se mide solo la calidad: los mismos diccionarios
//! llevados a grillas de 4, 5 y 6 bits por coordenada (con la coordenada más
//! grande recortada a una fracción del máximo), con el error relativo de la
//! criba de la §60 —24 bits por grupo, dos escalas por bloque, sin la
//! Hessiana— sobre gaussianas y matrices reales giradas del 0,5B.
//!
//!     cargo run --release --example measure_v12_points

use std::path::Path;

use rayon::prelude::*;

use cosxamix::codebook::{self, Diccionario};
use cosxamix::gguf::{Gguf, Pesos};
use cosxamix::lattice;
use cosxamix::quant::descuantizar;

/// Los puntos en una grilla de `bits` con signo: el paso es `recorte · máximo
/// / (2^(bits−1) − 1)`, y lo que pasa del tope se recorta.
fn en_bits(d: &Diccionario, bits: u32, recorte: f32) -> Diccionario {
    let puntos = d.puntos();
    let tope = puntos.iter().flatten().fold(0f32, |a, b| a.max(b.abs()));
    let n = ((1 << (bits - 1)) - 1) as f32;
    let paso = recorte * tope / n;
    let p: Vec<[f32; 8]> = puntos
        .iter()
        .map(|p| p.map(|v| (v / paso).round().clamp(-n, n) * paso))
        .collect();
    Diccionario::de_puntos(&p)
}

/// Los puntos distintos que quedan (al redondear, algunos se juntan).
fn distintos(d: &Diccionario) -> usize {
    let mut v: Vec<[u32; 8]> = d.puntos().iter().map(|p| p.map(f32::to_bits)).collect();
    v.sort_unstable();
    v.dedup();
    v.len()
}

fn dos_etapas(a: &Diccionario, b: &Diccionario, x: &mut [f32]) {
    let s1 = a.escala(x);
    if s1 == 0.0 {
        x.fill(0.0);
        return;
    }
    let (grupos, _) = x.as_chunks_mut::<8>();
    let mut r: Vec<f32> = Vec::with_capacity(grupos.len() * 8);
    for g in grupos.iter_mut() {
        let q = a.grupo(g, s1);
        for l in 0..8 {
            r.push(g[l] - q[l]);
            g[l] = q[l];
        }
    }
    let s2 = b.escala(&r);
    let (gr, _) = r.as_chunks::<8>();
    for (g, res) in grupos.iter_mut().zip(gr) {
        if s2 != 0.0 {
            let q2 = b.grupo(res, s2);
            for l in 0..8 {
                g[l] += q2[l];
            }
        }
    }
}

fn error(w: &[f32], b: usize, a: &Diccionario, c: &Diccionario) -> f64 {
    let mut q = w.to_vec();
    q.par_chunks_mut(b).for_each(|x| dos_etapas(a, c, x));
    let num: f64 = w
        .iter()
        .zip(&q)
        .map(|(a, b)| ((a - b) as f64).powi(2))
        .sum();
    num / w.iter().map(|a| (*a as f64).powi(2)).sum::<f64>()
}

fn main() -> Result<(), String> {
    let mut datos: Vec<(String, Vec<f32>, usize)> = vec![(
        "gaussianas".into(),
        codebook::gaussianas(1 << 16, 0x6A55)
            .into_iter()
            .flatten()
            .collect(),
        256,
    )];
    let ruta = Path::new("modelos/qwen2.5-0.5b-instruct-fp16.gguf");
    let g = Gguf::abrir(ruta)?;
    let mapa = Pesos::abrir(&g, ruta)?;
    for nombre in [
        "blk.3.attn_v.weight",
        "blk.10.ffn_gate.weight",
        "blk.10.ffn_down.weight",
    ] {
        let info = g.tensor(nombre).ok_or("falta una matriz")?;
        let k = info.dims[0] as usize;
        let mut w = vec![0f32; info.elementos()];
        descuantizar(info.tipo, mapa.de(info)?, &mut w)?;
        w.truncate(k * 384);
        let b = lattice::bloque_para(k);
        lattice::girar(&mut w, b, &lattice::signos(b));
        datos.push((nombre.into(), w, b));
    }

    let (a, c) = codebook::par_12();
    let mut variantes: Vec<(String, Diccionario, Diccionario)> =
        vec![("i8 (el formato de hoy)".into(), a.clone(), c.clone())];
    for bits in [6, 5, 4] {
        for recorte in [1.0f32, 0.75, 0.5] {
            variantes.push((
                format!("{bits} bits, recorte {recorte}"),
                en_bits(a, bits, recorte),
                en_bits(c, bits, recorte),
            ));
        }
    }
    print!("\n  {:<24}{:>12}", "puntos", "distintos");
    for (nombre, _, _) in &datos {
        print!("{:>24}", nombre);
    }
    println!();
    for (nombre, a, c) in &variantes {
        print!(
            "  {nombre:<24}{:>12}",
            format!("{} + {}", distintos(a), distintos(c))
        );
        for (_, w, b) in &datos {
            print!("{:>24.4}", error(w, *b, a, c));
        }
        println!();
    }
    Ok(())
}
