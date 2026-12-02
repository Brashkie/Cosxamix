//! ¿Los diccionarios de 12 bits pierden en las colas? (DECISIONES §64)
//!
//! La §60 dejó una hipótesis sin medir: con la Hessiana, dos diccionarios de
//! 4.096 puntos dejan el mismo error medio de la salida que E8 residual en
//! las raíces, y aun así un 13-15% más de KL; quizás porque cubren peor los
//! grupos grandes, que son pocos y pesan más en la KL que en el error medio.
//!
//! Acá, sin la Hessiana y con los mismos 24 bits por grupo, el error
//! relativo de los pesos en todos los grupos y **solo en el 1% de norma más
//! grande** (las colas), para:
//!
//! - E8 residual en las raíces (16 + 8), la referencia;
//! - el par de hoy (`codebook::par_12`, Lloyd sobre gaussianas);
//! - Lloyd con cada muestra pesando `‖x‖²` (`codebook::lloyd_con_peso`);
//! - las dos etapas entrenadas juntas (`codebook::par_conjunto`);
//! - Lloyd sobre pesos reales del 0,5B (sin las capas de prueba).
//!
//! Se corre así:
//!
//!     cargo run --release --example measure_codebook_tails
//!     cargo run --release --example measure_codebook_tails -- modelo-f16.gguf

use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;

use cosxamix::codebook::{self, Diccionario};
use cosxamix::gguf::{Gguf, Pesos};
use cosxamix::lattice;
use cosxamix::quant::descuantizar;

struct Datos {
    nombre: String,
    w: Vec<f32>,
    b: usize,
}

type Esquema<'a> = Box<dyn Fn(&mut [f32]) + Sync + 'a>;

fn e8r3(x: &mut [f32]) {
    let s1 = lattice::escala_e8_als(x, lattice::BOLA, &lattice::ESCALA_E8_GRANDE, 3);
    if s1 == 0.0 {
        x.fill(0.0);
        return;
    }
    let mut r = x.to_vec();
    let (grupos, _) = r.as_chunks_mut::<8>();
    for g in grupos.iter_mut() {
        let q = lattice::grupo_e8(g, s1);
        for l in 0..8 {
            g[l] -= q[l];
        }
    }
    let s2 = lattice::escala_e8_als(&r, lattice::BOLA_RAICES, &lattice::ESCALA_E8_RAICES, 3);
    let (gx, _) = x.as_chunks_mut::<8>();
    let (gr, _) = r.as_chunks::<8>();
    for (g, res) in gx.iter_mut().zip(gr) {
        let q2 = if s2 == 0.0 {
            [0.0; 8]
        } else {
            lattice::grupo_e8_en(res, s2, lattice::BOLA_RAICES)
        };
        for l in 0..8 {
            g[l] = g[l] - res[l] + q2[l];
        }
    }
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

/// El error relativo en todos los grupos y en el 1% de norma más grande.
fn errores(d: &Datos, esquema: &Esquema) -> (f64, f64) {
    let mut q = d.w.clone();
    q.par_chunks_mut(d.b).for_each(esquema);
    let (gw, _) = d.w.as_chunks::<8>();
    let (gq, _) = q.as_chunks::<8>();
    let mut por_grupo: Vec<(f64, f64)> = gw
        .iter()
        .zip(gq)
        .map(|(a, b)| {
            let n: f64 = a.iter().map(|v| (*v as f64).powi(2)).sum();
            let e: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
            (n, e)
        })
        .collect();
    let total =
        por_grupo.iter().map(|p| p.1).sum::<f64>() / por_grupo.iter().map(|p| p.0).sum::<f64>();
    por_grupo.sort_by(|a, b| b.0.total_cmp(&a.0));
    let colas = &por_grupo[..(por_grupo.len() / 100).max(1)];
    let cola = colas.iter().map(|p| p.1).sum::<f64>() / colas.iter().map(|p| p.0).sum::<f64>();
    (total, cola)
}

fn reales(ruta: &Path) -> Result<Vec<Datos>, String> {
    let g = Gguf::abrir(ruta)?;
    let mapa = Pesos::abrir(&g, ruta)?;
    let mut salida = Vec::new();
    for nombre in [
        "blk.3.attn_v.weight",
        "blk.10.attn_q.weight",
        "blk.10.ffn_gate.weight",
        "blk.10.ffn_down.weight",
        "blk.20.ffn_up.weight",
    ] {
        let Some(info) = g.tensor(nombre) else {
            continue;
        };
        let k = info.dims[0] as usize;
        let mut w = vec![0f32; info.elementos()];
        descuantizar(info.tipo, mapa.de(info)?, &mut w)?;
        w.truncate(k * 384);
        let b = lattice::bloque_para(k);
        lattice::girar(&mut w, b, &lattice::signos(b));
        salida.push(Datos {
            nombre: nombre.trim_end_matches(".weight").to_string(),
            w,
            b,
        });
    }
    Ok(salida)
}

fn main() -> Result<(), String> {
    // Mide errores, no velocidades: no hace falta la máquina libre.
    let ruta = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "modelos/qwen2.5-0.5b-instruct-fp16.gguf".into());
    let mut datos = vec![Datos {
        nombre: "gaussianas".into(),
        w: codebook::gaussianas(1 << 16, 0x6A55)
            .into_iter()
            .flatten()
            .collect(),
        b: 256,
    }];
    datos.extend(reales(Path::new(&ruta))?);

    let t = Instant::now();
    let muestras = codebook::gaussianas(1 << 20, 0x1EA2);
    let (hoy_a, hoy_b) = codebook::par_sin_redondear(&muestras, 0.0);
    println!("  el par de hoy en {:.0} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let (p2_a, p2_b) = codebook::par_sin_redondear(&muestras, 2.0);
    println!("  pesado con ‖x‖² en {:.0} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let (j_a, j_b) = codebook::par_conjunto(&muestras, &hoy_a, &hoy_b, 10, 0.0);
    println!(
        "  conjunto (10 vueltas) en {:.0} s",
        t.elapsed().as_secs_f64()
    );
    let t = Instant::now();
    let reales_m = codebook::muestras_reales(Path::new(&ruta), 1 << 20, &[3, 10, 20])?;
    let (r_a, r_b) = codebook::par_sin_redondear(&reales_m, 0.0);
    let (rj_a, rj_b) = codebook::par_conjunto(&reales_m, &r_a, &r_b, 10, 0.0);
    println!(
        "  sobre pesos reales, y conjunto, en {:.0} s",
        t.elapsed().as_secs_f64()
    );

    let pares: Vec<(&str, Diccionario, Diccionario)> = vec![
        ("el de hoy (gaussianas)", hoy_a.en_i8(), hoy_b.en_i8()),
        ("pesado con ‖x‖²", p2_a.en_i8(), p2_b.en_i8()),
        ("las dos juntas", j_a.en_i8(), j_b.en_i8()),
        ("pesos reales", r_a.en_i8(), r_b.en_i8()),
        ("pesos reales, juntas", rj_a.en_i8(), rj_b.en_i8()),
    ];
    let mut esquemas: Vec<(&str, Esquema)> = vec![("E8 residual en las raíces", Box::new(e8r3))];
    for (nombre, a, b) in &pares {
        esquemas.push((nombre, Box::new(move |x: &mut [f32]| dos_etapas(a, b, x))));
    }

    println!("\n  error relativo de los pesos: todos los grupos / el 1% más grande");
    print!("  {:<28}", "esquema");
    for d in &datos {
        print!(" {:>24}", d.nombre);
    }
    println!();
    for (nombre, e) in &esquemas {
        print!("  {nombre:<28}");
        for d in &datos {
            let (t, c) = errores(d, e);
            print!(" {:>11.5} / {:<10.5}", t, c);
        }
        println!();
    }
    Ok(())
}
