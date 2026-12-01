//! La búsqueda en un diccionario de 4.096 puntos de 8 dimensiones, en cada
//! lenguaje (DECISIONES §63): lo que se lleva casi toda la CPU de cuantizar
//! con los diccionarios de la §60.
//!
//! Un hilo, 16.384 consultas gaussianas contra el primer diccionario de
//! `codebook::par_12` (el diccionario entra en L1/L2: 128 KB en f32). Mide
//! también la búsqueda que usaba `Diccionario::mejor` antes de la §63, y
//! comprueba que todas las copias den los mismos índices.
//!
//! Después, la escala de cada bloque (`Diccionario::escala_con`): con cuántas
//! búsquedas por grupo se llega al mismo error. Dos etapas, como `v12`, en
//! gaussianas y en cinco matrices del 0,5B giradas (384 filas de cada una).
//!
//!     cargo run --release --features "c zig fortran ada" --example measure_codebook_kernel

use std::time::Instant;

use rayon::prelude::*;

use cosxamix::codebook::{self, Busqueda, Diccionario};
use cosxamix::gguf::{Gguf, Pesos};
use cosxamix::kernels::codebook as kernel;
use cosxamix::lattice;
use cosxamix::quant::descuantizar;

/// Cómo se elige la escala de un bloque.
type Escala = dyn Fn(&Diccionario, &[f32]) -> f32 + Sync;

/// Dos etapas sobre un bloque, con la escala de `escala`.
fn dos_etapas(
    a: &Diccionario,
    b: &Diccionario,
    x: &mut [f32],
    escala: &dyn Fn(&Diccionario, &[f32]) -> f32,
) {
    let s1 = escala(a, x);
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
    let s2 = escala(b, &r);
    if s2 == 0.0 {
        return;
    }
    let (gr, _) = r.as_chunks::<8>();
    for (g, res) in grupos.iter_mut().zip(gr) {
        let q2 = b.grupo(res, s2);
        for l in 0..8 {
            g[l] += q2[l];
        }
    }
}

/// E8 residual en las raíces sobre un bloque, con las escalas de `e1` (bola
/// grande) y `e2` (raíces).
fn e8r3(x: &mut [f32], e1: &dyn Fn(&[f32]) -> f32, e2: &dyn Fn(&[f32]) -> f32) {
    let s1 = e1(x);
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
    let s2 = e2(&r);
    if s2 == 0.0 {
        let (gx, _) = x.as_chunks_mut::<8>();
        for (g, res) in gx.iter_mut().zip(r.as_chunks::<8>().0) {
            for l in 0..8 {
                g[l] -= res[l];
            }
        }
        return;
    }
    let (gx, _) = x.as_chunks_mut::<8>();
    let (gr, _) = r.as_chunks::<8>();
    for (g, res) in gx.iter_mut().zip(gr) {
        let q2 = lattice::grupo_e8_en(res, s2, lattice::BOLA_RAICES);
        for l in 0..8 {
            g[l] = g[l] - res[l] + q2[l];
        }
    }
}

/// Filas giradas de unas matrices del 0,5B, con su bloque.
fn reales() -> Vec<(String, Vec<f32>, usize)> {
    let ruta = std::path::Path::new("modelos/qwen2.5-0.5b-instruct-fp16.gguf");
    let Ok(g) = Gguf::abrir(ruta) else {
        return Vec::new();
    };
    let Ok(mapa) = Pesos::abrir(&g, ruta) else {
        return Vec::new();
    };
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
        if descuantizar(info.tipo, mapa.de(info).unwrap(), &mut w).is_err() {
            continue;
        }
        w.truncate(k * 384);
        let b = lattice::bloque_para(k);
        lattice::girar(&mut w, b, &lattice::signos(b));
        salida.push((nombre.to_string(), w, b));
    }
    salida
}

fn medir(mut f: impl FnMut()) -> f64 {
    f();
    let mut mejor = f64::INFINITY;
    for _ in 0..5 {
        let t = Instant::now();
        f();
        mejor = mejor.min(t.elapsed().as_secs_f64());
    }
    mejor
}

fn main() {
    let (d, _) = codebook::par_12();
    let (c, medio) = d.por_coordenada();
    let consultas = codebook::gaussianas(16_384, 0xC0DE)
        .iter()
        .map(|x| x.map(|v| v / d.factor))
        .collect::<Vec<_>>();
    let m = consultas.len();
    println!(
        "{} puntos, {m} consultas, un hilo; µs por consulta y puntos por ns",
        d.len()
    );

    let mut referencia = vec![0u32; m];
    kernel::mejores_con(
        kernel::Copia::Escalar,
        c,
        medio,
        &consultas,
        &mut referencia,
    );

    let antes = medir(|| {
        for q in &consultas {
            std::hint::black_box(d.mejor_antes(q));
        }
    });
    let iguales = consultas
        .iter()
        .zip(&referencia)
        .filter(|(q, r)| d.mejor_antes(q) as u32 == **r)
        .count();
    println!(
        "  {:<26} {:>7.3} µs  {:>5.2} pt/ns  ({iguales} de {m} iguales a la referencia)",
        "Rust, la de antes",
        antes * 1e6 / m as f64,
        (d.len() * m) as f64 / (antes * 1e9)
    );
    for copia in kernel::disponibles() {
        let mut s = vec![0u32; m];
        let t = medir(|| kernel::mejores_con(copia, c, medio, &consultas, &mut s));
        assert_eq!(s, referencia, "{copia:?} da otros índices");
        println!(
            "  {:<26} {:>7.3} µs  {:>5.2} pt/ns  ({:.2}x la de antes)",
            copia.nombre(),
            t * 1e6 / m as f64,
            (d.len() * m) as f64 / (t * 1e9),
            antes / t
        );
    }

    // La escala.
    let (a, b) = codebook::par_12();
    let mut datos = vec![(
        "gaussianas".to_string(),
        codebook::gaussianas(16_384, 0x5CA1).concat(),
        256usize,
    )];
    datos.extend(reales());
    println!(
        "
  escala de dos etapas: error relativo de los pesos, y tiempo con todos los hilos"
    );
    let variantes: Vec<(&str, Box<Escala>)> = vec![
        (
            "la de antes (15 búsquedas)",
            Box::new(|d: &Diccionario, x: &[f32]| d.escala_antes(x)),
        ),
        (
            "5 × 3 (15)",
            Box::new(|d: &Diccionario, x: &[f32]| {
                d.escala_con(
                    x,
                    &Busqueda {
                        factores: &[0.7, 0.85, 1.0, 1.2, 1.45],
                        pasos: 3,
                    },
                )
            }),
        ),
        (
            "5 × 2 (10)",
            Box::new(|d: &Diccionario, x: &[f32]| {
                d.escala_con(
                    x,
                    &Busqueda {
                        factores: &[0.7, 0.85, 1.0, 1.2, 1.45],
                        pasos: 2,
                    },
                )
            }),
        ),
        (
            "3 × 2 (6)",
            Box::new(|d: &Diccionario, x: &[f32]| {
                d.escala_con(
                    x,
                    &Busqueda {
                        factores: &[0.85, 1.0, 1.2],
                        pasos: 2,
                    },
                )
            }),
        ),
        (
            "2 × 3 (6)",
            Box::new(|d: &Diccionario, x: &[f32]| {
                d.escala_con(
                    x,
                    &Busqueda {
                        factores: &[0.9, 1.15],
                        pasos: 3,
                    },
                )
            }),
        ),
        (
            "1 × 3 (3)",
            Box::new(|d: &Diccionario, x: &[f32]| {
                d.escala_con(
                    x,
                    &Busqueda {
                        factores: &[1.0],
                        pasos: 3,
                    },
                )
            }),
        ),
        (
            "1 × 4 (4)",
            Box::new(|d: &Diccionario, x: &[f32]| {
                d.escala_con(
                    x,
                    &Busqueda {
                        factores: &[1.0],
                        pasos: 4,
                    },
                )
            }),
        ),
        (
            "1 × 5 (5)",
            Box::new(|d: &Diccionario, x: &[f32]| {
                d.escala_con(
                    x,
                    &Busqueda {
                        factores: &[1.0],
                        pasos: 5,
                    },
                )
            }),
        ),
    ];
    print!("  {:<28}", "búsquedas por grupo");
    for (n, _, _) in &datos {
        print!(" {:>22}", n);
    }
    println!();
    for (nombre, f) in &variantes {
        let t = Instant::now();
        print!("  {nombre:<28}");
        for (_, w, bl) in &datos {
            let mut q = w.clone();
            q.par_chunks_mut(*bl)
                .for_each(|x| dos_etapas(a, b, x, f.as_ref()));
            let num: f64 = w
                .iter()
                .zip(&q)
                .map(|(x, y)| ((x - y) as f64).powi(2))
                .sum();
            let den: f64 = w.iter().map(|x| (*x as f64).powi(2)).sum();
            print!(" {:>22.5}", num / den);
        }
        println!("   ({:.2} s)", t.elapsed().as_secs_f64());
    }

    // La escala de E8 residual: la grilla de antes (24 + 32 decodificaciones
    // por grupo) contra cuadrados mínimos.
    type E8 = (
        &'static str,
        Box<dyn Fn(&[f32]) -> f32 + Sync>,
        Box<dyn Fn(&[f32]) -> f32 + Sync>,
    );
    let g = lattice::BOLA;
    let r = lattice::BOLA_RAICES;
    let e8: Vec<E8> = vec![
        (
            "E8r3, grilla (24 + 32)",
            Box::new(lattice::escala_e8),
            Box::new(move |x| lattice::escala_e8_en(x, r)),
        ),
        (
            "E8r3, 1×4 + 1×4 (8)",
            Box::new(move |x| lattice::escala_e8_als(x, g, &[1.0], 4)),
            Box::new(move |x| lattice::escala_e8_als(x, r, &[1.0], 4)),
        ),
        (
            "E8r3, 2×3 + 2×3 (12)",
            Box::new(move |x| lattice::escala_e8_als(x, g, &[0.8, 1.15], 3)),
            Box::new(move |x| lattice::escala_e8_als(x, r, &[0.6, 1.5], 3)),
        ),
        (
            "E8r3, 3×3 + 3×3 (18)",
            Box::new(move |x| lattice::escala_e8_als(x, g, &[0.7, 0.95, 1.3], 3)),
            Box::new(move |x| lattice::escala_e8_als(x, r, &[0.4, 1.0, 2.5], 3)),
        ),
    ];
    for (nombre, e1, e2) in &e8 {
        let t = Instant::now();
        print!("  {nombre:<28}");
        for (_, w, bl) in &datos {
            let mut q = w.clone();
            q.par_chunks_mut(*bl)
                .for_each(|x| e8r3(x, e1.as_ref(), e2.as_ref()));
            let num: f64 = w
                .iter()
                .zip(&q)
                .map(|(x, y)| ((x - y) as f64).powi(2))
                .sum();
            let den: f64 = w.iter().map(|x| (*x as f64).powi(2)).sum();
            print!(" {:>22.5}", num / den);
        }
        println!("   ({:.2} s)", t.elapsed().as_secs_f64());
    }
}
