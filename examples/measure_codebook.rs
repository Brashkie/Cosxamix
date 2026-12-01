//! ¿Qué 4.096 puntos van en cada etapa de 12 bits? (DECISIONES §60)
//!
//! Compara, con los mismos 24 bits por grupo de 8 y dos escalas f16 por
//! bloque, E8 residual en las raíces (16 + 8 bits, §46) contra dos etapas de
//! diccionarios de 4.096 puntos (12 + 12, §59), sin la Hessiana: el error
//! relativo `‖W − Ŵ‖² / ‖W‖²` sobre gaussianas y sobre matrices reales
//! giradas del 0,5B en F16. Lo que salga mejor acá es lo que se prueba con el
//! modelo entero (`measure_lattice -- simular ... v12hsm`).
//!
//!     cargo run --release --example measure_codebook
//!     cargo run --release --example measure_codebook -- modelo-f16.gguf

use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;

use cosxamix::codebook::{self, Diccionario};
use cosxamix::gguf::{Gguf, Pesos};
use cosxamix::lattice;
use cosxamix::quant::descuantizar;

/// Un conjunto de pesos para medir: filas giradas, con su bloque de escala.
struct Datos {
    nombre: String,
    w: Vec<f32>,
    b: usize,
}

/// Un esquema de dos etapas sobre un bloque, en su sitio.
type Esquema<'a> = Box<dyn Fn(&mut [f32]) + Sync + 'a>;

fn e8r3(x: &mut [f32]) {
    let s1 = lattice::escala_e8(x);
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
    let s2 = lattice::escala_e8_en(&r, lattice::BOLA_RAICES);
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

fn error(d: &Datos, esquema: &Esquema) -> f64 {
    let mut q = d.w.clone();
    q.par_chunks_mut(d.b).for_each(esquema);
    let num: f64 =
        d.w.iter()
            .zip(&q)
            .map(|(a, b)| ((a - b) as f64).powi(2))
            .sum();
    let den: f64 = d.w.iter().map(|a| (*a as f64).powi(2)).sum();
    num / den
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
            nombre: nombre.to_string(),
            w,
            b,
        });
    }
    Ok(salida)
}

fn main() -> Result<(), String> {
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
    match reales(Path::new(&ruta)) {
        Ok(r) => datos.extend(r),
        Err(e) => println!("  sin pesos reales ({ruta}): {e}"),
    }

    // Los diccionarios.
    let t = Instant::now();
    let muestras = codebook::gaussianas(1 << 20, 0x1EA2);
    let vueltas: usize = std::env::var("COSXAMIX_VUELTAS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(25);
    let bola4 = Diccionario::de_puntos(&codebook::e8_corrida(2401, [0.0; 8]));
    let e8_4096 = Diccionario::de_puntos(&codebook::e8_corrida(4096, [0.0; 8]));
    let cuarto = codebook::e8_corrida(4096, [0.25; 8]);
    let e8_cuarto = Diccionario::de_puntos(&cuarto);
    let desde_gauss = codebook::gaussianas(4096, 0x5EED);
    let lloyd_g = codebook::lloyd(&muestras, &desde_gauss, vueltas);
    let lloyd_e8 = codebook::lloyd(&muestras, &cuarto, vueltas);
    // La segunda etapa entrenada sobre lo que deja la primera.
    let res_g = codebook::residuos(&lloyd_g, &muestras);
    let lloyd_g2 = codebook::lloyd(&res_g, &lloyd_g.puntos(), vueltas);
    let res_e8 = codebook::residuos(&lloyd_e8, &muestras);
    let lloyd_e82 = codebook::lloyd(&res_e8, &lloyd_e8.puntos(), vueltas);
    // Sobre pesos reales de las otras capas (las de prueba quedan fuera).
    let reales_par = match codebook::muestras_reales(Path::new(&ruta), 1 << 20, &[3, 10, 20]) {
        Ok(m) => {
            let r = (m.iter().flatten().map(|v| v.powi(4) as f64).sum::<f64>()
                / (8 * m.len()) as f64)
                / (m.iter().flatten().map(|v| (v * v) as f64).sum::<f64>() / (8 * m.len()) as f64)
                    .powi(2);
            println!(
                "  {} grupos reales para entrenar, curtosis {r:.2} (gaussiana: 3)",
                m.len()
            );
            Some(codebook::par_desde(&m))
        }
        Err(e) => {
            println!("  sin entrenar con pesos reales: {e}");
            None
        }
    };
    println!(
        "  diccionarios en {:.0} s ({vueltas} vueltas de Lloyd sobre {} grupos)",
        t.elapsed().as_secs_f64(),
        muestras.len()
    );
    let prueba = codebook::gaussianas(1 << 15, 0x7E57);
    for (nombre, d) in [
        ("E8, norma² ≤ 4 (2.401)", &bola4),
        ("E8, primeros 4.096", &e8_4096),
        ("E8 + ¼, 4.096", &e8_cuarto),
        ("Lloyd desde gaussianas", &lloyd_g),
        ("Lloyd desde E8 + ¼", &lloyd_e8),
    ] {
        let escalada: Vec<[f32; 8]> = prueba.iter().map(|x| x.map(|v| v / d.factor)).collect();
        println!(
            "  {nombre:<26} error de una etapa en gaussianas: {:.4}",
            codebook::error_medio(d, &escalada) * (d.factor as f64).powi(2)
        );
    }

    let lloyd_g2_i8 = lloyd_g2.en_i8();
    let lloyd_g_i8 = lloyd_g.en_i8();
    let esquemas: Vec<(&str, Esquema)> = vec![
        ("E8 residual en las raíces (16 + 8)", Box::new(e8r3)),
        (
            "E8 ≤ 4, dos etapas",
            Box::new(|x: &mut [f32]| dos_etapas(&bola4, &bola4, x)),
        ),
        (
            "E8 primeros 4.096, dos",
            Box::new(|x: &mut [f32]| dos_etapas(&e8_4096, &e8_4096, x)),
        ),
        (
            "E8 + ¼, dos",
            Box::new(|x: &mut [f32]| dos_etapas(&e8_cuarto, &e8_cuarto, x)),
        ),
        (
            "Lloyd g, el mismo en las dos",
            Box::new(|x: &mut [f32]| dos_etapas(&lloyd_g, &lloyd_g, x)),
        ),
        (
            "Lloyd g + su residuo",
            Box::new(|x: &mut [f32]| dos_etapas(&lloyd_g, &lloyd_g2, x)),
        ),
        (
            "Lloyd E8 + su residuo",
            Box::new(|x: &mut [f32]| dos_etapas(&lloyd_e8, &lloyd_e82, x)),
        ),
        (
            "Lloyd g + residuo, en i8",
            Box::new(|x: &mut [f32]| dos_etapas(&lloyd_g_i8, &lloyd_g2_i8, x)),
        ),
    ];
    let mut esquemas = esquemas;
    if let Some((r1, r2)) = &reales_par {
        esquemas.push((
            "Lloyd sobre pesos reales, en i8",
            Box::new(move |x: &mut [f32]| dos_etapas(r1, r2, x)),
        ));
    }
    print!("\n  {:<36}", "esquema");
    for d in &datos {
        print!(" {:>22}", d.nombre);
    }
    println!();
    for (nombre, e) in &esquemas {
        let t = Instant::now();
        print!("  {nombre:<36}");
        for d in &datos {
            print!(" {:>22.5}", error(d, e));
        }
        println!("   ({:.1} s)", t.elapsed().as_secs_f64());
    }
    Ok(())
}
