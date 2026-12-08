//! La velocidad del formato v12 (DECISIONES §66): las siete copias del
//! producto de una fila contra Q4_K y Q3_K, sobre las mismas matrices reales
//! del Qwen3-4B, con una entrada (el decode, donde manda leer los pesos) y
//! con 64 (el prefill, §67), más el mismo kernel con las tablas recortadas
//! para ver cuánto frena que no quepan en L1.
//!
//! Se corre así, con la máquina libre:
//!
//!     cargo run --release --features c,zig,fortran,ada --example measure_v12
//!
//! Lee `modelos/qwen3-4b-instruct-2507-v12.gguf` (de `measure_lattice
//! empaquetar`), el F16 del que sale (para armar el Q4_K y el Q3_K de cada
//! matriz con el cuantizador propio, y para la salida exacta) y nada más.

use std::path::Path;
use std::time::Instant;

use cosxamix::gguf::{Gguf, Pesos, TipoGgml};
use cosxamix::quant::{cuantizar_bloques, descuantizar};
use cosxamix::v12;

const V12: &str = "modelos/qwen3-4b-instruct-2507-v12.gguf";
const F16: &str = "modelos/qwen3-4b-instruct-2507-f16.gguf";
const MATRICES: [&str; 3] = [
    "blk.18.ffn_up.weight",
    "blk.18.ffn_down.weight",
    "blk.18.attn_q.weight",
];

/// La mediana de `veces` corridas, en ms, después de 3 de calentamiento.
fn medir(veces: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..3 {
        f();
    }
    let mut t: Vec<f64> = (0..veces)
        .map(|_| {
            let i = Instant::now();
            f();
            i.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[t.len() / 2]
}

fn main() -> Result<(), String> {
    cosxamix::machine_load::antes_de_medir();
    let gv = Gguf::abrir(Path::new(V12))?;
    let pv = Pesos::abrir(&gv, Path::new(V12))?;
    let gf = Gguf::abrir(Path::new(F16))?;
    let pf = Pesos::abrir(&gf, Path::new(F16))?;
    let dic = |i: usize| -> Result<&[u8], String> {
        pv.de(gv
            .tensor(v12::NOMBRES[i])
            .ok_or("el archivo no trae los diccionarios")?)
    };
    v12::registrar(v12::Diccionarios::de_bytes_f32(dic(0)?, dic(1)?)?)?;
    let copias = v12::disponibles();
    println!(
        "\n  copias: {}",
        copias
            .iter()
            .map(|c| c.nombre())
            .collect::<Vec<_>>()
            .join(", ")
    );

    for nombre in MATRICES {
        let iv = gv.tensor(nombre).ok_or("falta una matriz en v12")?;
        let fi = gf.tensor(nombre).ok_or("falta una matriz en F16")?;
        if iv.tipo != TipoGgml::V12 {
            return Err(format!("{nombre} no está en v12"));
        }
        let (k, n) = (iv.dims[0] as usize, iv.dims[1] as usize);
        let bytes_v12 = pv.de(iv)?;
        let mut w = vec![0f32; k * n];
        descuantizar(fi.tipo, pf.de(fi)?, &mut w)?;
        let mut q4 = Vec::new();
        cuantizar_bloques(TipoGgml::Q4K, &w, &mut q4)?;
        let mut q3 = Vec::new();
        cuantizar_bloques(TipoGgml::Q3K, &w, &mut q3)?;

        let mut a = cosxamix::daiss::Azar::con_semilla(66);
        let x: Vec<f32> = (0..k).map(|_| a.normales(1.0).0).collect();
        // La salida exacta, con los pesos en F16.
        let exacta: Vec<f64> = w
            .chunks_exact(k)
            .map(|f| f.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum())
            .collect();
        let error = |y: &[f32]| -> f64 {
            let e: f64 = y
                .iter()
                .zip(&exacta)
                .map(|(a, b)| (*a as f64 - b).powi(2))
                .sum();
            e / exacta.iter().map(|v| v * v).sum::<f64>()
        };

        println!("\n  {nombre}: {k} → {n}");
        println!(
            "  {:<10}{:>8}{:>10}{:>10}{:>12}",
            "formato", "MB", "ms", "GB/s", "error"
        );
        let mut y = vec![0f32; n];
        let mut referencia: Option<Vec<f32>> = None;
        let veces = 41;
        for copia in copias {
            let t = medir(veces, || {
                v12::matmul_con(*copia, (1, k, n), &x, bytes_v12, &mut y).expect("v12")
            });
            match &referencia {
                None => referencia = Some(y.clone()),
                Some(r) => {
                    if r.iter().zip(&y).any(|(a, b)| a.to_bits() != b.to_bits()) {
                        return Err(format!(
                            "{nombre}: {} no da lo mismo que la escalar",
                            copia.nombre()
                        ));
                    }
                }
            }
            println!(
                "  {:<10}{:>8.1}{:>10.3}{:>10.1}{:>12.5}",
                format!("v12 {}", copia.nombre()),
                bytes_v12.len() as f64 / 1048576.0,
                t,
                bytes_v12.len() as f64 / t / 1e6,
                error(&y)
            );
        }
        for (tipo, bytes) in [(TipoGgml::Q4K, &q4), (TipoGgml::Q3K, &q3)] {
            let t = medir(veces, || {
                cosxamix::ops::matmul_auto((1, k, n), &x, bytes, tipo, &mut y).expect("k-quant")
            });
            println!(
                "  {:<10}{:>8.1}{:>10.3}{:>10.1}{:>12.5}",
                format!("{tipo:?}"),
                bytes.len() as f64 / 1048576.0,
                t,
                bytes.len() as f64 / t / 1e6,
                error(&y)
            );
        }

        // ¿Cuánto frenan las tablas? Los mismos bloques con los índices
        // recortados: el kernel no cambia, pero solo toca los primeros 2.048
        // o 1.024 puntos de cada tabla (32 o 16 KB entre las dos, en vez de
        // 64). El resultado ya no es el de la matriz: solo vale el tiempo.
        for puntos in [2048u32, 1024] {
            let mut recortados = bytes_v12.to_vec();
            for bloque in recortados.as_chunks_mut::<{ v12::BYTES_BLOQUE }>().0 {
                for g in bloque[..96].as_chunks_mut::<3>().0 {
                    let v = u32::from_le_bytes([g[0], g[1], g[2], 0]);
                    let v = ((v & 0xFFF) % puntos) | (((v >> 12) % puntos) << 12);
                    g.copy_from_slice(&v.to_le_bytes()[..3]);
                }
            }
            let t = medir(veces, || {
                v12::matmul_con(v12::Copia::Rust, (1, k, n), &x, &recortados, &mut y)
                    .expect("v12")
            });
            println!(
                "  {:<22}{:>10.3} ms",
                format!("v12 rust, {puntos} puntos"),
                t
            );
        }

        // El prefill: 64 entradas. Las copias buscan los puntos una vez por
        // cada 4 entradas (la escalar, una vez por entrada).
        let m = 64;
        let xs: Vec<f32> = (0..m * k).map(|_| a.normales(1.0).0).collect();
        let mut ys = vec![0f32; m * n];
        let mut primera: Option<Vec<f32>> = None;
        println!("  con {m} entradas (prefill):");
        let veces = 9;
        for copia in copias {
            let t = medir(veces, || {
                v12::matmul_con(*copia, (m, k, n), &xs, bytes_v12, &mut ys).expect("v12")
            });
            match &primera {
                None => primera = Some(ys.clone()),
                Some(r) => {
                    if r.iter().zip(&ys).any(|(a, b)| a.to_bits() != b.to_bits()) {
                        return Err(format!(
                            "{nombre}: el prefill de {} no da lo mismo",
                            copia.nombre()
                        ));
                    }
                }
            }
            println!("  {:<22}{:>10.2} ms", format!("v12 {}", copia.nombre()), t);
        }
        for (tipo, bytes) in [(TipoGgml::Q4K, &q4), (TipoGgml::Q3K, &q3)] {
            let t = medir(veces, || {
                cosxamix::ops::matmul_auto((m, k, n), &xs, bytes, tipo, &mut ys).expect("k-quant")
            });
            println!("  {:<22}{:>10.2} ms", format!("{tipo:?}"), t);
        }
    }
    Ok(())
}
