//! Los kernels de Q5_0 y Q8_0 en cada lenguaje (DECISIONES §56): Rust con
//! intrínsecos, ensamblador, C, Zig, Fortran y la referencia escalar.
//!
//! Dos filas: 896 valores (el ancho del 0,5B) y 4.864 (su `ffn_up`).
//! Mediana de 11 tandas, en ns por fila y GB/s de pesos leídos.
//!
//!     cargo run --release --features zig,c,fortran --example measure_blocks32

use std::hint::black_box;
use std::time::Instant;

use cosxamix::kernels::blocks32::{disponibles, dot_con, Copia, Formato};

fn medir(mut f: impl FnMut() -> f32) -> f64 {
    const VECES: u32 = 50_000;
    let mut v: Vec<f64> = (0..11)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..VECES {
                black_box(f());
            }
            t.elapsed().as_secs_f64() * 1e9 / f64::from(VECES)
        })
        .collect();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    cosxamix::machine_load::antes_de_medir();
    let mut azar = cosxamix::daiss::Azar::con_semilla(5);
    for ancho in [896usize, 4864] {
        let n = ancho / 32;
        let xq: Vec<i8> = (0..ancho)
            .map(|_| ((azar.siguiente() % 255) as i32 - 127) as i8)
            .collect();
        let xe: Vec<f32> = (0..n).map(|_| azar.normales(0.1).0.abs()).collect();
        let xs: Vec<f32> = xq
            .chunks(32)
            .map(|c| c.iter().map(|v| i32::from(*v)).sum::<i32>() as f32)
            .collect();
        for formato in [Formato::Q5_0, Formato::Q8_0] {
            let bpb = formato.bytes_por_bloque();
            let mut pesos: Vec<u8> = (0..n * bpb).map(|_| azar.siguiente() as u8).collect();
            for bl in pesos.chunks_exact_mut(bpb) {
                let h = 0x1400u16 + (azar.siguiente() % 0x1000) as u16;
                bl[..2].copy_from_slice(&h.to_le_bytes());
            }
            println!(
                "\n  {formato:?}, una fila de {ancho} valores ({} bytes)",
                pesos.len()
            );
            let base = medir(|| dot_con(formato, Copia::Avx2, &pesos, &xq, &xe, &xs));
            for copia in disponibles() {
                let ns = medir(|| dot_con(formato, copia, &pesos, &xq, &xe, &xs));
                println!(
                    "    {:<10}{ns:>8.1} ns{:>8.1} GB/s{:>7.2}x",
                    format!("{copia:?}"),
                    pesos.len() as f64 / ns,
                    base / ns
                );
            }
        }
    }
}
