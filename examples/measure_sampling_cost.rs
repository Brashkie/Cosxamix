//! Lo que cuesta elegir un token con cada regla, sobre 151.936 logits, y la
//! entropía en cada lenguaje (DECISIONES §58).
//!
//!     cargo run --release --features zig,c,fortran --example measure_sampling_cost
use std::time::Instant;

use cosxamix::kernels::entropy::{disponibles, entropia_con};
use cosxamix::sampler::{Muestreador, Regla};

fn main() {
    cosxamix::machine_load::antes_de_medir();
    let mut azar = cosxamix::daiss::Azar::con_semilla(3);
    let logits: Vec<f32> = (0..151_936).map(|_| azar.normales(2.0).0).collect();
    let medir = |nombre: &str, f: &mut dyn FnMut() -> f32| {
        let mut v: Vec<f64> = (0..15)
            .map(|_| {
                let t = Instant::now();
                for _ in 0..20 {
                    std::hint::black_box(f());
                }
                t.elapsed().as_secs_f64() * 1e6 / 20.0
            })
            .collect();
        v.sort_by(f64::total_cmp);
        println!("  {nombre:<28}{:>9.1} µs", v[7]);
    };
    for copia in disponibles() {
        medir(&format!("entropía, {copia:?}"), &mut || {
            entropia_con(copia, &logits)
        });
    }
    for (n, r) in [
        ("top-p 0,9", Regla::TopP(0.9)),
        ("min-p 0,05", Regla::MinP(0.05)),
        (
            "compuerta 1,0",
            Regla::Entropia {
                umbral: 1.0,
                min_p: 0.1,
            },
        ),
    ] {
        let mut m = Muestreador::con_regla(1, 0.7, r);
        medir(n, &mut || m.elegir(&logits) as f32);
    }
}
