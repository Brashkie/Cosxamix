//! La entropía de `softmax(logits)` en varios lenguajes (DECISIONES §58): lo
//! que recorre la compuerta por entropía del muestreador, 151.936 logits por
//! token en un Qwen.
//!
//! - la referencia, [`crate::sampler::entropia`]: f64 y la `exp` de la
//!   biblioteca, un valor por vez;
//! - Rust ([`sumas_rust`]), C (`kernels/entropy.c`), Zig
//!   (`kernels/entropy.zig`) y Fortran (`kernels/entropy.f90`), con la misma
//!   exponencial propia en f32 —2^t redondeado con el número mágico 1,5·2²³ y
//!   un polinomio de grado 6, sin libm— en 8 carriles.
//!
//! Cada copia da el máximo, `S = Σ e^d` y `D = Σ d·e^d` (`d = l − max`), y
//! `H = ln S − D / S` se calcula acá, una vez. `COSXAMIX_ENTROPIA` elige:
//! `f64`, `rust`, `c`, `zig` o `fortran`.

use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Copia {
    F64,
    Rust,
    C,
    Zig,
    Fortran,
}

type Kernel = unsafe extern "C" fn(*const f32, usize, *mut f32);

#[cfg(feature = "c")]
unsafe extern "C" {
    fn cosxamix_entropia_c(l: *const f32, n: usize, salida: *mut f32);
}
#[cfg(feature = "zig")]
unsafe extern "C" {
    fn cosxamix_entropia_zig(l: *const f32, n: usize, salida: *mut f32);
}
#[cfg(all(feature = "zig", cosxamix_v3))]
unsafe extern "C" {
    fn cosxamix_entropia_zig_v3(l: *const f32, n: usize, salida: *mut f32);
}
#[cfg(all(feature = "fortran", target_arch = "x86_64"))]
unsafe extern "C" {
    fn cosxamix_entropia_f90(l: *const f32, n: usize, salida: *mut f32);
}

pub fn disponibles() -> Vec<Copia> {
    #[allow(unused_mut)]
    let mut v = vec![Copia::F64, Copia::Rust];
    #[cfg(feature = "c")]
    v.push(Copia::C);
    #[cfg(feature = "zig")]
    v.push(Copia::Zig);
    // El de Fortran está compilado para x86-64-v3.
    #[cfg(all(feature = "fortran", target_arch = "x86_64"))]
    if super::cpu_avx2() {
        v.push(Copia::Fortran);
    }
    v
}

/// La de `COSXAMIX_ENTROPIA`, o la de Rust.
pub fn elegida() -> Copia {
    static COPIA: OnceLock<Copia> = OnceLock::new();
    *COPIA.get_or_init(|| {
        std::env::var("COSXAMIX_ENTROPIA")
            .ok()
            .and_then(|v| match v.to_lowercase().as_str() {
                "f64" => Some(Copia::F64),
                "rust" => Some(Copia::Rust),
                "c" => Some(Copia::C),
                "zig" => Some(Copia::Zig),
                "fortran" => Some(Copia::Fortran),
                _ => None,
            })
            .filter(|c| disponibles().contains(c))
            .unwrap_or(Copia::Rust)
    })
}

fn kernel_de(copia: Copia) -> Option<Kernel> {
    match copia {
        #[cfg(feature = "c")]
        Copia::C => Some(cosxamix_entropia_c),
        #[cfg(feature = "zig")]
        Copia::Zig => {
            #[cfg(cosxamix_v3)]
            if super::zig::v3() {
                return Some(cosxamix_entropia_zig_v3);
            }
            Some(cosxamix_entropia_zig)
        }
        #[cfg(all(feature = "fortran", target_arch = "x86_64"))]
        Copia::Fortran => Some(cosxamix_entropia_f90),
        _ => None,
    }
}

/// La exponencial propia, la misma que en C, Zig y Fortran. El entero de
/// `r` sale de los bits de `t + 1,5·2²³`, que ya lo traen en la mantisa: con
/// `r as i32`, que en Rust satura y mira NaN, LLVM no vectorizaba el bucle e
/// iba a la velocidad de la referencia en f64.
#[inline(always)]
fn exp_propia(d: f32) -> f32 {
    let t = if d < -87.0 { -87.0 } else { d } * std::f32::consts::LOG2_E;
    let z = t + 12_582_912.0;
    let r = z - 12_582_912.0;
    let f = t - r;
    let mut p = 1.540_353e-4f32;
    p = p * f + 1.333_355_8e-3;
    p = p * f + 9.618_129e-3;
    p = p * f + 5.550_411e-2;
    p = p * f + 2.402_265e-1;
    p = p * f + 6.931_472e-1;
    p = p * f + 1.0;
    // `z` = 1,5·2²³ + r: sus bits menos 0x4B40_0000 son `r` como entero.
    let entero = (z.to_bits() as i32).wrapping_sub(0x4B40_0000);
    p * f32::from_bits((entero.wrapping_add(127) << 23) as u32)
}

#[inline(always)]
fn sumas_cuerpo(l: &[f32]) -> [f32; 3] {
    const C: usize = 8;
    let (bloques, resto) = l.as_chunks::<C>();
    let mut m = [f32::MIN; C];
    for b in bloques {
        for k in 0..C {
            m[k] = if b[k] > m[k] { b[k] } else { m[k] };
        }
    }
    let mut max = m.iter().fold(f32::MIN, |a, b| a.max(*b));
    for x in resto {
        max = max.max(*x);
    }
    let (mut s, mut sd) = ([0f32; C], [0f32; C]);
    for b in bloques {
        for k in 0..C {
            let d = b[k] - max;
            let e = exp_propia(d);
            s[k] += e;
            sd[k] += d * e;
        }
    }
    let (mut total_s, mut total_d) = (s.iter().sum::<f32>(), sd.iter().sum::<f32>());
    for x in resto {
        let d = x - max;
        let e = exp_propia(d);
        total_s += e;
        total_d += d * e;
    }
    [max, total_s, total_d]
}

/// Con intrínsecos: escrito en 8 carriles con arreglos (`sumas_cuerpo`),
/// LLVM no lo vectorizaba —dejaba ocho registros escalares— e iba a 683 µs
/// contra 121 de la misma fórmula en C, que clang sí vectoriza.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sumas_avx2(l: &[f32]) -> [f32; 3] {
    use std::arch::x86_64::*;
    let (bloques, resto) = l.as_chunks::<8>();
    let mut m = _mm256_set1_ps(f32::MIN);
    for b in bloques {
        m = _mm256_max_ps(m, _mm256_loadu_ps(b.as_ptr()));
    }
    let mut v = [0f32; 8];
    _mm256_storeu_ps(v.as_mut_ptr(), m);
    let mut max = v.iter().fold(f32::MIN, |a, b| a.max(*b));
    for x in resto {
        max = max.max(*x);
    }
    let vmax = _mm256_set1_ps(max);
    let tope = _mm256_set1_ps(-87.0);
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let magico = _mm256_set1_ps(12_582_912.0);
    let c = [
        1.540_353e-4f32,
        1.333_355_8e-3,
        9.618_129e-3,
        5.550_411e-2,
        2.402_265e-1,
        6.931_472e-1,
        1.0,
    ];
    let (mut s, mut sd) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    for b in bloques {
        let d = _mm256_sub_ps(_mm256_loadu_ps(b.as_ptr()), vmax);
        let t = _mm256_mul_ps(_mm256_max_ps(d, tope), log2e);
        let z = _mm256_add_ps(t, magico);
        let f = _mm256_sub_ps(t, _mm256_sub_ps(z, magico));
        let mut p = _mm256_set1_ps(c[0]);
        for k in &c[1..] {
            p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(*k));
        }
        let entero = _mm256_sub_epi32(_mm256_castps_si256(z), _mm256_set1_epi32(0x4B40_0000));
        let escala = _mm256_slli_epi32::<23>(_mm256_add_epi32(entero, _mm256_set1_epi32(127)));
        let e = _mm256_mul_ps(p, _mm256_castsi256_ps(escala));
        s = _mm256_add_ps(s, e);
        sd = _mm256_fmadd_ps(d, e, sd);
    }
    let suma = |x: __m256| {
        let mut v = [0f32; 8];
        _mm256_storeu_ps(v.as_mut_ptr(), x);
        v.iter().sum::<f32>()
    };
    let (mut total_s, mut total_d) = (suma(s), suma(sd));
    for x in resto {
        let d = x - max;
        let e = exp_propia(d);
        total_s += e;
        total_d += d * e;
    }
    [max, total_s, total_d]
}

/// La copia en Rust: el máximo, S y D.
pub fn sumas_rust(l: &[f32]) -> [f32; 3] {
    #[cfg(target_arch = "x86_64")]
    if super::cpu_avx2() {
        // SAFETY: `cpu_avx2` comprobó AVX2 y FMA.
        return unsafe { sumas_avx2(l) };
    }
    sumas_cuerpo(l)
}

/// La entropía en nats con una copia dada.
pub fn entropia_con(copia: Copia, l: &[f32]) -> f32 {
    if l.is_empty() {
        return 0.0;
    }
    let [_, s, d] = match copia {
        Copia::F64 => return crate::sampler::entropia_f64(l),
        Copia::Rust => sumas_rust(l),
        otra => match kernel_de(otra) {
            Some(k) => {
                let mut v = [0f32; 3];
                // SAFETY: `l` tiene `l.len()` valores y `v` tres lugares.
                unsafe { k(l.as_ptr(), l.len(), v.as_mut_ptr()) };
                v
            }
            None => sumas_rust(l),
        },
    };
    ((f64::from(s)).ln() - f64::from(d) / f64::from(s)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn la_exponencial_propia_es_precisa() {
        // Hasta -87, donde recorta a propósito.
        for i in 0..1740 {
            let d = -(i as f32) * 0.05;
            let e = exp_propia(d);
            let r = (d as f64).exp();
            assert!(
                // Lejos del máximo el error crece con |d|: `d · log2(e)` se
                // redondea en f32 (5e-6 relativo en d = -64), y son términos
                // que no pesan en la suma.
                ((e as f64) - r).abs() <= r * (1e-6 + 1e-7 * f64::from(-d)) + 1e-38,
                "exp({d}) = {e} contra {r}"
            );
        }
    }

    #[test]
    fn todas_las_copias_dan_la_entropia() {
        let mut azar = crate::daiss::Azar::con_semilla(4);
        for (n, sd, pico) in [
            (7usize, 1.0f32, 0.0f32),
            (1000, 2.0, 0.0),
            (151_936, 2.0, 25.0),
            (151_937, 0.5, 8.0),
        ] {
            let mut l: Vec<f32> = (0..n).map(|_| azar.normales(sd).0).collect();
            l[n / 3] += pico;
            let r = crate::sampler::entropia_f64(&l);
            for copia in disponibles() {
                let h = entropia_con(copia, &l);
                assert!(
                    (h - r).abs() < 1e-3 + r.abs() * 1e-4,
                    "{copia:?}, n = {n}: {h} contra {r}"
                );
            }
        }
    }
}
