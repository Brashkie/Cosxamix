//! ¿Puede leer E8 residual más rápido que Q4_K? (DECISIONES §47)
//!
//! La simulación de la §46 dice que E8 residual doble, a 4,125 bits por
//! peso, conserva la batería del F16. Eso son 4 bytes por grupo de 8 contra
//! los 4,5 de Q4_K: un 8% menos que leer de la RAM. Pero cada grupo pide dos
//! puntos de un diccionario, y lo que se ahorra en bytes se puede perder en
//! buscarlos. Se mide el decode (una fila de entrada) sobre la forma más
//! grande del 3B, 2048 → 11008, con pesos al azar del tamaño de verdad:
//!
//! - **Q4_K**: `ops::matmul_i8_fusionado`, el camino del motor, con la
//!   cuantización de la entrada incluida.
//! - **E8, diccionario entero**: los 56.881 puntos de la bola en i8 (el
//!   doble de cada coordenada), 455 KB, más que los 256 KB de L2 de un
//!   núcleo. Índices de dos maneras: al azar (lo peor) y los de cuantizar
//!   pesos gaussianos (los puntos cerca del origen salen mucho más, y eso
//!   ayuda a la caché).
//! - **E8, patrón y signos**: 9 bits eligen un patrón de valores absolutos
//!   en una tabla de 4 KB y 7 bits, los signos (el octavo sale de la
//!   paridad). Todo en L1. Es solo velocidad: ese diccionario no existe
//!   todavía y su calidad está por medir.
//!
//! - **E8 en enteros**: la entrada girada en i8, `vpsignb` y `vpmaddubsw`
//!   como Q4_K, con sumas en i16 por bloque.
//!
//! Con `COSXAMIX_FRIO=1`, ocho matrices distintas seguidas (100 MB): los pesos
//! vienen de la RAM y no de la L3, que es lo que pasa en el decode.
//!
//! Todos giran la entrada (Hadamard por bloques) una vez por matmul, como
//! haría el motor.
//!
//!     cargo run --release --example measure_e8_kernel

// Los kernels que mide son de AVX2: en otra arquitectura no hay nada que medir.
#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code, unused_imports))]

use std::collections::HashMap;
use std::time::Instant;

use rayon::prelude::*;

use cosxamix::gguf::TipoGgml;
use cosxamix::lattice;
use cosxamix::quant::cuantizar_bloques;

const K: usize = 2048;
/// Las filas: 11008 por matriz, y con `COSXAMIX_FRIO=1` ocho matrices
/// distintas seguidas (100 MB, más que los 12 MB de L3), para que los pesos
/// vengan de la RAM como en el decode de verdad.
fn filas() -> usize {
    if std::env::var("COSXAMIX_FRIO").is_ok_and(|v| v == "1") {
        11008 * 8
    } else {
        11008
    }
}
const GRUPOS: usize = K / 8;
const BLOQUES: usize = K / 256;

fn medir(mut f: impl FnMut()) -> f64 {
    for _ in 0..3 {
        f();
    }
    let mut v: Vec<f64> = (0..15)
        .map(|_| {
            let t0 = Instant::now();
            f();
            t0.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[7]
}

/// Los puntos de E8 con norma² ≤ 10, del más corto al más largo: el índice
/// de un punto es su lugar acá. Cada coordenada, por 2, entra en un i8.
fn bola() -> Vec<[i8; 8]> {
    let mut p = Vec::new();
    // Enteras con suma par, y medio enteras (todas impares sobre 2) con suma
    // par: en el doble, coordenadas pares o impares, y suma múltiplo de 4.
    for impares in [false, true] {
        let valores: Vec<i8> = if impares {
            vec![-5, -3, -1, 1, 3, 5]
        } else {
            vec![-6, -4, -2, 0, 2, 4, 6]
        };
        let mut c = [0usize; 8];
        loop {
            let v: [i8; 8] = std::array::from_fn(|i| valores[c[i]]);
            let n2: i32 = v.iter().map(|x| (*x as i32).pow(2)).sum();
            let s: i32 = v.iter().map(|x| *x as i32).sum();
            if n2 <= 40 && s.rem_euclid(4) == 0 {
                p.push(v);
            }
            let mut i = 0;
            while i < 8 {
                c[i] += 1;
                if c[i] < valores.len() {
                    break;
                }
                c[i] = 0;
                i += 1;
            }
            if i == 8 {
                break;
            }
        }
    }
    p.sort_by_key(|v| v.iter().map(|x| (*x as i32).pow(2)).sum::<i32>());
    p
}

/// Gira cada bloque de 256 de `x`, como se giraron los pesos.
fn girar(x: &mut [f32]) {
    lattice::girar(x, 256, &lattice::signos(256));
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn suma(v: __m256) -> f32 {
        let a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
        _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)))
    }

    #[inline(always)]
    unsafe fn punto(t: &[[i8; 8]], i: u16) -> __m256 {
        let b = _mm_loadl_epi64(t.as_ptr().add(i as usize) as *const __m128i);
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b))
    }

    /// Una fila: `Σ_bloques s₁·(Σ c[i₁]·x) + s₂·(Σ c[i₂]·x)`. Las escalas ya
    /// llevan el ½ del i8.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn fila_tabla(t: &[[i8; 8]], idx: &[u16], esc: &[f32], x: &[f32]) -> f32 {
        let mut total = _mm256_setzero_ps();
        for b in 0..x.len() / 256 {
            let (mut a1, mut a2) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            for g in 0..32 {
                let j = b * 32 + g;
                let xv = _mm256_loadu_ps(x.as_ptr().add(j * 8));
                a1 = _mm256_fmadd_ps(punto(t, *idx.get_unchecked(2 * j)), xv, a1);
                a2 = _mm256_fmadd_ps(punto(t, *idx.get_unchecked(2 * j + 1)), xv, a2);
            }
            total = _mm256_fmadd_ps(a1, _mm256_set1_ps(*esc.get_unchecked(2 * b)), total);
            total = _mm256_fmadd_ps(a2, _mm256_set1_ps(*esc.get_unchecked(2 * b + 1)), total);
        }
        suma(total)
    }

    #[inline(always)]
    unsafe fn con_signos(pat: &[[i8; 8]], sig: &[[u32; 8]], i: u16) -> __m256 {
        let v = punto(pat, i & 511);
        let s = _mm256_loadu_si256(sig.as_ptr().add((i >> 9) as usize) as *const __m256i);
        _mm256_xor_ps(v, _mm256_castsi256_ps(s))
    }

    /// Igual, con el punto armado de un patrón (9 bits) y sus signos (7).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn fila_patron(
        pat: &[[i8; 8]],
        sig: &[[u32; 8]],
        idx: &[u16],
        esc: &[f32],
        x: &[f32],
    ) -> f32 {
        let mut total = _mm256_setzero_ps();
        for b in 0..x.len() / 256 {
            let (mut a1, mut a2) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            for g in 0..32 {
                let j = b * 32 + g;
                let xv = _mm256_loadu_ps(x.as_ptr().add(j * 8));
                a1 = _mm256_fmadd_ps(con_signos(pat, sig, *idx.get_unchecked(2 * j)), xv, a1);
                a2 = _mm256_fmadd_ps(con_signos(pat, sig, *idx.get_unchecked(2 * j + 1)), xv, a2);
            }
            total = _mm256_fmadd_ps(a1, _mm256_set1_ps(*esc.get_unchecked(2 * b)), total);
            total = _mm256_fmadd_ps(a2, _mm256_set1_ps(*esc.get_unchecked(2 * b + 1)), total);
        }
        suma(total)
    }
}

#[cfg(target_arch = "x86_64")]
mod enteros {
    use std::arch::x86_64::*;

    /// Cuatro puntos del diccionario (4 × 8 i8) en un registro.
    #[inline(always)]
    unsafe fn cuatro(t: &[[i8; 8]], idx: &[u16], j: usize, etapa: usize) -> __m256i {
        let p = t.as_ptr() as *const i64;
        let i = |g: usize| *p.add(*idx.get_unchecked(2 * (j + g) + etapa) as usize);
        _mm256_set_epi64x(i(3), i(2), i(1), i(0))
    }

    /// Una fila con la entrada girada en i8 (`xq`, una escala `xe` por bloque
    /// de 256). Por tramo de 32 pesos y por etapa: cuatro puntos en un
    /// registro, el signo de la entrada pasado a los pesos (`vpsignb`) y
    /// `vpmaddubsw` sobre `|x|`, como Q4_K. Los productos van sumando en i16
    /// todo el bloque —8 tramos de a lo sumo 2·127·6 = 1.524 cada uno, 12.192,
    /// entran— y se pasan a i32 y a f32 una vez por bloque.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn fila(t: &[[i8; 8]], idx: &[u16], esc: &[f32], xq: &[i8], xe: &[f32]) -> f32 {
        let unos = _mm256_set1_epi16(1);
        let mut total = _mm256_setzero_ps();
        for b in 0..xq.len() / 256 {
            let (mut a1, mut a2) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for c in 0..8 {
                let j = b * 32 + c * 4;
                let x = _mm256_loadu_si256(xq.as_ptr().add(j * 8) as *const __m256i);
                let ax = _mm256_sign_epi8(x, x);
                let p1 = _mm256_sign_epi8(cuatro(t, idx, j, 0), x);
                let p2 = _mm256_sign_epi8(cuatro(t, idx, j, 1), x);
                a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(ax, p1));
                a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(ax, p2));
            }
            let e = *xe.get_unchecked(b);
            let s1 = _mm256_set1_ps(*esc.get_unchecked(2 * b) * e);
            let s2 = _mm256_set1_ps(*esc.get_unchecked(2 * b + 1) * e);
            total = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(a1, unos)), s1, total);
            total = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(a2, unos)), s2, total);
        }
        let v = total;
        let a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
        _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)))
    }

    /// [`fila`] con `E` etapas: los índices de cada grupo van intercalados
    /// (`E` por grupo) y las escalas también (`E` por bloque). Para medir
    /// diccionarios más chicos en más etapas con los mismos bits.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn fila_etapas<const E: usize>(
        t: &[[i8; 8]],
        idx: &[u16],
        esc: &[f32],
        xq: &[i8],
        xe: &[f32],
    ) -> f32 {
        let unos = _mm256_set1_epi16(1);
        let p = t.as_ptr() as *const i64;
        let mut total = _mm256_setzero_ps();
        for b in 0..xq.len() / 256 {
            let mut a = [_mm256_setzero_si256(); E];
            for c in 0..8 {
                let j = b * 32 + c * 4;
                let x = _mm256_loadu_si256(xq.as_ptr().add(j * 8) as *const __m256i);
                let ax = _mm256_sign_epi8(x, x);
                for (e, ae) in a.iter_mut().enumerate() {
                    let i = |g: usize| *p.add(*idx.get_unchecked(E * (j + g) + e) as usize);
                    let pe = _mm256_sign_epi8(_mm256_set_epi64x(i(3), i(2), i(1), i(0)), x);
                    *ae = _mm256_add_epi16(*ae, _mm256_maddubs_epi16(ax, pe));
                }
            }
            let x_e = *xe.get_unchecked(b);
            for (e, ae) in a.iter().enumerate() {
                let s = _mm256_set1_ps(*esc.get_unchecked(E * b + e) * x_e);
                total = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(*ae, unos)), s, total);
            }
        }
        let v = total;
        let a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
        _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)))
    }

    /// Lo mismo que [`fila`], pero los cuatro puntos de cada etapa llegan con
    /// una sola recolección (`vpgatherdq`) en vez de cuatro cargas y tres
    /// inserciones: los 8 índices de un tramo (las dos etapas intercaladas)
    /// se cargan juntos, se ensanchan a i32 y se separan por etapa.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn fila_recoleccion(
        t: &[[i8; 8]],
        idx: &[u16],
        esc: &[f32],
        xq: &[i8],
        xe: &[f32],
    ) -> f32 {
        let unos = _mm256_set1_epi16(1);
        let base = t.as_ptr() as *const i64;
        let orden = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
        let mut total = _mm256_setzero_ps();
        for b in 0..xq.len() / 256 {
            let (mut a1, mut a2) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for c in 0..8 {
                let j = b * 32 + c * 4;
                let ocho = _mm_loadu_si128(idx.as_ptr().add(2 * j) as *const __m128i);
                let ocho = _mm256_permutevar8x32_epi32(_mm256_cvtepu16_epi32(ocho), orden);
                let i1 = _mm256_castsi256_si128(ocho);
                let i2 = _mm256_extracti128_si256::<1>(ocho);
                let x = _mm256_loadu_si256(xq.as_ptr().add(j * 8) as *const __m256i);
                let ax = _mm256_sign_epi8(x, x);
                let p1 = _mm256_sign_epi8(_mm256_i32gather_epi64::<8>(base, i1), x);
                let p2 = _mm256_sign_epi8(_mm256_i32gather_epi64::<8>(base, i2), x);
                a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(ax, p1));
                a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(ax, p2));
            }
            let e = *xe.get_unchecked(b);
            let s1 = _mm256_set1_ps(*esc.get_unchecked(2 * b) * e);
            let s2 = _mm256_set1_ps(*esc.get_unchecked(2 * b + 1) * e);
            total = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(a1, unos)), s1, total);
            total = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(a2, unos)), s2, total);
        }
        let v = total;
        let a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
        _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)))
    }
}

/// La entrada girada en i8, con una escala por bloque de 256.
fn entrada_i8(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0i8; x.len()];
    let mut e = Vec::with_capacity(x.len() / 256);
    for (b, qb) in x.chunks(256).zip(q.chunks_mut(256)) {
        let m = b.iter().fold(0f32, |a, v| a.max(v.abs()));
        let s = if m == 0.0 { 0.0 } else { m / 127.0 };
        for (v, qv) in b.iter().zip(qb.iter_mut()) {
            *qv = if s == 0.0 { 0 } else { (v / s).round() as i8 };
        }
        e.push(s);
    }
    (q, e)
}

/// Lo mismo sin intrínsecos, para comprobar el de AVX2.
fn fila_tabla_ref(t: &[[i8; 8]], idx: &[u16], esc: &[f32], x: &[f32]) -> f32 {
    let mut total = 0f32;
    for b in 0..x.len() / 256 {
        let (mut a1, mut a2) = (0f32, 0f32);
        for g in 0..32 {
            let j = b * 32 + g;
            for l in 0..8 {
                a1 += t[idx[2 * j] as usize][l] as f32 * x[j * 8 + l];
                a2 += t[idx[2 * j + 1] as usize][l] as f32 * x[j * 8 + l];
            }
        }
        total += a1 * esc[2 * b] + a2 * esc[2 * b + 1];
    }
    total
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    eprintln!("measure_e8_kernel mide kernels de AVX2: solo corre en x86-64");
}

#[cfg(target_arch = "x86_64")]
fn main() -> Result<(), String> {
    #[allow(non_snake_case)]
    let N = filas();
    let por = (N / 11008) as f64;
    cosxamix::machine_load::antes_de_medir();
    let mut azar = cosxamix::daiss::Azar::con_semilla(7);
    let uniforme =
        |a: &mut cosxamix::daiss::Azar| ((a.siguiente() >> 40) as f32 + 1.0) / 16_777_216.0;
    let gauss = |a: &mut cosxamix::daiss::Azar| {
        let (u, v) = (uniforme(a), uniforme(a));
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    };
    let x: Vec<f32> = (0..K).map(|_| gauss(&mut azar)).collect();
    let w: Vec<f32> = (0..N * K).map(|_| gauss(&mut azar) * 0.02).collect();

    // Q4_K, el camino del motor.
    let mut q4 = Vec::new();
    cuantizar_bloques(TipoGgml::Q4K, &w, &mut q4)?;
    let mut d = vec![0f32; N];
    let t_q4 = medir(|| {
        cosxamix::ops::matmul_i8_fusionado((1, K, N), &x, &q4, TipoGgml::Q4K, &mut d).unwrap();
    });

    // El diccionario entero, e índices de pesos gaussianos de verdad: E8 con
    // la escala de cada bloque, y el residuo con la suya.
    let tabla = bola();
    assert_eq!(tabla.len(), 56_881);
    let lugar: HashMap<[i8; 8], u16> = tabla
        .iter()
        .enumerate()
        .map(|(i, p)| (*p, i as u16))
        .collect();
    let a_i8 = |q: &[f32; 8]| -> [i8; 8] { std::array::from_fn(|l| (q[l] * 2.0).round() as i8) };
    let (idx_real, esc): (Vec<Vec<u16>>, Vec<Vec<f32>>) = w
        .par_chunks(K)
        .map(|fila| {
            let mut idx = Vec::with_capacity(2 * GRUPOS);
            let mut esc = Vec::with_capacity(2 * BLOQUES);
            for bloque in fila.chunks(256) {
                let s1 = lattice::escala_e8(bloque);
                let mut resto = bloque.to_vec();
                let mut primeros = Vec::new();
                for g in resto.chunks_mut(8) {
                    let g: &mut [f32; 8] = g.try_into().unwrap();
                    let q = lattice::codigo_e8(&g.map(|v| v / s1));
                    primeros.push(lugar[&a_i8(&q)]);
                    for l in 0..8 {
                        g[l] -= q[l] * s1;
                    }
                }
                let s2 = lattice::escala_e8(&resto);
                for (g, p) in resto.chunks(8).zip(primeros) {
                    let g: &[f32; 8] = g.try_into().unwrap();
                    let q = lattice::codigo_e8(&g.map(|v| v / s2));
                    idx.push(p);
                    idx.push(lugar[&a_i8(&q)]);
                }
                esc.push(s1 * 0.5);
                esc.push(s2 * 0.5);
            }
            (idx, esc)
        })
        .unzip();
    let idx_real: Vec<u16> = idx_real.concat();
    let esc: Vec<f32> = esc.concat();
    let idx_azar: Vec<u16> = (0..idx_real.len())
        .map(|_| (azar.siguiente() % 56_881) as u16)
        .collect();
    let cerca = idx_real.iter().filter(|i| **i < 241).count() as f64 / idx_real.len() as f64;

    // Patrón y signos: 512 patrones de |coordenadas| y los 128 juegos de
    // signos como máscaras del bit de signo de un f32.
    let patrones: Vec<[i8; 8]> = (0..512)
        .map(|i| std::array::from_fn(|l| ((i * 7 + l * 3) % 6) as i8 + 1))
        .collect();
    let signos: Vec<[u32; 8]> = (0..128u32)
        .map(|s| {
            let par = s.count_ones() % 2;
            std::array::from_fn(|l| {
                let bit = if l < 7 { s >> l & 1 } else { par };
                bit << 31
            })
        })
        .collect();

    let correr_enteros_con = |idx: &[u16], recoleccion: bool, d: &mut [f32]| {
        let mut xr = x.clone();
        girar(&mut xr);
        let (xq, xe) = entrada_i8(&xr);
        d.par_iter_mut().enumerate().for_each(|(r, v)| {
            let i = &idx[r * 2 * GRUPOS..(r + 1) * 2 * GRUPOS];
            let e = &esc[r * 2 * BLOQUES..(r + 1) * 2 * BLOQUES];
            *v = unsafe {
                if recoleccion {
                    enteros::fila_recoleccion(&tabla, i, e, &xq, &xe)
                } else {
                    enteros::fila(&tabla, i, e, &xq, &xe)
                }
            };
        });
    };
    let correr_enteros = |idx: &[u16], d: &mut [f32]| correr_enteros_con(idx, false, d);
    let correr = |idx: &[u16], patron: bool, d: &mut [f32]| {
        let mut xr = x.clone();
        girar(&mut xr);
        d.par_iter_mut().enumerate().for_each(|(r, v)| {
            let i = &idx[r * 2 * GRUPOS..(r + 1) * 2 * GRUPOS];
            let e = &esc[r * 2 * BLOQUES..(r + 1) * 2 * BLOQUES];
            *v = unsafe {
                if patron {
                    avx2::fila_patron(&patrones, &signos, i, e, &xr)
                } else {
                    avx2::fila_tabla(&tabla, i, e, &xr)
                }
            };
        });
    };

    // Que el de AVX2 dé lo mismo que la referencia, en unas filas.
    let mut xr = x.clone();
    girar(&mut xr);
    for r in [0, 1, N / 2, N - 1] {
        let i = &idx_real[r * 2 * GRUPOS..(r + 1) * 2 * GRUPOS];
        let e = &esc[r * 2 * BLOQUES..(r + 1) * 2 * BLOQUES];
        let a = unsafe { avx2::fila_tabla(&tabla, i, e, &xr) };
        let b = fila_tabla_ref(&tabla, i, e, &xr);
        assert!(
            (a - b).abs() <= 1e-3 * b.abs().max(1.0),
            "fila {r}: {a} contra {b}"
        );
    }
    // El de enteros redondea la entrada a i8: el error relativo de la salida
    // entera, contra la referencia en f32.
    let mut d_f32 = vec![0f32; N];
    let mut d_i8 = vec![0f32; N];
    correr(&idx_real, false, &mut d_f32);
    correr_enteros(&idx_real, &mut d_i8);
    let num: f64 = d_f32
        .iter()
        .zip(&d_i8)
        .map(|(a, b)| ((a - b) as f64).powi(2))
        .sum();
    let den: f64 = d_f32.iter().map(|a| (*a as f64).powi(2)).sum();
    let error_i8 = (num / den).sqrt();

    let t_real = medir(|| correr(&idx_real, false, &mut d));
    let t_azar = medir(|| correr(&idx_azar, false, &mut d));
    let t_patron = medir(|| correr(&idx_azar, true, &mut d));
    let t_enteros = medir(|| correr_enteros(&idx_real, &mut d));
    // La recolección tiene que dar exactamente lo mismo que las cuatro cargas.
    let mut d_rec = vec![0f32; N];
    correr_enteros_con(&idx_real, true, &mut d_rec);
    assert_eq!(d_rec, d_i8, "la recolección no da lo mismo");
    let t_recoleccion = medir(|| correr_enteros_con(&idx_real, true, &mut d)) / por;
    // Los mismos índices, pero todos en los primeros 512 puntos (4 KB, en L1):
    // si va mucho más rápido, lo que frena son los fallos de caché.
    let idx_l1: Vec<u16> = idx_real.iter().map(|i| i % 512).collect();
    let t_l1 = medir(|| correr_enteros(&idx_l1, &mut d)) / por;
    // Diccionarios chicos en varias etapas, con índices sintéticos (la
    // velocidad no depende de cuáles sean, solo de dónde caen): dos etapas
    // de 4.096 puntos (32 KB) y tres de 12 + 12 + 8 bits, ~4 bits por peso.
    let grupos = idx_real.len() / 2;
    let esc3: Vec<f32> = (0..esc.len() / 2 * 3).map(|i| esc[i % esc.len()]).collect();
    let mut idx2 = Vec::with_capacity(2 * grupos);
    let mut idx3 = Vec::with_capacity(3 * grupos);
    for g in 0..grupos {
        let (a, b) = (idx_real[2 * g] % 4096, idx_real[2 * g + 1] % 4096);
        idx2.extend([a, b]);
        idx3.extend([a, b, idx_real[2 * g + 1] % 241]);
    }
    let correr_etapas = |e: usize, d: &mut [f32]| {
        let mut xr = x.clone();
        girar(&mut xr);
        let (xq, xe) = entrada_i8(&xr);
        d.par_iter_mut().enumerate().for_each(|(r, v)| {
            let gr = GRUPOS;
            let bl = BLOQUES;
            *v = unsafe {
                if e == 2 {
                    let i = &idx2[r * 2 * gr..(r + 1) * 2 * gr];
                    let s = &esc[r * 2 * bl..(r + 1) * 2 * bl];
                    enteros::fila_etapas::<2>(&tabla, i, s, &xq, &xe)
                } else {
                    let i = &idx3[r * 3 * gr..(r + 1) * 3 * gr];
                    let s = &esc3[r * 3 * bl..(r + 1) * 3 * bl];
                    enteros::fila_etapas::<3>(&tabla, i, s, &xq, &xe)
                }
            };
        });
    };
    let t_e2 = medir(|| correr_etapas(2, &mut d)) / por;
    let t_e3 = medir(|| correr_etapas(3, &mut d)) / por;
    // En frío son ocho matrices: los tiempos, por matriz.
    let (t_q4, t_real, t_azar, t_patron, t_enteros) = (
        t_q4 / por,
        t_real / por,
        t_azar / por,
        t_patron / por,
        t_enteros / por,
    );

    let gb = |bytes: f64, ms: f64| bytes / ms / 1e6;
    let b_q4 = (N * K / 256 * 144) as f64 / por;
    let b_e8 = (idx_real.len() * 2 + esc.len() * 2) as f64 / por;
    println!(
        "  decode {K} → {N}, {} hilos, mediana de 15:",
        rayon::current_num_threads()
    );
    println!(
        "  Q4_K (motor)                 {t_q4:6.3} ms  {:5.1} MB  {:5.1} GB/s",
        b_q4 / 1e6,
        gb(b_q4, t_q4)
    );
    println!("  E8 doble, tabla, índices reales {t_real:6.3} ms  {:5.1} MB  {:5.1} GB/s  ({:.0}% en las 241 más cortas)",
        b_e8 / 1e6, gb(b_e8, t_real), cerca * 100.0);
    println!("  E8 doble, tabla, índices al azar {t_azar:6.3} ms");
    println!("  E8 doble, patrón y signos     {t_patron:6.3} ms");
    println!(
        "  E8 doble, en enteros         {t_enteros:6.3} ms  {:5.1} GB/s  (error de la salida por la entrada en i8: {:.4})",
        gb(b_e8, t_enteros),
        error_i8
    );
    println!(
        "  E8 doble, enteros y recolección {t_recoleccion:6.3} ms  {:5.1} GB/s",
        gb(b_e8, t_recoleccion)
    );
    println!("  E8 doble, enteros, índices en L1 {t_l1:6.3} ms");
    println!("  dos etapas de 4.096 (32 KB)      {t_e2:6.3} ms");
    println!(
        "  tres etapas, 12 + 12 + 8 bits    {t_e3:6.3} ms  ({:.2}x de Q4_K)",
        t_q4 / t_e3
    );
    println!(
        "  E8 contra Q4_K: {:.2}x en f32, {:.2}x con patrón y signos, {:.2}x en enteros, {:.2}x con recolección",
        t_q4 / t_real,
        t_q4 / t_patron,
        t_q4 / t_enteros,
        t_q4 / t_recoleccion
    );
    Ok(())
}
