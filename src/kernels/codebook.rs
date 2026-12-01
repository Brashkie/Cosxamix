//! La búsqueda en un diccionario de 8 dimensiones, en varios lenguajes
//! (DECISIONES §63): para cada consulta `y`, el índice del punto `c` de mayor
//! `y·c − medio[c]`. Es lo que hace `codebook::Diccionario::mejor`, y casi
//! toda la CPU de cuantizar con diccionarios de 4.096 puntos.
//!
//! El contrato, igual en todas las copias:
//!
//! - `c`: los puntos por coordenada, `c[l·n + p]` es la coordenada `l` del
//!   punto `p`; `n` múltiplo de 64 (se rellena con puntos de `medio = +∞`,
//!   que nunca ganan).
//! - `medio`: `n` valores; `y`: `m` consultas de 8; `salida`: `m` índices.
//! - La cuenta, en este orden: `s = −medio[p]` y después
//!   `s = fma(y[l], c[l·n + p], s)` para `l` de 0 a 7. Con el mismo orden y
//!   FMA en todas, los índices salen idénticos, no parecidos.
//! - Si dos puntos empatan, gana el de índice menor.
//!
//! Copias: la referencia escalar, Rust con intrínsecos AVX2, ensamblador
//! (`kernels/codebook_avx2_*.s`), C (`kernels/codebook.c`), Zig
//! (`kernels/codebook.zig`), Fortran (`kernels/codebook.f90`) y Ada
//! (`ada/src/codebook_search.adb`). `COSXAMIX_DICCIONARIO` elige una.

use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Copia {
    Escalar,
    Avx2,
    Asm,
    C,
    Zig,
    Fortran,
    Ada,
}

impl Copia {
    pub fn nombre(self) -> &'static str {
        match self {
            Copia::Escalar => "escalar",
            Copia::Avx2 => "rust",
            Copia::Asm => "asm",
            Copia::C => "c",
            Copia::Zig => "zig",
            Copia::Fortran => "fortran",
            Copia::Ada => "ada",
        }
    }
}

/// La forma de las copias que no están en Rust.
type Kernel = unsafe extern "C" fn(
    c: *const f32,
    medio: *const f32,
    n: usize,
    y: *const f32,
    m: usize,
    salida: *mut u32,
);

#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
std::arch::global_asm!(include_str!("../../kernels/codebook_avx2_win64.s"));

#[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
std::arch::global_asm!(include_str!("../../kernels/codebook_avx2_sysv.s"));

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    fn cosxamix_dic_mejores_asm(
        c: *const f32,
        medio: *const f32,
        n: usize,
        y: *const f32,
        m: usize,
        salida: *mut u32,
    );
}

#[cfg(all(feature = "c", target_arch = "x86_64"))]
unsafe extern "C" {
    fn cosxamix_dic_mejores_c(
        c: *const f32,
        medio: *const f32,
        n: usize,
        y: *const f32,
        m: usize,
        salida: *mut u32,
    );
}

#[cfg(feature = "zig")]
unsafe extern "C" {
    fn cosxamix_dic_mejores_zig(
        c: *const f32,
        medio: *const f32,
        n: usize,
        y: *const f32,
        m: usize,
        salida: *mut u32,
    );
}

#[cfg(all(feature = "zig", cosxamix_v3))]
unsafe extern "C" {
    fn cosxamix_dic_mejores_zig_v3(
        c: *const f32,
        medio: *const f32,
        n: usize,
        y: *const f32,
        m: usize,
        salida: *mut u32,
    );
}

#[cfg(all(feature = "fortran", target_arch = "x86_64"))]
unsafe extern "C" {
    fn cosxamix_dic_mejores_f90(
        c: *const f32,
        medio: *const f32,
        n: usize,
        y: *const f32,
        m: usize,
        salida: *mut u32,
    );
}

#[cfg(all(feature = "ada", target_arch = "x86_64"))]
unsafe extern "C" {
    fn cosxamix_dic_mejores_ada(
        c: *const f32,
        medio: *const f32,
        n: usize,
        y: *const f32,
        m: usize,
        salida: *mut u32,
    );
}

/// Las copias que esta compilación trae y esta CPU puede correr. Las que no
/// son la escalar piden AVX2 y FMA.
pub fn disponibles() -> Vec<Copia> {
    #[allow(unused_mut)]
    let mut v = vec![Copia::Escalar];
    #[cfg(target_arch = "x86_64")]
    if super::cpu_avx2() {
        v.push(Copia::Avx2);
        v.push(Copia::Asm);
        #[cfg(feature = "c")]
        v.push(Copia::C);
        // La de Zig solo con AVX2: en baseline `@mulAdd` es una llamada.
        #[cfg(feature = "zig")]
        if super::zig::con_avx2() {
            v.push(Copia::Zig);
        }
        #[cfg(feature = "fortran")]
        v.push(Copia::Fortran);
        #[cfg(feature = "ada")]
        v.push(Copia::Ada);
    }
    v
}

/// La de `COSXAMIX_DICCIONARIO`, o la más rápida de las medidas que haya.
pub fn elegida() -> Copia {
    static COPIA: OnceLock<Copia> = OnceLock::new();
    *COPIA.get_or_init(|| {
        let hay = disponibles();
        std::env::var("COSXAMIX_DICCIONARIO")
            .ok()
            .and_then(|v| hay.iter().copied().find(|c| c.nombre() == v.to_lowercase()))
            .unwrap_or(if hay.contains(&Copia::Avx2) {
                Copia::Avx2
            } else {
                Copia::Escalar
            })
    })
}

fn kernel_de(copia: Copia) -> Option<Kernel> {
    match copia {
        #[cfg(target_arch = "x86_64")]
        Copia::Asm => Some(cosxamix_dic_mejores_asm),
        #[cfg(all(feature = "c", target_arch = "x86_64"))]
        Copia::C => Some(cosxamix_dic_mejores_c),
        #[cfg(feature = "zig")]
        Copia::Zig => {
            #[cfg(cosxamix_v3)]
            if super::zig::v3() {
                return Some(cosxamix_dic_mejores_zig_v3);
            }
            Some(cosxamix_dic_mejores_zig)
        }
        #[cfg(all(feature = "fortran", target_arch = "x86_64"))]
        Copia::Fortran => Some(cosxamix_dic_mejores_f90),
        #[cfg(all(feature = "ada", target_arch = "x86_64"))]
        Copia::Ada => Some(cosxamix_dic_mejores_ada),
        _ => None,
    }
}

/// Con la copia elegida.
pub fn mejores(c: &[f32], medio: &[f32], y: &[[f32; 8]], salida: &mut [u32]) {
    mejores_con(elegida(), c, medio, y, salida)
}

/// Con una copia concreta (para medirlas y compararlas).
pub fn mejores_con(copia: Copia, c: &[f32], medio: &[f32], y: &[[f32; 8]], salida: &mut [u32]) {
    let n = medio.len();
    assert!(
        n > 0 && n.is_multiple_of(64),
        "n = {n}: tiene que ser múltiplo de 64"
    );
    assert_eq!(c.len(), 8 * n);
    assert_eq!(y.len(), salida.len());
    assert!(
        disponibles().contains(&copia),
        "{copia:?} no está en esta compilación o CPU"
    );
    match copia {
        Copia::Escalar => escalar(c, medio, y, salida),
        #[cfg(target_arch = "x86_64")]
        Copia::Avx2 => unsafe { avx2(c, medio, y, salida) },
        otra => {
            let k = kernel_de(otra).expect("disponible sin kernel");
            unsafe {
                k(
                    c.as_ptr(),
                    medio.as_ptr(),
                    n,
                    y.as_ptr().cast(),
                    y.len(),
                    salida.as_mut_ptr(),
                )
            }
        }
    }
}

/// La referencia: un punto por vez, en el orden del contrato.
pub fn escalar(c: &[f32], medio: &[f32], y: &[[f32; 8]], salida: &mut [u32]) {
    let n = medio.len();
    for (q, o) in y.iter().zip(salida.iter_mut()) {
        let mut mejor = (f32::NEG_INFINITY, 0u32);
        for p in 0..n {
            let mut s = -medio[p];
            for l in 0..8 {
                s = q[l].mul_add(c[l * n + p], s);
            }
            if s > mejor.0 {
                mejor = (s, p as u32);
            }
        }
        *o = mejor.1;
    }
}

/// Con intrínsecos: una consulta por vez, de a 64 puntos (8 vectores
/// independientes, con las coordenadas por fuera: así las 8 cadenas de FMA
/// no se esperan). Cada carril guarda su mejor valor y su índice, en dos
/// cadenas (vectores pares e impares) para que las comparaciones tampoco se
/// encolen; al final gana el mayor, el de menor índice si empatan.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2(c: &[f32], medio: &[f32], y: &[[f32; 8]], salida: &mut [u32]) {
    use std::arch::x86_64::*;
    let n = medio.len();
    let cp = c.as_ptr();
    let mp = medio.as_ptr();
    let ocho = _mm256_set1_epi32(8);
    let cero = _mm256_setzero_ps();
    for (q, o) in y.iter().zip(salida.iter_mut()) {
        let mut mejor = [_mm256_set1_ps(f32::NEG_INFINITY); 2];
        let mut indice = [_mm256_setzero_si256(); 2];
        let mut p8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let mut p = 0;
        while p < n {
            let mut s: [__m256; 8] =
                std::array::from_fn(|v| _mm256_sub_ps(cero, _mm256_loadu_ps(mp.add(p + 8 * v))));
            for (l, yl) in q.iter().enumerate() {
                let yv = _mm256_set1_ps(*yl);
                let fila = cp.add(l * n + p);
                for (v, sv) in s.iter_mut().enumerate() {
                    *sv = _mm256_fmadd_ps(yv, _mm256_loadu_ps(fila.add(8 * v)), *sv);
                }
            }
            for (v, sv) in s.iter().enumerate() {
                let k = v & 1;
                let gana = _mm256_cmp_ps::<_CMP_GT_OQ>(*sv, mejor[k]);
                mejor[k] = _mm256_blendv_ps(mejor[k], *sv, gana);
                indice[k] = _mm256_castps_si256(_mm256_blendv_ps(
                    _mm256_castsi256_ps(indice[k]),
                    _mm256_castsi256_ps(p8),
                    gana,
                ));
                p8 = _mm256_add_epi32(p8, ocho);
            }
            p += 64;
        }
        let mut v = [0f32; 16];
        let mut i = [0u32; 16];
        for k in 0..2 {
            _mm256_storeu_ps(v.as_mut_ptr().add(8 * k), mejor[k]);
            _mm256_storeu_si256(i.as_mut_ptr().add(8 * k).cast(), indice[k]);
        }
        let mut r = (v[0], i[0]);
        for k in 1..16 {
            if v[k] > r.0 || (v[k] == r.0 && i[k] < r.1) {
                r = (v[k], i[k]);
            }
        }
        *o = r.1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caso(n: usize, m: usize, semilla: u64) -> (Vec<f32>, Vec<f32>, Vec<[f32; 8]>) {
        let mut a = crate::daiss::Azar::con_semilla(semilla);
        let puntos: Vec<[f32; 8]> = (0..n)
            .map(|_| std::array::from_fn(|_| a.normales(1.0).0))
            .collect();
        let mut c = vec![0f32; 8 * n];
        for (p, x) in puntos.iter().enumerate() {
            for l in 0..8 {
                c[l * n + p] = x[l];
            }
        }
        let medio = puntos
            .iter()
            .map(|x| x.iter().map(|v| v * v).sum::<f32>() / 2.0)
            .collect();
        let y = (0..m)
            .map(|_| std::array::from_fn(|_| a.normales(1.0).0))
            .collect();
        (c, medio, y)
    }

    #[test]
    fn todas_las_copias_dan_los_mismos_indices() {
        let (c, medio, y) = caso(4096, 300, 0xD1C);
        let mut referencia = vec![0u32; y.len()];
        escalar(&c, &medio, &y, &mut referencia);
        // Es de verdad el más cercano.
        for (q, &i) in y.iter().zip(&referencia).take(20) {
            let d = |p: usize| {
                (0..8)
                    .map(|l| (q[l] - c[l * 4096 + p]).powi(2))
                    .sum::<f32>()
            };
            let i = i as usize;
            assert!((0..4096).all(|p| d(p) >= d(i) - 1e-4));
        }
        for copia in disponibles() {
            let mut s = vec![0u32; y.len()];
            mejores_con(copia, &c, &medio, &y, &mut s);
            assert_eq!(s, referencia, "{copia:?}");
        }
    }

    #[test]
    fn los_empates_van_al_indice_menor() {
        // Todos los puntos iguales: todos empatan.
        let n = 64;
        let c = vec![0.5f32; 8 * n];
        let medio = vec![1.0f32; n];
        let y = vec![[1.0f32; 8]; 5];
        for copia in disponibles() {
            let mut s = vec![9u32; 5];
            mejores_con(copia, &c, &medio, &y, &mut s);
            assert_eq!(s, vec![0; 5], "{copia:?}");
        }
    }
}
