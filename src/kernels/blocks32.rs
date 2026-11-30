//! Los kernels fusionados de Q5_0 y Q8_0 —bloques de 32—, en todos los
//! lenguajes de la frontera (DECISIONES §56).
//!
//! Q5_0: 22 bytes por bloque, la escala en `f16`, 4 bytes `qh` con el quinto
//! bit de cada valor y 16 de nibbles; el valor es `u − 16`. Q8_0: 34 bytes, la
//! escala y 32 valores en `i8`. Son los de la mayoría de las matrices del 0,5B
//! (§49) y los del caché de claves y valores (§53).
//!
//! - la referencia en Rust: [`super::scalar::dot_q5_0_i8`] y `dot_q8_0_i8`;
//! - intrínsecos AVX2: [`super::x86::dot_q5_0_i8_avx2`] y `dot_q8_0_i8_avx2`;
//! - C (`kernels/blocks32_avx2.c`): el mismo algoritmo, traducido;
//! - ensamblador (`kernels/blocks32_avx2_*.s`): el quinto bit con `pdep` de
//!   BMI2 y el valor con su signo, sin la corrección con la suma de la
//!   entrada; Q8_0 de a dos bloques con dos acumuladores;
//! - Zig (`kernels/blocks32.zig`), con `@Vector`, escrito simple;
//! - Fortran (`kernels/blocks32.f90`), bucles comunes que vectoriza gfortran.
//!
//! `COSXAMIX_BLOQUES32` elige uno, para medir: `escalar`, `avx2`, `asm`, `c`,
//! `zig` o `fortran`. Por defecto, los intrínsecos: los kernels de varias
//! filas (§50) son los de Rust, y la especulativa pide que una fila y varias
//! den lo mismo bit a bit.

use std::sync::OnceLock;

/// Los dos formatos.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Formato {
    Q5_0,
    Q8_0,
}

impl Formato {
    pub fn bytes_por_bloque(self) -> usize {
        match self {
            Formato::Q5_0 => 22,
            Formato::Q8_0 => 34,
        }
    }
}

/// Los lenguajes en los que está escrito.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Copia {
    Escalar,
    Avx2,
    Asm,
    C,
    Zig,
    Fortran,
}

#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
std::arch::global_asm!(include_str!("../../kernels/blocks32_avx2_win64.s"));

#[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
std::arch::global_asm!(include_str!("../../kernels/blocks32_avx2_sysv.s"));

/// La forma de todas las copias que no están en Rust.
type Kernel = unsafe extern "C" fn(*const u8, *const i8, *const f32, *const f32, usize) -> f32;

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    fn cosxamix_q5_0_asm(b: *const u8, q: *const i8, e: *const f32, s: *const f32, n: usize)
        -> f32;
    fn cosxamix_q8_0_asm(b: *const u8, q: *const i8, e: *const f32, s: *const f32, n: usize)
        -> f32;
}

#[cfg(all(feature = "c", target_arch = "x86_64"))]
unsafe extern "C" {
    fn cosxamix_q5_0_c(b: *const u8, q: *const i8, e: *const f32, s: *const f32, n: usize) -> f32;
    fn cosxamix_q8_0_c(b: *const u8, q: *const i8, e: *const f32, s: *const f32, n: usize) -> f32;
}

#[cfg(feature = "zig")]
unsafe extern "C" {
    fn cosxamix_q5_0_zig(b: *const u8, q: *const i8, e: *const f32, s: *const f32, n: usize)
        -> f32;
    fn cosxamix_q8_0_zig(b: *const u8, q: *const i8, e: *const f32, s: *const f32, n: usize)
        -> f32;
}

#[cfg(all(feature = "zig", cosxamix_v3))]
unsafe extern "C" {
    fn cosxamix_q5_0_zig_v3(
        b: *const u8,
        q: *const i8,
        e: *const f32,
        s: *const f32,
        n: usize,
    ) -> f32;
    fn cosxamix_q8_0_zig_v3(
        b: *const u8,
        q: *const i8,
        e: *const f32,
        s: *const f32,
        n: usize,
    ) -> f32;
}

#[cfg(all(feature = "fortran", target_arch = "x86_64"))]
unsafe extern "C" {
    fn cosxamix_q5_0_f90(b: *const u8, q: *const i8, e: *const f32, s: *const f32, n: usize)
        -> f32;
    fn cosxamix_q8_0_f90(b: *const u8, q: *const i8, e: *const f32, s: *const f32, n: usize)
        -> f32;
}

/// Si la CPU tiene BMI2, que pide el `pdep` del ensamblador.
#[cfg(target_arch = "x86_64")]
fn cpu_bmi2() -> bool {
    static HAY: OnceLock<bool> = OnceLock::new();
    *HAY.get_or_init(|| std::arch::is_x86_feature_detected!("bmi2"))
}

/// Las copias que esta compilación trae y esta CPU puede correr.
pub fn disponibles() -> Vec<Copia> {
    #[allow(unused_mut)]
    let mut v = vec![Copia::Escalar];
    #[cfg(target_arch = "x86_64")]
    if super::cpu_avx2() {
        v.push(Copia::Avx2);
        if cpu_bmi2() {
            v.push(Copia::Asm);
        }
        #[cfg(feature = "c")]
        v.push(Copia::C);
        // El de Fortran se compila para x86-64-v3.
        #[cfg(feature = "fortran")]
        v.push(Copia::Fortran);
    }
    #[cfg(feature = "zig")]
    v.push(Copia::Zig);
    v
}

/// La que se usa: la de `COSXAMIX_BLOQUES32` si está disponible; si no, los
/// intrínsecos, o la referencia si el proyecto pide la escalar.
pub fn elegida() -> Copia {
    static COPIA: OnceLock<Copia> = OnceLock::new();
    *COPIA.get_or_init(|| {
        let hay = disponibles();
        let pedida = std::env::var("COSXAMIX_BLOQUES32").ok().and_then(|v| {
            match v.to_lowercase().as_str() {
                "escalar" => Some(Copia::Escalar),
                "avx2" => Some(Copia::Avx2),
                "asm" => Some(Copia::Asm),
                "c" => Some(Copia::C),
                "zig" => Some(Copia::Zig),
                "fortran" => Some(Copia::Fortran),
                _ => None,
            }
        });
        if let Some(p) = pedida.filter(|p| hay.contains(p)) {
            return p;
        }
        if super::elegido() == super::Backend::Escalar {
            return Copia::Escalar;
        }
        for preferida in [Copia::Avx2, Copia::Zig] {
            if hay.contains(&preferida) {
                return preferida;
            }
        }
        Copia::Escalar
    })
}

/// El kernel de una copia que no está en Rust, si es de esas.
// En ARM sin `zig` no queda ninguna copia de afuera, y `formato` no se usa.
#[cfg_attr(
    not(any(target_arch = "x86_64", feature = "zig")),
    allow(unused_variables)
)]
fn kernel_de(formato: Formato, copia: Copia) -> Option<Kernel> {
    let q5 = formato == Formato::Q5_0;
    match copia {
        #[cfg(target_arch = "x86_64")]
        Copia::Asm => Some(if q5 {
            cosxamix_q5_0_asm
        } else {
            cosxamix_q8_0_asm
        }),
        #[cfg(all(feature = "c", target_arch = "x86_64"))]
        Copia::C => Some(if q5 { cosxamix_q5_0_c } else { cosxamix_q8_0_c }),
        #[cfg(all(feature = "fortran", target_arch = "x86_64"))]
        Copia::Fortran => Some(if q5 {
            cosxamix_q5_0_f90
        } else {
            cosxamix_q8_0_f90
        }),
        #[cfg(feature = "zig")]
        Copia::Zig => {
            #[cfg(cosxamix_v3)]
            if super::zig::v3() {
                return Some(if q5 {
                    cosxamix_q5_0_zig_v3
                } else {
                    cosxamix_q8_0_zig_v3
                });
            }
            Some(if q5 {
                cosxamix_q5_0_zig
            } else {
                cosxamix_q8_0_zig
            })
        }
        _ => None,
    }
}

/// Una fila con una copia dada. `xq` en [-127, 127]; `xs`, la suma de cada
/// bloque de la entrada (la usan la referencia y los intrínsecos de Q5_0).
pub fn dot_con(
    formato: Formato,
    copia: Copia,
    bloques: &[u8],
    xq: &[i8],
    xe: &[f32],
    xs: &[f32],
) -> f32 {
    assert!(
        xq.len().is_multiple_of(32),
        "{formato:?}: la fila tiene que ser múltiplo de 32"
    );
    assert_eq!(xe.len(), xq.len() / 32, "{formato:?}: faltan escalas");
    assert_eq!(xs.len(), xe.len(), "{formato:?}: faltan sumas");
    assert!(
        bloques.len() >= xq.len() / 32 * formato.bytes_por_bloque(),
        "{formato:?}: faltan bytes de pesos"
    );
    if let Some(k) = kernel_de(formato, copia) {
        // SAFETY: las longitudes se comprobaron arriba, y `disponibles` solo
        // ofrece lo que la CPU puede correr.
        return unsafe {
            k(
                bloques.as_ptr(),
                xq.as_ptr(),
                xe.as_ptr(),
                xs.as_ptr(),
                xq.len() / 32,
            )
        };
    }
    #[cfg(target_arch = "x86_64")]
    if copia == Copia::Avx2 {
        // SAFETY: `Avx2` solo se ofrece si la CPU lo tiene.
        return unsafe {
            match formato {
                Formato::Q5_0 => super::x86::dot_q5_0_i8_avx2(bloques, xq, xe, xs),
                Formato::Q8_0 => super::x86::dot_q8_0_i8_avx2(bloques, xq, xe, xs),
            }
        };
    }
    match formato {
        Formato::Q5_0 => super::scalar::dot_q5_0_i8(bloques, xq, xe, xs),
        Formato::Q8_0 => super::scalar::dot_q8_0_i8(bloques, xq, xe, xs),
    }
}

/// Una fila con la copia elegida.
#[inline]
pub fn dot(formato: Formato, bloques: &[u8], xq: &[i8], xe: &[f32], xs: &[f32]) -> f32 {
    dot_con(formato, elegida(), bloques, xq, xe, xs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fila(formato: Formato, n_bloques: usize, semilla: u64) -> (Vec<u8>, Vec<i8>, Vec<f32>) {
        let n = n_bloques * 32;
        let mut azar = crate::daiss::Azar::con_semilla(semilla);
        // Bytes al azar con una escala f16 de verdad en cada bloque (entre
        // 0,001 y 0,06): no hay cuantizador de Q5_0, y para el kernel da lo
        // mismo de dónde salen los bits.
        let bpb = formato.bytes_por_bloque();
        let mut pesos: Vec<u8> = (0..n_bloques * bpb)
            .map(|_| azar.siguiente() as u8)
            .collect();
        for bl in pesos.chunks_exact_mut(bpb) {
            let h = 0x1400u16 + (azar.siguiente() % 0x1000) as u16;
            bl[..2].copy_from_slice(&h.to_le_bytes());
        }
        let xq: Vec<i8> = (0..n)
            .map(|_| ((azar.siguiente() % 255) as i32 - 127) as i8)
            .collect();
        let xe: Vec<f32> = (0..n / 32).map(|_| azar.normales(0.1).0.abs()).collect();
        (pesos, xq, xe)
    }

    fn sumas(xq: &[i8]) -> Vec<f32> {
        xq.chunks(32)
            .map(|c| c.iter().map(|v| i32::from(*v)).sum::<i32>() as f32)
            .collect()
    }

    /// Todas las copias contra la referencia, con los extremos de la entrada
    /// y, en Q5_0, `qh` en todos unos, y bytes de pesos cualesquiera.
    #[test]
    fn todas_las_copias_dan_lo_mismo_que_la_referencia() {
        for formato in [Formato::Q5_0, Formato::Q8_0] {
            let bpb = formato.bytes_por_bloque();
            for n_bloques in [1, 2, 3, 7, 28, 344] {
                let (mut pesos, mut xq, xe) = fila(formato, n_bloques, 21 + n_bloques as u64);
                for caso in 0..4 {
                    if caso == 1 {
                        xq.iter_mut().enumerate().for_each(|(i, v)| {
                            *v = if i % 2 == 0 { 127 } else { -127 };
                        });
                    }
                    if caso == 2 && formato == Formato::Q5_0 {
                        for bl in pesos.chunks_exact_mut(bpb) {
                            bl[2..6].fill(0xFF);
                        }
                    }
                    if caso == 3 {
                        for bl in pesos.chunks_exact_mut(bpb) {
                            for (i, b) in bl[2..].iter_mut().enumerate() {
                                *b = (i * 73 + 29) as u8;
                            }
                        }
                    }
                    let xs = sumas(&xq);
                    let r = dot_con(formato, Copia::Escalar, &pesos, &xq, &xe, &xs);
                    assert!(r.is_finite());
                    for copia in disponibles() {
                        let v = dot_con(formato, copia, &pesos, &xq, &xe, &xs);
                        assert!(
                            (v - r).abs() / r.abs().max(1.0) < 1e-4,
                            "{formato:?} {copia:?}, {n_bloques} bloques, caso {caso}: {v} contra {r}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sin_bloques_da_cero() {
        for formato in [Formato::Q5_0, Formato::Q8_0] {
            for copia in disponibles() {
                assert_eq!(dot_con(formato, copia, &[], &[], &[], &[]), 0.0);
            }
        }
    }

    #[test]
    #[should_panic(expected = "faltan bytes")]
    fn sin_bytes_suficientes_no_lee_de_mas() {
        let xq = vec![0i8; 32];
        dot(Formato::Q8_0, &[0u8; 33], &xq, &[0.0], &[0.0]);
    }
}
