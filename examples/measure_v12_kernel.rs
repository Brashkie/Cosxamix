// SPDX-License-Identifier: GPL-3.0-or-later
//! ¿En qué se va el tiempo del kernel de V12? (DECISIONES §68)
//!
//! Variantes del producto de una fila en AVX2 sobre una matriz real del
//! Qwen3-4B, de un hilo (para contar ns por tramo de 32 pesos sin que el
//! otro hilo del núcleo esconda nada) y de 12. Las que dan el resultado de
//! verdad se comparan bit a bit con la referencia; las otras («tabla
//! chica», «sin tablas») cambian los puntos y solo valen por el tiempo.
//!
//!     cargo run --release --example measure_v12_kernel

// Las variantes son de AVX2: en otra arquitectura no hay nada que medir.
#[cfg(not(target_arch = "x86_64"))]
fn main() {
    eprintln!("measure_v12_kernel mide kernels de AVX2: solo corre en x86-64");
}

#[cfg(target_arch = "x86_64")]
fn main() -> Result<(), String> {
    x86::main()
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::path::Path;
    use std::time::Instant;

    use rayon::prelude::*;

    use cosxamix::gguf::{Gguf, Pesos, TipoGgml};
    use cosxamix::quant::{cuantizar_bloques, descuantizar};
    use cosxamix::v12::{self, Diccionarios, Entrada, BYTES_BLOQUE, PESOS_BLOQUE};

    const V12: &str = "modelos/qwen3-4b-instruct-2507-v12.gguf";
    const F16: &str = "modelos/qwen3-4b-instruct-2507-f16.gguf";
    const MATRICES: [&str; 3] = [
        "blk.18.ffn_up.weight",
        "blk.18.ffn_down.weight",
        "blk.18.attn_q.weight",
    ];

    #[derive(Clone, Copy, PartialEq)]
    enum Puntos {
        /// Los de verdad.
        Tabla,
        /// El índice recortado a 64 puntos: la tabla siempre en L1.
        Chica,
        /// Sin leer tablas: el punto es el índice repetido.
        Sin,
    }

    #[inline(always)]
    unsafe fn suma_i32(v: __m256i) -> i32 {
        let a = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let b = _mm_add_epi32(a, _mm_shuffle_epi32::<0b01_00_11_10>(a));
        let c = _mm_add_epi32(b, _mm_shuffle_epi32::<0b10_11_00_01>(b));
        _mm_cvtsi128_si32(c)
    }

    #[inline(always)]
    unsafe fn cierre(
        d: &Diccionarios,
        bloque: &[u8],
        a1: __m256i,
        a2: __m256i,
        e: f32,
        total: &mut f64,
    ) {
        let (d1, d2) = (suma_i32(a1), suma_i32(a2));
        let (s1, s2) = v12::escalas(bloque);
        let c1 = s1 * d.pasos[0] * e;
        let c2 = s2 * d.pasos[1] * e;
        *total += d1 as f64 * c1 as f64;
        *total += d2 as f64 * c2 as f64;
    }

    #[inline(always)]
    unsafe fn tramo(a: __m256i, x: __m256i, ax: __m256i, q: __m256i) -> __m256i {
        let unos = _mm256_set1_epi16(1);
        _mm256_add_epi32(
            a,
            _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(q, x)), unos),
        )
    }

    /// La de hoy: cuatro lecturas sueltas por etapa y `set_epi64x`.
    #[target_feature(enable = "avx2")]
    unsafe fn sueltas<const MODO: u8>(d: &Diccionarios, fila: &[u8], xq: &[i8], xe: &[f32]) -> f32 {
        let modo = match MODO {
            0 => Puntos::Tabla,
            1 => Puntos::Chica,
            _ => Puntos::Sin,
        };
        let t1 = d.tablas[0].as_ptr() as *const i64;
        let t2 = d.tablas[1].as_ptr() as *const i64;
        let mascara = if modo == Puntos::Chica { 63 } else { 0xFFF };
        let mut total = 0f64;
        for (b, bloque) in fila.as_chunks::<BYTES_BLOQUE>().0.iter().enumerate() {
            let p = bloque.as_ptr();
            let (mut a1, mut a2) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for c in 0..8 {
                let v = |g: usize| (p.add(12 * c + 3 * g) as *const u32).read_unaligned();
                let (v0, v1, v2, v3) = (v(0), v(1), v(2), v(3));
                let x = _mm256_loadu_si256(
                    xq.as_ptr().add(b * PESOS_BLOQUE + 32 * c) as *const __m256i
                );
                let ax = _mm256_sign_epi8(x, x);
                let (q1, q2) = if modo == Puntos::Sin {
                    let w = |v: u32| v as i64;
                    (
                        _mm256_set_epi64x(w(v3), w(v2), w(v1), w(v0)),
                        _mm256_set_epi64x(w(v3 >> 8), w(v2 >> 8), w(v1 >> 8), w(v0 >> 8)),
                    )
                } else {
                    let i1 = |w: u32| *t1.add((w & mascara) as usize);
                    let i2 = |w: u32| *t2.add((w >> 12 & mascara) as usize);
                    (
                        _mm256_set_epi64x(i1(v3), i1(v2), i1(v1), i1(v0)),
                        _mm256_set_epi64x(i2(v3), i2(v2), i2(v1), i2(v0)),
                    )
                };
                a1 = tramo(a1, x, ax, q1);
                a2 = tramo(a2, x, ax, q2);
            }
            cierre(d, bloque, a1, a2, *xe.get_unchecked(b), &mut total);
        }
        total as f32
    }

    /// Los 4 índices de un tramo en un registro: 16 bytes desde `p` (el último
    /// tramo termina en el byte 100, el fin del bloque), cada grupo de 3 bytes a
    /// un entero de 32.
    #[inline(always)]
    unsafe fn indices4(p: *const u8) -> (__m128i, __m128i) {
        let crudo = _mm_loadu_si128(p as *const __m128i);
        let orden = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
        let v = _mm_shuffle_epi8(crudo, orden);
        (
            _mm_and_si128(v, _mm_set1_epi32(0xFFF)),
            _mm_srli_epi32::<12>(v),
        )
    }

    /// Con `vpgatherdq`: una instrucción por etapa trae los 4 puntos.
    #[target_feature(enable = "avx2")]
    unsafe fn juntas(d: &Diccionarios, fila: &[u8], xq: &[i8], xe: &[f32]) -> f32 {
        let t1 = d.tablas[0].as_ptr() as *const i64;
        let t2 = d.tablas[1].as_ptr() as *const i64;
        let mut total = 0f64;
        for (b, bloque) in fila.as_chunks::<BYTES_BLOQUE>().0.iter().enumerate() {
            let p = bloque.as_ptr();
            let (mut a1, mut a2) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for c in 0..8 {
                let (j1, j2) = indices4(p.add(12 * c));
                let q1 = _mm256_i32gather_epi64::<8>(t1, j1);
                let q2 = _mm256_i32gather_epi64::<8>(t2, j2);
                let x = _mm256_loadu_si256(
                    xq.as_ptr().add(b * PESOS_BLOQUE + 32 * c) as *const __m256i
                );
                let ax = _mm256_sign_epi8(x, x);
                a1 = tramo(a1, x, ax, q1);
                a2 = tramo(a2, x, ax, q2);
            }
            cierre(d, bloque, a1, a2, *xe.get_unchecked(b), &mut total);
        }
        total as f32
    }

    /// Las dos escalas f16 con F16C (`vcvtph2ps`), exacto como `v12::escalas`.
    #[inline(always)]
    unsafe fn escalas_f16c(p: *const u8) -> (f32, f32) {
        let v = _mm_cvtph_ps(_mm_cvtsi32_si128(
            (p.add(96) as *const i32).read_unaligned(),
        ));
        (_mm_cvtss_f32(v), _mm_cvtss_f32(_mm_movehdup_ps(v)))
    }

    /// La de hoy con recortes, de a uno: F16C para las escalas (siempre), los
    /// índices leídos como u16 (`IDX16`), |x| calculado una vez por entrada
    /// (`ABS`), y los puntos armados con `vpbroadcastq` + `vpblendd` (`BLEND`).
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn recortada<const IDX16: bool, const ABS: bool, const BLEND: bool>(
        d: &Diccionarios,
        fila: &[u8],
        xq: &[i8],
        axq: &[i8],
        xe: &[f32],
    ) -> f32 {
        let t1 = d.tablas[0].as_ptr() as *const i64;
        let t2 = d.tablas[1].as_ptr() as *const i64;
        let (p1, p2) = (d.pasos[0], d.pasos[1]);
        let mut total = 0f64;
        let bloques = fila.len() / BYTES_BLOQUE;
        let base = fila.as_ptr();
        for b in 0..bloques {
            let p = base.add(b * BYTES_BLOQUE);
            let (mut a1, mut a2) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for c in 0..8 {
                let g = p.add(12 * c);
                let (i, j): ([usize; 4], [usize; 4]) = if IDX16 {
                    let u = |o: usize| (g.add(o) as *const u16).read_unaligned() as usize;
                    (
                        [u(0) & 0xFFF, u(3) & 0xFFF, u(6) & 0xFFF, u(9) & 0xFFF],
                        [u(1) >> 4, u(4) >> 4, u(7) >> 4, u(10) >> 4],
                    )
                } else {
                    let v = |o: usize| (g.add(o) as *const u32).read_unaligned() as usize;
                    let (v0, v1, v2, v3) = (v(0), v(3), v(6), v(9));
                    (
                        [v0 & 0xFFF, v1 & 0xFFF, v2 & 0xFFF, v3 & 0xFFF],
                        [
                            v0 >> 12 & 0xFFF,
                            v1 >> 12 & 0xFFF,
                            v2 >> 12 & 0xFFF,
                            v3 >> 12 & 0xFFF,
                        ],
                    )
                };
                let armar = |t: *const i64, k: [usize; 4]| {
                    if BLEND {
                        let b0 = _mm256_set1_epi64x(*t.add(k[0]));
                        let b1 = _mm256_set1_epi64x(*t.add(k[1]));
                        let b2 = _mm256_set1_epi64x(*t.add(k[2]));
                        let b3 = _mm256_set1_epi64x(*t.add(k[3]));
                        let q = _mm256_blend_epi32::<0b0000_1100>(b0, b1);
                        let q = _mm256_blend_epi32::<0b0011_0000>(q, b2);
                        _mm256_blend_epi32::<0b1100_0000>(q, b3)
                    } else {
                        _mm256_set_epi64x(*t.add(k[3]), *t.add(k[2]), *t.add(k[1]), *t.add(k[0]))
                    }
                };
                let q1 = armar(t1, i);
                let q2 = armar(t2, j);
                let o = b * PESOS_BLOQUE + 32 * c;
                let x = _mm256_loadu_si256(xq.as_ptr().add(o) as *const __m256i);
                let ax = if ABS {
                    _mm256_loadu_si256(axq.as_ptr().add(o) as *const __m256i)
                } else {
                    _mm256_sign_epi8(x, x)
                };
                a1 = tramo(a1, x, ax, q1);
                a2 = tramo(a2, x, ax, q2);
            }
            let (d1, d2) = (suma_i32(a1), suma_i32(a2));
            let (s1, s2) = escalas_f16c(p);
            let e = *xe.get_unchecked(b);
            let c1 = s1 * p1 * e;
            let c2 = s2 * p2 * e;
            total += d1 as f64 * c1 as f64;
            total += d2 as f64 * c2 as f64;
        }
        total as f32
    }

    /// Puntos y entrada en i16 (§69): `vpmaddwd` multiplica y suma de a pares
    /// sin `vpsignb` ni `vpmaddubsw`, y dos puntos de 16 bytes se juntan con
    /// `vinserti128` desde memoria, que no usa el puerto de las mezclas. Los
    /// productos de pares son los mismos enteros, así que da lo mismo bit a bit.
    /// Las tablas pasan de 32 a 64 KB cada una; la entrada en i16 se arma una vez.
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn anchas<const IDX16: bool>(
        t16: [&[[i16; 8]]; 2],
        pasos: [f32; 2],
        fila: &[u8],
        x16: &[i16],
        xe: &[f32],
    ) -> f32 {
        let t1 = t16[0].as_ptr() as *const __m128i;
        let t2 = t16[1].as_ptr() as *const __m128i;
        let mut total = 0f64;
        let bloques = fila.len() / BYTES_BLOQUE;
        let base = fila.as_ptr();
        let xp = x16.as_ptr();
        for b in 0..bloques {
            let p = base.add(b * BYTES_BLOQUE);
            let (mut a1, mut a2) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for c in 0..8 {
                let g = p.add(12 * c);
                let (i, j): ([usize; 4], [usize; 4]) = if IDX16 {
                    let u = |o: usize| (g.add(o) as *const u16).read_unaligned() as usize;
                    (
                        [u(0) & 0xFFF, u(3) & 0xFFF, u(6) & 0xFFF, u(9) & 0xFFF],
                        [u(1) >> 4, u(4) >> 4, u(7) >> 4, u(10) >> 4],
                    )
                } else {
                    let v = |o: usize| (g.add(o) as *const u32).read_unaligned() as usize;
                    let (v0, v1, v2, v3) = (v(0), v(3), v(6), v(9));
                    (
                        [v0 & 0xFFF, v1 & 0xFFF, v2 & 0xFFF, v3 & 0xFFF],
                        [
                            v0 >> 12 & 0xFFF,
                            v1 >> 12 & 0xFFF,
                            v2 >> 12 & 0xFFF,
                            v3 >> 12 & 0xFFF,
                        ],
                    )
                };
                let par = |t: *const __m128i, a: usize, b: usize| {
                    _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(t.add(a))),
                        _mm_loadu_si128(t.add(b)),
                    )
                };
                let o = b * PESOS_BLOQUE + 32 * c;
                let xa = _mm256_loadu_si256(xp.add(o) as *const __m256i);
                let xb = _mm256_loadu_si256(xp.add(o + 16) as *const __m256i);
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(xa, par(t1, i[0], i[1])));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(xb, par(t1, i[2], i[3])));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(xa, par(t2, j[0], j[1])));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(xb, par(t2, j[2], j[3])));
            }
            let (d1, d2) = (suma_i32(a1), suma_i32(a2));
            let (s1, s2) = escalas_f16c(p);
            let e = *xe.get_unchecked(b);
            let c1 = s1 * pasos[0] * e;
            let c2 = s2 * pasos[1] * e;
            total += d1 as f64 * c1 as f64;
            total += d2 as f64 * c2 as f64;
        }
        total as f32
    }

    /// La del motor con los puntos buscados `ADELANTO` tramos antes de usarlos:
    /// la cadena índice → tabla → armado → `vpmaddubsw` → `vpmaddwd` es larga, y
    /// si la cola de espera del procesador no alcanza para solapar tramos, cada
    /// tramo paga la cadena entera. Recorre los tramos de la fila de corrido
    /// (`x` es contigua: el tramo `t` empieza en `32 t`) y cierra cada bloque
    /// cada 8; la cuenta y el orden son los del motor, así que da lo mismo bit a
    /// bit.
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn adelantada<const ADELANTO: usize>(
        d: &Diccionarios,
        fila: &[u8],
        xq: &[i8],
        xe: &[f32],
    ) -> f32 {
        let t1 = d.tablas[0].as_ptr() as *const i64;
        let t2 = d.tablas[1].as_ptr() as *const i64;
        let (p1, p2) = (d.pasos[0], d.pasos[1]);
        let base = fila.as_ptr();
        let n = fila.len() / BYTES_BLOQUE * 8;
        let puntos = |t: usize| {
            let g = base.add(t / 8 * BYTES_BLOQUE + 12 * (t % 8));
            let v = |o: usize| (g.add(o) as *const u32).read_unaligned() as usize;
            let (v0, v1, v2, v3) = (v(0), v(3), v(6), v(9));
            let i1 = |w: usize| *t1.add(w & 0xFFF);
            let i2 = |w: usize| *t2.add(w >> 12 & 0xFFF);
            (
                _mm256_set_epi64x(i1(v3), i1(v2), i1(v1), i1(v0)),
                _mm256_set_epi64x(i2(v3), i2(v2), i2(v1), i2(v0)),
            )
        };
        let mut cola = [(_mm256_setzero_si256(), _mm256_setzero_si256()); ADELANTO];
        for (t, q) in cola.iter_mut().enumerate().take(n) {
            *q = puntos(t);
        }
        let mut total = 0f64;
        let (mut a1, mut a2) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        for t in 0..n {
            let (q1, q2) = cola[t % ADELANTO];
            if t + ADELANTO < n {
                cola[t % ADELANTO] = puntos(t + ADELANTO);
            }
            let x = _mm256_loadu_si256(xq.as_ptr().add(32 * t) as *const __m256i);
            let ax = _mm256_sign_epi8(x, x);
            a1 = tramo(a1, x, ax, q1);
            a2 = tramo(a2, x, ax, q2);
            if t % 8 == 7 {
                let b = t / 8;
                let (d1, d2) = (suma_i32(a1), suma_i32(a2));
                let (s1, s2) = escalas_f16c(base.add(b * BYTES_BLOQUE));
                let e = *xe.get_unchecked(b);
                let c1 = s1 * p1 * e;
                let c2 = s2 * p2 * e;
                total += d1 as f64 * c1 as f64;
                total += d2 as f64 * c2 as f64;
                a1 = _mm256_setzero_si256();
                a2 = _mm256_setzero_si256();
            }
        }
        total as f32
    }

    /// La del motor con `R` filas a la vez y la misma entrada: las cadenas de
    /// cada fila son independientes, así que el procesador puede solapar una
    /// con otra; `x` y `|x|` se leen una vez para las `R`. Cada fila hace la
    /// cuenta del motor en el mismo orden, así que da lo mismo bit a bit.
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn varias<const R: usize>(
        d: &Diccionarios,
        filas: [&[u8]; R],
        xq: &[i8],
        xe: &[f32],
    ) -> [f32; R] {
        let t1 = d.tablas[0].as_ptr() as *const i64;
        let t2 = d.tablas[1].as_ptr() as *const i64;
        let (p1, p2) = (d.pasos[0], d.pasos[1]);
        let bloques = filas[0].len() / BYTES_BLOQUE;
        let mut total = [0f64; R];
        for b in 0..bloques {
            let mut a1 = [_mm256_setzero_si256(); R];
            let mut a2 = [_mm256_setzero_si256(); R];
            for c in 0..8 {
                let x = _mm256_loadu_si256(
                    xq.as_ptr().add(b * PESOS_BLOQUE + 32 * c) as *const __m256i
                );
                let ax = _mm256_sign_epi8(x, x);
                for r in 0..R {
                    let g = filas[r].as_ptr().add(b * BYTES_BLOQUE + 12 * c);
                    let v = |o: usize| (g.add(o) as *const u32).read_unaligned() as usize;
                    let (v0, v1, v2, v3) = (v(0), v(3), v(6), v(9));
                    let i1 = |w: usize| *t1.add(w & 0xFFF);
                    let i2 = |w: usize| *t2.add(w >> 12 & 0xFFF);
                    let q1 = _mm256_set_epi64x(i1(v3), i1(v2), i1(v1), i1(v0));
                    let q2 = _mm256_set_epi64x(i2(v3), i2(v2), i2(v1), i2(v0));
                    a1[r] = tramo(a1[r], x, ax, q1);
                    a2[r] = tramo(a2[r], x, ax, q2);
                }
            }
            let e = *xe.get_unchecked(b);
            for r in 0..R {
                let (d1, d2) = (suma_i32(a1[r]), suma_i32(a2[r]));
                let (s1, s2) = escalas_f16c(filas[r].as_ptr().add(b * BYTES_BLOQUE));
                let c1 = s1 * p1 * e;
                let c2 = s2 * p2 * e;
                total[r] += d1 as f64 * c1 as f64;
                total[r] += d2 as f64 * c2 as f64;
            }
        }
        total.map(|t| t as f32)
    }

    /// [`varias`] con los puntos y la entrada en i16, como [`anchas`].
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn varias_anchas<const R: usize>(
        t16: [&[[i16; 8]]; 2],
        pasos: [f32; 2],
        filas: [&[u8]; R],
        x16: &[i16],
        xe: &[f32],
    ) -> [f32; R] {
        let t1 = t16[0].as_ptr() as *const __m128i;
        let t2 = t16[1].as_ptr() as *const __m128i;
        let bloques = filas[0].len() / BYTES_BLOQUE;
        let xp = x16.as_ptr();
        let mut total = [0f64; R];
        let par = |t: *const __m128i, a: usize, b: usize| {
            _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_loadu_si128(t.add(a))),
                _mm_loadu_si128(t.add(b)),
            )
        };
        for b in 0..bloques {
            let mut a1 = [_mm256_setzero_si256(); R];
            let mut a2 = [_mm256_setzero_si256(); R];
            for c in 0..8 {
                let o = b * PESOS_BLOQUE + 32 * c;
                let xa = _mm256_loadu_si256(xp.add(o) as *const __m256i);
                let xb = _mm256_loadu_si256(xp.add(o + 16) as *const __m256i);
                for r in 0..R {
                    let g = filas[r].as_ptr().add(b * BYTES_BLOQUE + 12 * c);
                    let v = |o: usize| (g.add(o) as *const u32).read_unaligned() as usize;
                    let (v0, v1, v2, v3) = (v(0), v(3), v(6), v(9));
                    let i = [v0 & 0xFFF, v1 & 0xFFF, v2 & 0xFFF, v3 & 0xFFF];
                    let j = [
                        v0 >> 12 & 0xFFF,
                        v1 >> 12 & 0xFFF,
                        v2 >> 12 & 0xFFF,
                        v3 >> 12 & 0xFFF,
                    ];
                    a1[r] = _mm256_add_epi32(a1[r], _mm256_madd_epi16(xa, par(t1, i[0], i[1])));
                    a1[r] = _mm256_add_epi32(a1[r], _mm256_madd_epi16(xb, par(t1, i[2], i[3])));
                    a2[r] = _mm256_add_epi32(a2[r], _mm256_madd_epi16(xa, par(t2, j[0], j[1])));
                    a2[r] = _mm256_add_epi32(a2[r], _mm256_madd_epi16(xb, par(t2, j[2], j[3])));
                }
            }
            let e = *xe.get_unchecked(b);
            for r in 0..R {
                let (d1, d2) = (suma_i32(a1[r]), suma_i32(a2[r]));
                let (s1, s2) = escalas_f16c(filas[r].as_ptr().add(b * BYTES_BLOQUE));
                let c1 = s1 * pasos[0] * e;
                let c2 = s2 * pasos[1] * e;
                total[r] += d1 as f64 * c1 as f64;
                total[r] += d2 as f64 * c2 as f64;
            }
        }
        total.map(|t| t as f32)
    }

    /// Los diccionarios y una entrada en i16, para [`anchas`].
    struct Anchos {
        t: [Vec<[i16; 8]>; 2],
        x: Vec<i16>,
    }

    impl Anchos {
        fn nuevos(d: &Diccionarios, e: &Entrada) -> Self {
            let t = |k: usize| d.tablas[k].iter().map(|p| p.map(i16::from)).collect();
            Self {
                t: [t(0), t(1)],
                x: e.q.iter().map(|&v| v as i16).collect(),
            }
        }
    }

    #[derive(Clone, Copy)]
    enum Variante {
        Motor,
        Hoy,
        Chica,
        Sin,
        Gather,
        F16c,
        Idx16,
        AbsX,
        Blend,
        Ancha,
        AnchaIdx16,
        Adelanto1,
        Adelanto2,
        Adelanto4,
        Varias2,
        Varias3,
        Varias4,
        Anchas2,
        Anchas3,
    }

    impl Variante {
        fn nombre(self) -> &'static str {
            match self {
                Variante::Motor => "el del motor",
                Variante::Hoy => "copia del motor",
                Variante::Chica => "tabla de 64 puntos",
                Variante::Sin => "sin tablas",
                Variante::Gather => "vpgatherdq",
                Variante::F16c => "+ escalas con F16C",
                Variante::Idx16 => "+ índices de a u16",
                Variante::AbsX => "+ |x| una vez",
                Variante::Blend => "+ broadcast y blend",
                Variante::Ancha => "puntos y x en i16",
                Variante::AnchaIdx16 => "i16 + índices de a u16",
                Variante::Adelanto1 => "puntos 1 tramo antes",
                Variante::Adelanto2 => "puntos 2 tramos antes",
                Variante::Adelanto4 => "puntos 4 tramos antes",
                Variante::Varias2 => "2 filas a la vez",
                Variante::Varias3 => "3 filas a la vez",
                Variante::Varias4 => "4 filas a la vez",
                Variante::Anchas2 => "2 filas en i16",
                Variante::Anchas3 => "3 filas en i16",
            }
        }
        /// Si da el resultado de verdad (y se compara bit a bit).
        fn exacta(self) -> bool {
            !matches!(self, Variante::Chica | Variante::Sin)
        }
    }

    fn correr(
        v: Variante,
        d: &Diccionarios,
        filas: &[&[u8]],
        e: &Entrada,
        ax: &[i8],
        an: &Anchos,
        salida: &mut [f32],
    ) {
        let t16 = [&an.t[0][..], &an.t[1][..]];
        unsafe {
            let (q, xe) = (&e.q[..], &e.e[..]);
            match v {
                Variante::Varias2 => return de_a::<2>(filas, salida, |f| varias(d, f, q, xe)),
                Variante::Varias3 => return de_a::<3>(filas, salida, |f| varias(d, f, q, xe)),
                Variante::Varias4 => return de_a::<4>(filas, salida, |f| varias(d, f, q, xe)),
                Variante::Anchas2 => {
                    return de_a::<2>(filas, salida, |f| varias_anchas(t16, d.pasos, f, &an.x, xe));
                }
                Variante::Anchas3 => {
                    return de_a::<3>(filas, salida, |f| varias_anchas(t16, d.pasos, f, &an.x, xe));
                }
                _ => {}
            }
            for (f, s) in filas.iter().zip(salida.iter_mut()) {
                *s = match v {
                    Variante::Motor => v12::fila_con(v12::Copia::Rust, d, f, &e.q, &e.e),
                    Variante::Hoy => sueltas::<0>(d, f, &e.q, &e.e),
                    Variante::Chica => sueltas::<1>(d, f, &e.q, &e.e),
                    Variante::Sin => sueltas::<2>(d, f, &e.q, &e.e),
                    Variante::Gather => juntas(d, f, &e.q, &e.e),
                    Variante::F16c => recortada::<false, false, false>(d, f, &e.q, ax, &e.e),
                    Variante::Idx16 => recortada::<true, false, false>(d, f, &e.q, ax, &e.e),
                    Variante::AbsX => recortada::<true, true, false>(d, f, &e.q, ax, &e.e),
                    Variante::Blend => recortada::<true, true, true>(d, f, &e.q, ax, &e.e),
                    Variante::Ancha => anchas::<false>(t16, d.pasos, f, &an.x, &e.e),
                    Variante::AnchaIdx16 => anchas::<true>(t16, d.pasos, f, &an.x, &e.e),
                    Variante::Adelanto1 => adelantada::<1>(d, f, &e.q, &e.e),
                    Variante::Adelanto2 => adelantada::<2>(d, f, &e.q, &e.e),
                    Variante::Adelanto4 => adelantada::<4>(d, f, &e.q, &e.e),
                    _ => unreachable!(),
                }
            }
        }
    }

    /// Las filas de a `R` con `f`, y las que sobran de a una (con `R` copias de
    /// la misma fila, para no escribir otra función).
    fn de_a<const R: usize>(
        filas: &[&[u8]],
        salida: &mut [f32],
        f: impl Fn([&[u8]; R]) -> [f32; R],
    ) {
        let (fs, resto) = filas.as_chunks::<R>();
        let (ss, sresto) = salida.as_chunks_mut::<R>();
        for (g, s) in fs.iter().zip(ss.iter_mut()) {
            *s = f(*g);
        }
        for (g, s) in resto.iter().zip(sresto) {
            *s = f([*g; R])[0];
        }
    }

    fn mediana(veces: usize, mut f: impl FnMut()) -> f64 {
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

    /// `--solo=<variante> --segundos=<n> [--esperar=<archivo>] [--perfil]`: una
    /// sola variante, de un hilo, sobre
    /// `ffn_up`, una y otra vez durante `n` segundos. Es lo que graba
    /// `scripts/measure_pmc.ps1` con los contadores del procesador, para que en la
    /// grabación no haya otra cosa. Variantes: motor, chica, sin, ancha, q3k, q4k.
    fn solo_una(
        solo: &str,
        segundos: f64,
        esperar: Option<String>,
        perfil: bool,
        g: &Gguf,
        p: &Pesos,
        d: &Diccionarios,
    ) -> Result<(), String> {
        let nombre = MATRICES[0];
        let info = g.tensor(nombre).ok_or("falta una matriz")?;
        let (k, n) = (info.dims[0] as usize, info.dims[1] as usize);
        let bytes = p.de(info)?;
        let bf = k / PESOS_BLOQUE * BYTES_BLOQUE;
        let filas: Vec<&[u8]> = bytes[..n * bf].chunks_exact(bf).collect();
        let mut a = cosxamix::daiss::Azar::con_semilla(68);
        let x: Vec<f32> = (0..k).map(|_| a.normales(1.0).0).collect();
        let e = Entrada::nueva(&x);
        let ax: Vec<i8> = e.q.iter().map(|v| v.unsigned_abs() as i8).collect();
        let an = Anchos::nuevos(d, &e);
        let mut y = vec![0f32; n];
        let uno = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .map_err(|e| e.to_string())?;
        let mut paso: Box<dyn FnMut()> = match solo {
            "motor" => Box::new(|| correr(Variante::Motor, d, &filas, &e, &ax, &an, &mut y)),
            "chica" => Box::new(|| correr(Variante::Chica, d, &filas, &e, &ax, &an, &mut y)),
            "sin" => Box::new(|| correr(Variante::Sin, d, &filas, &e, &ax, &an, &mut y)),
            "ancha" => Box::new(|| correr(Variante::Ancha, d, &filas, &e, &ax, &an, &mut y)),
            "varias2" => Box::new(|| correr(Variante::Varias2, d, &filas, &e, &ax, &an, &mut y)),
            "anchas2" => Box::new(|| correr(Variante::Anchas2, d, &filas, &e, &ax, &an, &mut y)),
            "varias4" => Box::new(|| correr(Variante::Varias4, d, &filas, &e, &ax, &an, &mut y)),
            "adelanto2" => {
                Box::new(|| correr(Variante::Adelanto2, d, &filas, &e, &ax, &an, &mut y))
            }
            "q3k" | "q4k" => {
                let tipo = if solo == "q3k" {
                    TipoGgml::Q3K
                } else {
                    TipoGgml::Q4K
                };
                let gf = Gguf::abrir(Path::new(F16))?;
                let pf = Pesos::abrir(&gf, Path::new(F16))?;
                let fi = gf.tensor(nombre).ok_or("falta una matriz en F16")?;
                let mut w = vec![0f32; k * n];
                descuantizar(fi.tipo, pf.de(fi)?, &mut w)?;
                let mut q = Vec::new();
                cuantizar_bloques(tipo, &w, &mut q)?;
                Box::new(move || {
                    uno.install(|| {
                        cosxamix::ops::matmul_auto((1, k, n), &x, &q, tipo, &mut y)
                            .expect("k-quant")
                    })
                })
            }
            otra => return Err(format!("no conozco la variante {otra}")),
        };
        // Con `--esperar=<archivo>`, avisa que terminó de preparar y espera a que
        // ese archivo exista: así la grabación empieza después de cuantizar.
        if let Some(ruta) = esperar {
            use std::io::Write;
            println!("LISTO");
            let _ = std::io::stdout().flush();
            while !Path::new(&ruta).exists() {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
        #[cfg(not(windows))]
        if perfil {
            eprintln!("  --perfil usa GetThreadContext: solo existe en Windows");
        }
        #[cfg(windows)]
        let muestreador = perfil.then(muestreo::empezar);
        let t0 = Instant::now();
        let mut pasadas = 0u64;
        while t0.elapsed().as_secs_f64() < segundos {
            paso();
            pasadas += 1;
        }
        let t = t0.elapsed().as_secs_f64();
        #[cfg(windows)]
        if let Some(m) = muestreador {
            muestreo::informe(m.terminar());
        }
        let tramos = pasadas as f64 * (n * k / 32) as f64;
        println!(
            "  {solo}: {pasadas} pasadas en {t:.1} s, {:.2} ns por tramo",
            t * 1e9 / tramos
        );
        Ok(())
    }

    /// Un perfilador propio, sin permisos de administrador: otro hilo frena al
    /// que calcula cada milisegundo, lee en qué instrucción quedó
    /// (`GetThreadContext`) y lo suelta. La instrucción que aparece es la que
    /// espera para terminar, así que muestra dónde se va el tiempo. Las
    /// direcciones salen relativas al exe, para buscarlas con `objdump -d`.
    #[cfg(windows)]
    mod muestreo {
        use std::collections::HashMap;
        use std::ffi::c_void;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use std::thread::JoinHandle;
        use std::time::Duration;

        type H = *mut c_void;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThread() -> H;
            fn GetCurrentProcess() -> H;
            fn DuplicateHandle(
                sp: H,
                sh: H,
                tp: H,
                th: *mut H,
                acceso: u32,
                hereda: i32,
                op: u32,
            ) -> i32;
            fn SuspendThread(h: H) -> u32;
            fn ResumeThread(h: H) -> u32;
            fn GetThreadContext(h: H, c: *mut Contexto) -> i32;
            fn GetModuleHandleW(nombre: *const u16) -> H;
            fn CloseHandle(h: H) -> i32;
        }

        /// El `CONTEXT` de x64: 1.232 bytes alineados a 16; `ContextFlags` en el
        /// byte 0x30 y `Rip` en el 0xF8.
        #[repr(C, align(16))]
        struct Contexto([u8; 1232]);

        pub struct Muestreador {
            parar: Arc<AtomicBool>,
            hilo: JoinHandle<Vec<u64>>,
        }

        impl Muestreador {
            pub fn terminar(self) -> Vec<u64> {
                self.parar.store(true, Ordering::Relaxed);
                self.hilo.join().unwrap_or_default()
            }
        }

        pub fn empezar() -> Muestreador {
            let mut h: H = std::ptr::null_mut();
            // DUPLICATE_SAME_ACCESS: un handle de verdad al hilo que llama.
            unsafe {
                DuplicateHandle(
                    GetCurrentProcess(),
                    GetCurrentThread(),
                    GetCurrentProcess(),
                    &mut h,
                    0,
                    0,
                    2,
                );
            }
            let hilo_h = h as usize;
            let parar = Arc::new(AtomicBool::new(false));
            let p = parar.clone();
            let hilo = std::thread::spawn(move || {
                let h = hilo_h as H;
                let mut ips = Vec::new();
                let mut c = Box::new(Contexto([0; 1232]));
                while !p.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(1));
                    unsafe {
                        if SuspendThread(h) == u32::MAX {
                            break;
                        }
                        // CONTEXT_CONTROL: alcanza para Rip.
                        c.0[0x30..0x34].copy_from_slice(&0x0010_0001u32.to_le_bytes());
                        if GetThreadContext(h, &mut *c) != 0 {
                            ips.push(u64::from_le_bytes(c.0[0xF8..0x100].try_into().unwrap()));
                        }
                        ResumeThread(h);
                    }
                }
                unsafe { CloseHandle(h) };
                ips
            });
            Muestreador { parar, hilo }
        }

        /// Las 40 instrucciones con más muestras, relativas al exe.
        pub fn informe(ips: Vec<u64>) {
            let base = unsafe { GetModuleHandleW(std::ptr::null()) } as u64;
            let mut cuenta: HashMap<u64, usize> = HashMap::new();
            for ip in &ips {
                *cuenta.entry(ip.wrapping_sub(base)).or_default() += 1;
            }
            let mut v: Vec<_> = cuenta.into_iter().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            println!("  {} muestras; base del exe {base:#x}", ips.len());
            for (rva, n) in v.iter().take(40) {
                println!(
                    "    {rva:#10x}  {n:>6}  {:5.1}%",
                    *n as f64 * 100.0 / ips.len() as f64
                );
            }
        }
    }

    pub fn main() -> Result<(), String> {
        if !is_x86_feature_detected!("avx2") {
            return Err("hace falta AVX2".into());
        }
        cosxamix::machine_load::antes_de_medir();
        let g = Gguf::abrir(Path::new(V12))?;
        let p = Pesos::abrir(&g, Path::new(V12))?;
        let dic = |i: usize| -> Result<&[u8], String> {
            p.de(g.tensor(v12::NOMBRES[i]).ok_or("faltan los diccionarios")?)
        };
        let d = Diccionarios::de_bytes_f32(dic(0)?, dic(1)?)?;
        let arg = |clave: &str| {
            std::env::args().find_map(|a| a.strip_prefix(&format!("--{clave}=")).map(String::from))
        };
        if let Some(solo) = arg("solo") {
            let segundos: f64 = arg("segundos").and_then(|s| s.parse().ok()).unwrap_or(10.0);
            let perfil = std::env::args().any(|a| a == "--perfil");
            return solo_una(&solo, segundos, arg("esperar"), perfil, &g, &p, &d);
        }
        let variantes = [
            Variante::Motor,
            Variante::Hoy,
            Variante::Chica,
            Variante::Sin,
            Variante::Gather,
            Variante::F16c,
            Variante::Idx16,
            Variante::AbsX,
            Variante::Blend,
            Variante::Ancha,
            Variante::AnchaIdx16,
            Variante::Adelanto1,
            Variante::Adelanto2,
            Variante::Adelanto4,
            Variante::Varias2,
            Variante::Varias3,
            Variante::Varias4,
            Variante::Anchas2,
            Variante::Anchas3,
        ];
        let hilos = rayon::current_num_threads();
        let gf = Gguf::abrir(Path::new(F16))?;
        let pf = Pesos::abrir(&gf, Path::new(F16))?;
        for nombre in MATRICES {
            let info = g.tensor(nombre).ok_or("falta una matriz")?;
            let (k, n) = (info.dims[0] as usize, info.dims[1] as usize);
            let bytes = p.de(info)?;
            let bf = k / PESOS_BLOQUE * BYTES_BLOQUE;
            let filas: Vec<&[u8]> = bytes[..n * bf].chunks_exact(bf).collect();
            let mut a = cosxamix::daiss::Azar::con_semilla(68);
            let x: Vec<f32> = (0..k).map(|_| a.normales(1.0).0).collect();
            let e = Entrada::nueva(&x);
            // |x| se calcula una vez por entrada, como haría el motor.
            let ax: Vec<i8> = e.q.iter().map(|v| v.unsigned_abs() as i8).collect();
            let an = Anchos::nuevos(&d, &e);
            let referencia: Vec<f32> = filas
                .iter()
                .map(|f| v12::fila_referencia(&d, f, &e.q, &e.e))
                .collect();
            let tramos = (n * k / 32) as f64;
            println!("\n  {nombre}: {k} → {n}");
            println!(
                "  {:<24}{:>12}{:>14}{:>14}",
                "variante",
                "1 hilo, ms",
                "ns por tramo",
                format!("{hilos} hilos, ms")
            );
            let mut y = vec![0f32; n];
            for v in variantes {
                let t1 = mediana(9, || correr(v, &d, &filas, &e, &ax, &an, &mut y));
                if v.exacta()
                    && y.iter()
                        .zip(&referencia)
                        .any(|(a, b)| a.to_bits() != b.to_bits())
                {
                    return Err(format!("{}: no da lo mismo que la referencia", v.nombre()));
                }
                let tn = mediana(41, || {
                    filas
                        .par_chunks(16)
                        .zip(y.par_chunks_mut(16))
                        .for_each(|(f, s)| correr(v, &d, f, &e, &ax, &an, s))
                });
                println!(
                    "  {:<24}{:>12.3}{:>14.2}{:>14.3}",
                    v.nombre(),
                    t1,
                    t1 * 1e6 / tramos,
                    tn
                );
            }
            // La vara: Q4_K y Q3_K de la misma matriz (desde el F16), con el
            // kernel del motor, en un hilo y en todos.
            let fi = gf.tensor(nombre).ok_or("falta una matriz en F16")?;
            let mut w = vec![0f32; k * n];
            descuantizar(fi.tipo, pf.de(fi)?, &mut w)?;
            let uno = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .map_err(|e| e.to_string())?;
            for tipo in [TipoGgml::Q4K, TipoGgml::Q3K] {
                let mut q = Vec::new();
                cuantizar_bloques(tipo, &w, &mut q)?;
                let mut mm = || {
                    cosxamix::ops::matmul_auto((1, k, n), &x, &q, tipo, &mut y).expect("k-quant")
                };
                let t1 = uno.install(|| mediana(9, &mut mm));
                let tn = mediana(41, &mut mm);
                println!(
                    "  {:<24}{:>12.3}{:>14.2}{:>14.3}",
                    format!("{tipo:?}"),
                    t1,
                    t1 * 1e6 / tramos,
                    tn
                );
            }
        }
        Ok(())
    }
}
