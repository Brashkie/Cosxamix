//! El formato de los dos diccionarios de 12 bits (DECISIONES §59, §60, §65,
//! §66): 3,125 bits por peso, con la calidad que en el Qwen3-4B deja menos KL
//! que el Q3_K_M oficial con un 19% menos de MB.
//!
//! Un bloque son 256 pesos de una fila, **girados** (`Hadamard(signos · w)`,
//! [`crate::lattice::girar`]), en 100 bytes:
//!
//! | bytes | qué |
//! |---|---|
//! | 0..96 | 32 grupos de 8 pesos, 3 bytes cada uno: `i₁ | i₂ << 12` en little endian |
//! | 96..98 | `s₁`, la escala de la primera etapa, en f16 |
//! | 98..100 | `s₂`, la de la segunda, en f16 |
//!
//! Cada grupo vale `s₁ · D₁[i₁] + s₂ · D₂[i₂]`, con `D₁` y `D₂` los dos
//! diccionarios de 4.096 puntos de [`crate::codebook::par_12`]. Los
//! diccionarios van **dentro del archivo**, como dos tensores F32 de 8 × 4.096
//! ([`NOMBRES`]): entrenarlos usa sumas en paralelo, que en otra máquina o con
//! otra cantidad de hilos pueden dar otros puntos, y un archivo no puede
//! depender de eso.
//!
//! Como los pesos van girados, la entrada se gira igual antes de multiplicar:
//! el giro es ortogonal, así que `w · x = (G w) · (G x)`. Se hace una vez por
//! entrada y bloque (8 sumas por valor) dentro de [`matmul`], así que el resto
//! del motor no se entera.
//!
//! **La cuenta de una fila está fijada**, para que todos los lenguajes den lo
//! mismo bit a bit ([`fila_referencia`]): por bloque, los dos productos de la
//! entrada en i8 con los puntos en i8 son enteros exactos (a lo sumo
//! 256·127·127, menos de 2²³); cada uno se multiplica en f64 por
//! `(s · paso) · e` calculado en f32, un producto de 23 por 24 bits que en f64
//! es exacto; y las sumas van en f64, en orden de bloque y de etapa. Como los
//! productos son exactos, que un compilador los junte con la suma en una FMA
//! no cambia nada.

use std::sync::OnceLock;

use rayon::prelude::*;

use crate::quant::{f16_a_f32, f32_a_f16};

/// Pesos por bloque: el mismo bloque del giro y de las escalas.
pub const PESOS_BLOQUE: usize = 256;
/// Bytes por bloque: 96 de índices y dos escalas en f16.
pub const BYTES_BLOQUE: usize = 100;
/// Puntos de cada diccionario: 12 bits.
pub const PUNTOS: usize = 4096;
/// Grupos de 8 pesos por bloque.
const GRUPOS: usize = PESOS_BLOQUE / 8;

/// Los nombres de los dos tensores con los diccionarios.
pub const NOMBRES: [&str; 2] = ["cosxamix.v12.diccionario.0", "cosxamix.v12.diccionario.1"];

/// Los dos diccionarios como los lee el kernel: puntos en i8 y el paso de
/// cada uno (el valor de un punto es `entero · paso`).
#[derive(Clone, PartialEq)]
pub struct Diccionarios {
    pub tablas: [Vec<[i8; 8]>; 2],
    pub pasos: [f32; 2],
}

impl Diccionarios {
    /// Desde los puntos en f32, ya en una grilla de i8 (como los deja
    /// [`crate::codebook::Diccionario::en_i8`]): el paso es la coordenada más
    /// grande sobre 127, y cada coordenada tiene que caer en la grilla.
    pub fn de_puntos(puntos: [&[[f32; 8]]; 2]) -> Result<Self, String> {
        let mut tablas: [Vec<[i8; 8]>; 2] = [Vec::new(), Vec::new()];
        let mut pasos = [0f32; 2];
        for (e, p) in puntos.iter().enumerate() {
            if p.len() != PUNTOS {
                return Err(format!(
                    "el diccionario {e} tiene {} puntos y deberían ser {PUNTOS}",
                    p.len()
                ));
            }
            let tope = p.iter().flatten().fold(0f32, |a, v| a.max(v.abs()));
            if !tope.is_finite() || tope == 0.0 {
                return Err(format!("el diccionario {e} está vacío o roto"));
            }
            let paso = tope / 127.0;
            let mut t = Vec::with_capacity(PUNTOS);
            for x in p.iter() {
                let mut q = [0i8; 8];
                for (qv, v) in q.iter_mut().zip(x) {
                    let r = (v / paso).round();
                    // Fuera de la grilla, el archivo no es de este formato.
                    if (r * paso - v).abs() > paso * 1e-3 || r.abs() > 127.0 {
                        return Err(format!("el diccionario {e} no está en la grilla de i8"));
                    }
                    *qv = r as i8;
                }
                t.push(q);
            }
            tablas[e] = t;
            pasos[e] = paso;
        }
        Ok(Self { tablas, pasos })
    }

    /// Los de [`crate::codebook::par_12`].
    pub fn del_par(par: &(crate::codebook::Diccionario, crate::codebook::Diccionario)) -> Self {
        let a = par.0.puntos();
        let b = par.1.puntos();
        Self::de_puntos([&a, &b]).expect("par_12 está en la grilla de i8")
    }

    /// Un diccionario como se guarda: 4.096 puntos de 8 f32 seguidos, en
    /// little endian.
    pub fn bytes_f32(&self, cual: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(PUNTOS * 8 * 4);
        for p in &self.tablas[cual] {
            for &q in p {
                v.extend_from_slice(&(q as f32 * self.pasos[cual]).to_le_bytes());
            }
        }
        v
    }

    /// Lo contrario de [`Diccionarios::bytes_f32`], con los dos.
    pub fn de_bytes_f32(a: &[u8], b: &[u8]) -> Result<Self, String> {
        let leer = |x: &[u8]| -> Result<Vec<[f32; 8]>, String> {
            if x.len() != PUNTOS * 8 * 4 {
                return Err(format!("un diccionario de {} bytes", x.len()));
            }
            Ok(x.as_chunks::<32>()
                .0
                .iter()
                .map(|p| {
                    std::array::from_fn(|l| {
                        f32::from_le_bytes([p[4 * l], p[4 * l + 1], p[4 * l + 2], p[4 * l + 3]])
                    })
                })
                .collect())
        };
        let (a, b) = (leer(a)?, leer(b)?);
        Self::de_puntos([&a, &b])
    }
}

static GLOBALES: OnceLock<Diccionarios> = OnceLock::new();

/// Deja `d` como los diccionarios del proceso. Un proceso usa un solo par: si
/// ya había otro distinto, es un error (dos archivos de este formato con
/// diccionarios distintos no pueden convivir con [`crate::quant::descuantizar`],
/// que no recibe el archivo).
pub fn registrar(d: Diccionarios) -> Result<(), String> {
    let ya = GLOBALES.get_or_init(|| d.clone());
    if *ya != d {
        return Err("otro archivo ya cargó diccionarios v12 distintos".into());
    }
    Ok(())
}

/// Los diccionarios del proceso, si algún archivo los cargó.
pub fn globales() -> Result<&'static Diccionarios, String> {
    GLOBALES
        .get()
        .ok_or_else(|| "pesos v12 sin diccionarios: el archivo no los trae".into())
}

/// Los signos del giro de un bloque de 256, una vez por proceso.
fn signos() -> &'static [f32] {
    static S: OnceLock<Vec<f32>> = OnceLock::new();
    S.get_or_init(|| crate::lattice::signos(PESOS_BLOQUE))
}

// ─── Empaquetar y desempaquetar ─────────────────────────────────────────────

/// Agrega un bloque a `salida`.
pub fn empaquetar_bloque(
    i1: &[u16; GRUPOS],
    i2: &[u16; GRUPOS],
    s1: f32,
    s2: f32,
    salida: &mut Vec<u8>,
) {
    for (a, b) in i1.iter().zip(i2) {
        debug_assert!((*a as usize) < PUNTOS && (*b as usize) < PUNTOS);
        let v = (*a as u32 & 0xFFF) | (*b as u32 & 0xFFF) << 12;
        salida.extend_from_slice(&v.to_le_bytes()[..3]);
    }
    salida.extend_from_slice(&f32_a_f16(s1).to_le_bytes());
    salida.extend_from_slice(&f32_a_f16(s2).to_le_bytes());
}

/// Una matriz de `n` filas de `k` en bytes de v12, desde lo que deja
/// [`crate::lattice::cuantizar_con_hessiana_y_codigos`] con dos etapas y
/// bloques de 256: dos índices por grupo y dos escalas por bloque.
pub fn empaquetar(codigos: &[u16], escalas: &[f32], n: usize, k: usize) -> Result<Vec<u8>, String> {
    if !k.is_multiple_of(PESOS_BLOQUE) {
        return Err(format!(
            "v12: una fila de {k} no es múltiplo de {PESOS_BLOQUE}"
        ));
    }
    if codigos.len() != n * k / 8 * 2 || escalas.len() != n * k / PESOS_BLOQUE * 2 {
        return Err("v12: códigos o escalas de otro largo".into());
    }
    let mut v = Vec::with_capacity(n * k / PESOS_BLOQUE * BYTES_BLOQUE);
    for (cb, eb) in codigos
        .as_chunks::<{ GRUPOS * 2 }>()
        .0
        .iter()
        .zip(escalas.as_chunks::<2>().0.iter())
    {
        let i1: [u16; GRUPOS] = std::array::from_fn(|g| cb[2 * g]);
        let i2: [u16; GRUPOS] = std::array::from_fn(|g| cb[2 * g + 1]);
        if i1.iter().chain(&i2).any(|i| *i as usize >= PUNTOS) {
            return Err("v12: un índice fuera del diccionario".into());
        }
        // Las escalas ya salen redondeadas a f16 del cuantizador; si no,
        // el archivo no reconstruiría los pesos que se midieron.
        if eb
            .iter()
            .any(|s| !s.is_finite() || f16_a_f32(f32_a_f16(*s)) != *s)
        {
            return Err("v12: una escala que no es f16".into());
        }
        empaquetar_bloque(&i1, &i2, eb[0], eb[1], &mut v);
    }
    Ok(v)
}

/// Los índices de un bloque: los 32 de cada etapa.
#[inline]
pub fn indices(bloque: &[u8]) -> ([u16; GRUPOS], [u16; GRUPOS]) {
    let mut i1 = [0u16; GRUPOS];
    let mut i2 = [0u16; GRUPOS];
    for g in 0..GRUPOS {
        let v = bloque[3 * g] as u32
            | (bloque[3 * g + 1] as u32) << 8
            | (bloque[3 * g + 2] as u32) << 16;
        i1[g] = (v & 0xFFF) as u16;
        i2[g] = (v >> 12) as u16;
    }
    (i1, i2)
}

/// Las dos escalas de un bloque.
#[inline]
pub fn escalas(bloque: &[u8]) -> (f32, f32) {
    (
        f16_a_f32(u16::from_le_bytes([bloque[96], bloque[97]])),
        f16_a_f32(u16::from_le_bytes([bloque[98], bloque[99]])),
    )
}

/// Los pesos de `bloques` tal como quedaron, **girados**.
pub fn descuantizar_girado(d: &Diccionarios, bloques: &[u8], salida: &mut [f32]) {
    for (b, s) in bloques
        .as_chunks::<BYTES_BLOQUE>()
        .0
        .iter()
        .zip(salida.as_chunks_mut::<PESOS_BLOQUE>().0.iter_mut())
    {
        let (i1, i2) = indices(b);
        let (s1, s2) = escalas(b);
        let (e1, e2) = (s1 * d.pasos[0], s2 * d.pasos[1]);
        for (g, sg) in s.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let p1 = &d.tablas[0][i1[g] as usize];
            let p2 = &d.tablas[1][i2[g] as usize];
            for l in 0..8 {
                sg[l] = p1[l] as f32 * e1 + p2[l] as f32 * e2;
            }
        }
    }
}

/// Los pesos de `bloques` sin el giro: lo que valen de verdad. Es el camino
/// lento y general ([`crate::quant::descuantizar`]); el forward usa [`matmul`].
pub fn descuantizar(bloques: &[u8], salida: &mut [f32]) -> Result<(), String> {
    let d = globales()?;
    descuantizar_girado(d, bloques, salida);
    let s = signos();
    for t in salida.as_chunks_mut::<PESOS_BLOQUE>().0 {
        crate::lattice::hadamard(t);
        t.iter_mut().zip(s).for_each(|(v, s)| *v *= s);
    }
    Ok(())
}

// ─── La entrada ─────────────────────────────────────────────────────────────

/// Una entrada girada y en i8, con una escala por bloque de 256.
pub struct Entrada {
    pub q: Vec<i8>,
    pub e: Vec<f32>,
}

impl Entrada {
    /// Gira cada bloque de `x` como los pesos y lo pasa a i8 por
    /// `max|x| / 127`.
    pub fn nueva(x: &[f32]) -> Self {
        assert!(x.len().is_multiple_of(PESOS_BLOQUE));
        let s = signos();
        let mut q = vec![0i8; x.len()];
        let mut e = Vec::with_capacity(x.len() / PESOS_BLOQUE);
        let mut t = [0f32; PESOS_BLOQUE];
        for (xb, qb) in x
            .as_chunks::<PESOS_BLOQUE>()
            .0
            .iter()
            .zip(q.as_chunks_mut::<PESOS_BLOQUE>().0.iter_mut())
        {
            for ((tv, xv), sv) in t.iter_mut().zip(xb).zip(s) {
                *tv = xv * sv;
            }
            crate::lattice::hadamard(&mut t);
            let m = t.iter().fold(0f32, |a, v| a.max(v.abs()));
            let esc = m / 127.0;
            let inv = if m == 0.0 { 0.0 } else { 127.0 / m };
            for (qv, tv) in qb.iter_mut().zip(&t) {
                *qv = (tv * inv).round().clamp(-127.0, 127.0) as i8;
            }
            e.push(esc);
        }
        Self { q, e }
    }
}

// ─── El producto de una fila ────────────────────────────────────────────────

/// El producto de una fila de pesos (`k / 256` bloques) con una entrada, en
/// Rust portable. Es la definición: todas las demás copias tienen que dar
/// esto mismo, bit a bit.
pub fn fila_referencia(d: &Diccionarios, fila: &[u8], xq: &[i8], xe: &[f32]) -> f32 {
    let mut total = 0f64;
    for (b, bloque) in fila.as_chunks::<BYTES_BLOQUE>().0.iter().enumerate() {
        let (i1, i2) = indices(bloque);
        let x = &xq[b * PESOS_BLOQUE..(b + 1) * PESOS_BLOQUE];
        let (mut d1, mut d2) = (0i32, 0i32);
        for g in 0..GRUPOS {
            let p1 = &d.tablas[0][i1[g] as usize];
            let p2 = &d.tablas[1][i2[g] as usize];
            for l in 0..8 {
                let xv = x[8 * g + l] as i32;
                d1 += xv * p1[l] as i32;
                d2 += xv * p2[l] as i32;
            }
        }
        let (s1, s2) = escalas(bloque);
        let c1 = s1 * d.pasos[0] * xe[b];
        let c2 = s2 * d.pasos[1] * xe[b];
        total += d1 as f64 * c1 as f64;
        total += d2 as f64 * c2 as f64;
    }
    total as f32
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    /// La suma de los 8 enteros de un registro.
    #[inline(always)]
    unsafe fn suma_i32(v: __m256i) -> i32 {
        let a = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let b = _mm_add_epi32(a, _mm_shuffle_epi32::<0b01_00_11_10>(a));
        let c = _mm_add_epi32(b, _mm_shuffle_epi32::<0b10_11_00_01>(b));
        _mm_cvtsi128_si32(c)
    }

    /// [`fila_referencia`] con AVX2: por tramo de 32 pesos y por etapa,
    /// cuatro puntos en un registro, el signo de la entrada pasado a los
    /// puntos (`vpsignb`) y `vpmaddubsw` sobre `|x|`, como Q4_K (§59). Cada
    /// tramo pasa a i32 enseguida: con puntos de hasta ±127, ocho tramos en
    /// i16 se desbordarían. Los enteros del bloque se suman a uno solo y lo
    /// demás es la misma cuenta que la referencia, así que da lo mismo bit a
    /// bit.
    #[target_feature(enable = "avx2")]
    pub unsafe fn fila(d: &Diccionarios, fila: &[u8], xq: &[i8], xe: &[f32]) -> f32 {
        let t1 = d.tablas[0].as_ptr() as *const i64;
        let t2 = d.tablas[1].as_ptr() as *const i64;
        let unos = _mm256_set1_epi16(1);
        let mut total = 0f64;
        for (b, bloque) in fila.as_chunks::<BYTES_BLOQUE>().0.iter().enumerate() {
            let p = bloque.as_ptr();
            let (mut a1, mut a2) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for c in 0..8 {
                // Los índices de 4 grupos: 12 bytes, leídos de a 4 (el último
                // termina en el byte 96, dentro del bloque).
                let v = |g: usize| (p.add(12 * c + 3 * g) as *const u32).read_unaligned();
                let (v0, v1, v2, v3) = (v(0), v(1), v(2), v(3));
                let i1 = |w: u32| *t1.add((w & 0xFFF) as usize);
                let i2 = |w: u32| *t2.add((w >> 12 & 0xFFF) as usize);
                let x = _mm256_loadu_si256(
                    xq.as_ptr().add(b * PESOS_BLOQUE + 32 * c) as *const __m256i
                );
                let ax = _mm256_sign_epi8(x, x);
                let p1 = _mm256_sign_epi8(_mm256_set_epi64x(i1(v3), i1(v2), i1(v1), i1(v0)), x);
                let p2 = _mm256_sign_epi8(_mm256_set_epi64x(i2(v3), i2(v2), i2(v1), i2(v0)), x);
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(ax, p1), unos));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(ax, p2), unos));
            }
            let (d1, d2) = (suma_i32(a1), suma_i32(a2));
            let (s1, s2) = escalas(bloque);
            let e = *xe.get_unchecked(b);
            let c1 = s1 * d.pasos[0] * e;
            let c2 = s2 * d.pasos[1] * e;
            total += d1 as f64 * c1 as f64;
            total += d2 as f64 * c2 as f64;
        }
        total as f32
    }

    /// [`fila`] con `R` entradas a la vez (el prefill): los puntos de cada
    /// tramo se buscan una sola vez y sirven para las `R`. Cada entrada hace
    /// la misma cuenta que en [`fila`], en el mismo orden, así que da lo
    /// mismo bit a bit. Con `R` = 4 son 8 acumuladores y caben en los 16
    /// registros con los puntos y la entrada.
    #[target_feature(enable = "avx2")]
    pub unsafe fn filas<const R: usize>(
        d: &Diccionarios,
        fila: &[u8],
        xq: [&[i8]; R],
        xe: [&[f32]; R],
    ) -> [f32; R] {
        let t1 = d.tablas[0].as_ptr() as *const i64;
        let t2 = d.tablas[1].as_ptr() as *const i64;
        let unos = _mm256_set1_epi16(1);
        let mut total = [0f64; R];
        for (b, bloque) in fila.as_chunks::<BYTES_BLOQUE>().0.iter().enumerate() {
            let p = bloque.as_ptr();
            let mut a1 = [_mm256_setzero_si256(); R];
            let mut a2 = [_mm256_setzero_si256(); R];
            for c in 0..8 {
                let v = |g: usize| (p.add(12 * c + 3 * g) as *const u32).read_unaligned();
                let (v0, v1, v2, v3) = (v(0), v(1), v(2), v(3));
                let i1 = |w: u32| *t1.add((w & 0xFFF) as usize);
                let i2 = |w: u32| *t2.add((w >> 12 & 0xFFF) as usize);
                let q1 = _mm256_set_epi64x(i1(v3), i1(v2), i1(v1), i1(v0));
                let q2 = _mm256_set_epi64x(i2(v3), i2(v2), i2(v1), i2(v0));
                for r in 0..R {
                    let x = _mm256_loadu_si256(
                        xq[r].as_ptr().add(b * PESOS_BLOQUE + 32 * c) as *const __m256i
                    );
                    let ax = _mm256_sign_epi8(x, x);
                    let p1 = _mm256_sign_epi8(q1, x);
                    let p2 = _mm256_sign_epi8(q2, x);
                    a1[r] = _mm256_add_epi32(
                        a1[r],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(ax, p1), unos),
                    );
                    a2[r] = _mm256_add_epi32(
                        a2[r],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(ax, p2), unos),
                    );
                }
            }
            let (s1, s2) = escalas(bloque);
            for r in 0..R {
                let (d1, d2) = (suma_i32(a1[r]), suma_i32(a2[r]));
                let e = *xe[r].get_unchecked(b);
                let c1 = s1 * d.pasos[0] * e;
                let c2 = s2 * d.pasos[1] * e;
                total[r] += d1 as f64 * c1 as f64;
                total[r] += d2 as f64 * c2 as f64;
            }
        }
        total.map(|t| t as f32)
    }
}

// ─── Las copias en otros lenguajes ──────────────────────────────────────────

/// Las copias del producto de una fila. Todas tienen que dar lo mismo que
/// [`fila_referencia`] bit a bit (el test `todas_las_copias_dan_lo_mismo`):
/// cada una lee por su cuenta los índices de 24 bits y las escalas en f16,
/// así que se verifican entre ellas el formato, no solo la cuenta. La de Ada
/// está demostrada con SPARK: con su precondición, ningún índice se sale y
/// ninguna suma se desborda (`ada/src/v12_kernel.ads`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Copia {
    Escalar,
    Rust,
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
            Copia::Rust => "rust",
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
    t1: *const i8,
    t2: *const i8,
    pasos: *const f32,
    fila: *const u8,
    bloques: usize,
    xq: *const i8,
    xe: *const f32,
) -> f32;

#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
std::arch::global_asm!(include_str!("../kernels/v12_avx2_win64.s"));

#[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
std::arch::global_asm!(include_str!("../kernels/v12_avx2_sysv.s"));

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    fn cosxamix_v12_fila_asm(
        t1: *const i8,
        t2: *const i8,
        pasos: *const f32,
        fila: *const u8,
        bloques: usize,
        xq: *const i8,
        xe: *const f32,
    ) -> f32;
}

#[cfg(all(feature = "c", target_arch = "x86_64"))]
unsafe extern "C" {
    fn cosxamix_v12_fila_c(
        t1: *const i8,
        t2: *const i8,
        pasos: *const f32,
        fila: *const u8,
        bloques: usize,
        xq: *const i8,
        xe: *const f32,
    ) -> f32;
}

#[cfg(feature = "zig")]
unsafe extern "C" {
    fn cosxamix_v12_fila_zig(
        t1: *const i8,
        t2: *const i8,
        pasos: *const f32,
        fila: *const u8,
        bloques: usize,
        xq: *const i8,
        xe: *const f32,
    ) -> f32;
}

#[cfg(all(feature = "zig", cosxamix_v3))]
unsafe extern "C" {
    fn cosxamix_v12_fila_zig_v3(
        t1: *const i8,
        t2: *const i8,
        pasos: *const f32,
        fila: *const u8,
        bloques: usize,
        xq: *const i8,
        xe: *const f32,
    ) -> f32;
}

#[cfg(all(feature = "fortran", target_arch = "x86_64"))]
unsafe extern "C" {
    fn cosxamix_v12_fila_f90(
        t1: *const i8,
        t2: *const i8,
        pasos: *const f32,
        fila: *const u8,
        bloques: usize,
        xq: *const i8,
        xe: *const f32,
    ) -> f32;
}

#[cfg(all(feature = "ada", target_arch = "x86_64"))]
unsafe extern "C" {
    fn cosxamix_v12_fila_ada(
        t1: *const i8,
        t2: *const i8,
        pasos: *const f32,
        fila: *const u8,
        bloques: usize,
        xq: *const i8,
        xe: *const f32,
    ) -> f32;
}

/// La forma de las copias de 4 entradas (el prefill): la entrada `r`
/// empieza en `xq + r · 256 · bloques` y sus escalas en `xe + r · bloques`;
/// escriben 4 resultados en `salida`.
type Kernel4 = unsafe extern "C" fn(
    t1: *const i8,
    t2: *const i8,
    pasos: *const f32,
    fila: *const u8,
    bloques: usize,
    xq: *const i8,
    xe: *const f32,
    salida: *mut f32,
);

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    fn cosxamix_v12_filas4_asm(
        t1: *const i8,
        t2: *const i8,
        pasos: *const f32,
        fila: *const u8,
        bloques: usize,
        xq: *const i8,
        xe: *const f32,
        salida: *mut f32,
    );
}

#[cfg(all(feature = "c", target_arch = "x86_64"))]
unsafe extern "C" {
    fn cosxamix_v12_filas4_c(
        t1: *const i8,
        t2: *const i8,
        pasos: *const f32,
        fila: *const u8,
        bloques: usize,
        xq: *const i8,
        xe: *const f32,
        salida: *mut f32,
    );
}

#[cfg(feature = "zig")]
unsafe extern "C" {
    fn cosxamix_v12_filas4_zig(
        t1: *const i8,
        t2: *const i8,
        pasos: *const f32,
        fila: *const u8,
        bloques: usize,
        xq: *const i8,
        xe: *const f32,
        salida: *mut f32,
    );
}

#[cfg(all(feature = "zig", cosxamix_v3))]
unsafe extern "C" {
    fn cosxamix_v12_filas4_zig_v3(
        t1: *const i8,
        t2: *const i8,
        pasos: *const f32,
        fila: *const u8,
        bloques: usize,
        xq: *const i8,
        xe: *const f32,
        salida: *mut f32,
    );
}

#[cfg(all(feature = "fortran", target_arch = "x86_64"))]
unsafe extern "C" {
    fn cosxamix_v12_filas4_f90(
        t1: *const i8,
        t2: *const i8,
        pasos: *const f32,
        fila: *const u8,
        bloques: usize,
        xq: *const i8,
        xe: *const f32,
        salida: *mut f32,
    );
}

#[cfg(all(feature = "ada", target_arch = "x86_64"))]
unsafe extern "C" {
    fn cosxamix_v12_filas4_ada(
        t1: *const i8,
        t2: *const i8,
        pasos: *const f32,
        fila: *const u8,
        bloques: usize,
        xq: *const i8,
        xe: *const f32,
        salida: *mut f32,
    );
}

fn kernel4_de(copia: Copia) -> Option<Kernel4> {
    match copia {
        #[cfg(target_arch = "x86_64")]
        Copia::Asm => Some(cosxamix_v12_filas4_asm),
        #[cfg(all(feature = "c", target_arch = "x86_64"))]
        Copia::C => Some(cosxamix_v12_filas4_c),
        #[cfg(feature = "zig")]
        Copia::Zig => {
            #[cfg(cosxamix_v3)]
            if crate::kernels::zig::v3() {
                return Some(cosxamix_v12_filas4_zig_v3);
            }
            Some(cosxamix_v12_filas4_zig)
        }
        #[cfg(all(feature = "fortran", target_arch = "x86_64"))]
        Copia::Fortran => Some(cosxamix_v12_filas4_f90),
        #[cfg(all(feature = "ada", target_arch = "x86_64"))]
        Copia::Ada => Some(cosxamix_v12_filas4_ada),
        _ => None,
    }
}

/// Las copias que esta compilación trae y esta CPU puede correr. Las de
/// AVX2 (Rust, ensamblador, C) piden también F16C, que `cpu_avx2` mira; las
/// de Fortran y Ada están compiladas para x86-64-v3. La de Zig es portable.
pub fn disponibles() -> &'static [Copia] {
    static HAY: OnceLock<Vec<Copia>> = OnceLock::new();
    HAY.get_or_init(|| {
        #[allow(unused_mut)]
        let mut v = vec![Copia::Escalar];
        #[cfg(feature = "zig")]
        v.push(Copia::Zig);
        #[cfg(target_arch = "x86_64")]
        if crate::kernels::cpu_avx2() {
            v.push(Copia::Rust);
            v.push(Copia::Asm);
            #[cfg(feature = "c")]
            v.push(Copia::C);
            #[cfg(feature = "fortran")]
            v.push(Copia::Fortran);
            #[cfg(feature = "ada")]
            v.push(Copia::Ada);
        }
        v
    })
}

/// La de `COSXAMIX_V12`, o la de Rust con AVX2 si está, o la escalar.
pub fn elegida() -> Copia {
    static COPIA: OnceLock<Copia> = OnceLock::new();
    *COPIA.get_or_init(|| {
        let hay = disponibles();
        std::env::var("COSXAMIX_V12")
            .ok()
            .and_then(|v| hay.iter().copied().find(|c| c.nombre() == v.to_lowercase()))
            .unwrap_or(if hay.contains(&Copia::Rust) {
                Copia::Rust
            } else {
                Copia::Escalar
            })
    })
}

fn kernel_de(copia: Copia) -> Option<Kernel> {
    match copia {
        #[cfg(target_arch = "x86_64")]
        Copia::Asm => Some(cosxamix_v12_fila_asm),
        #[cfg(all(feature = "c", target_arch = "x86_64"))]
        Copia::C => Some(cosxamix_v12_fila_c),
        #[cfg(feature = "zig")]
        Copia::Zig => {
            #[cfg(cosxamix_v3)]
            if crate::kernels::zig::v3() {
                return Some(cosxamix_v12_fila_zig_v3);
            }
            Some(cosxamix_v12_fila_zig)
        }
        #[cfg(all(feature = "fortran", target_arch = "x86_64"))]
        Copia::Fortran => Some(cosxamix_v12_fila_f90),
        #[cfg(all(feature = "ada", target_arch = "x86_64"))]
        Copia::Ada => Some(cosxamix_v12_fila_ada),
        _ => None,
    }
}

/// El producto de una fila con la copia elegida.
#[inline]
pub fn fila(d: &Diccionarios, fila: &[u8], xq: &[i8], xe: &[f32]) -> f32 {
    fila_con(elegida(), d, fila, xq, xe)
}

/// El producto de una fila con una copia concreta (para medirlas y
/// compararlas).
pub fn fila_con(copia: Copia, d: &Diccionarios, fila: &[u8], xq: &[i8], xe: &[f32]) -> f32 {
    // Las copias leen con punteros: los largos se comprueban siempre.
    let bloques = fila.len() / BYTES_BLOQUE;
    assert!(
        fila.len() == bloques * BYTES_BLOQUE
            && xq.len() == bloques * PESOS_BLOQUE
            && xe.len() >= bloques,
        "v12: la fila, la entrada y sus escalas no coinciden"
    );
    assert!(d.tablas.iter().all(|t| t.len() == PUNTOS));
    match copia {
        Copia::Escalar => fila_referencia(d, fila, xq, xe),
        #[cfg(target_arch = "x86_64")]
        Copia::Rust if crate::kernels::cpu_avx2() => {
            // SEGURIDAD: AVX2 está, y los largos se comprobaron arriba.
            unsafe { avx2::fila(d, fila, xq, xe) }
        }
        otra => {
            let Some(k) = kernel_de(otra).filter(|_| disponibles().contains(&otra)) else {
                panic!("v12: la copia {otra:?} no está en esta compilación o CPU");
            };
            if otra == Copia::Ada {
                // Lo que la demostración de SPARK da por cierto.
                assert!(
                    bloques <= 1 << 16
                        && d.pasos.iter().all(|p| (0.0..=1.0).contains(p))
                        && xe[..bloques].iter().all(|e| (0.0..=1.0e6).contains(e)),
                    "v12: fuera de la precondición de la copia de Ada"
                );
            }
            // SEGURIDAD: los largos se comprobaron arriba, la copia está en
            // la compilación y la CPU la corre.
            unsafe {
                k(
                    d.tablas[0].as_ptr().cast(),
                    d.tablas[1].as_ptr().cast(),
                    d.pasos.as_ptr(),
                    fila.as_ptr(),
                    bloques,
                    xq.as_ptr(),
                    xe.as_ptr(),
                )
            }
        }
    }
}

/// Entradas por pasada del kernel de varias entradas.
pub const ENTRADAS_POR_PASADA: usize = 4;

/// El producto de una fila con varias entradas seguidas: la `i` es
/// `xq[i · k..]` con sus escalas en `xe[i · k / 256..]`, y va a
/// `salida[i]`. Las copias buscan los puntos una vez por cada
/// [`ENTRADAS_POR_PASADA`] entradas (la escalar, que es la definición, va
/// de a una); las que sobran van por [`fila_con`]. Da lo mismo, bit a bit,
/// que [`fila_con`] entrada por entrada.
pub fn filas_con(
    copia: Copia,
    d: &Diccionarios,
    fila: &[u8],
    xq: &[i8],
    xe: &[f32],
    salida: &mut [f32],
) {
    let bloques = fila.len() / BYTES_BLOQUE;
    let (k, m) = (bloques * PESOS_BLOQUE, salida.len());
    assert!(
        fila.len() == bloques * BYTES_BLOQUE && xq.len() == m * k && xe.len() == m * bloques,
        "v12: la fila, las entradas y sus escalas no coinciden"
    );
    assert!(d.tablas.iter().all(|t| t.len() == PUNTOS));
    const R: usize = ENTRADAS_POR_PASADA;
    let pasadas = if copia == Copia::Escalar { 0 } else { m / R };
    let externo = kernel4_de(copia).filter(|_| disponibles().contains(&copia));
    if pasadas > 0 && copia == Copia::Ada {
        assert!(
            bloques <= 1 << 16
                && d.pasos.iter().all(|p| (0.0..=1.0).contains(p))
                && xe.iter().all(|e| (0.0..=1.0e6).contains(e)),
            "v12: fuera de la precondición de la copia de Ada"
        );
    }
    for p in 0..pasadas {
        let (q, e) = (
            &xq[p * R * k..(p + 1) * R * k],
            &xe[p * R * bloques..(p + 1) * R * bloques],
        );
        let s = &mut salida[p * R..(p + 1) * R];
        match (copia, externo) {
            #[cfg(target_arch = "x86_64")]
            (Copia::Rust, _) if crate::kernels::cpu_avx2() => {
                // SEGURIDAD: AVX2 está, y los largos se comprobaron arriba.
                let r = unsafe {
                    avx2::filas::<R>(
                        d,
                        fila,
                        std::array::from_fn(|i| &q[i * k..(i + 1) * k]),
                        std::array::from_fn(|i| &e[i * bloques..(i + 1) * bloques]),
                    )
                };
                s.copy_from_slice(&r);
            }
            (_, Some(kernel)) => {
                // SEGURIDAD: los largos se comprobaron arriba, la copia está
                // en la compilación y la CPU la corre.
                unsafe {
                    kernel(
                        d.tablas[0].as_ptr().cast(),
                        d.tablas[1].as_ptr().cast(),
                        d.pasos.as_ptr(),
                        fila.as_ptr(),
                        bloques,
                        q.as_ptr(),
                        e.as_ptr(),
                        s.as_mut_ptr(),
                    )
                }
            }
            _ => {
                for (i, v) in s.iter_mut().enumerate() {
                    *v = fila_con(
                        copia,
                        d,
                        fila,
                        &q[i * k..(i + 1) * k],
                        &e[i * bloques..(i + 1) * bloques],
                    );
                }
            }
        }
    }
    for i in pasadas * R..m {
        salida[i] = fila_con(
            copia,
            d,
            fila,
            &xq[i * k..(i + 1) * k],
            &xe[i * bloques..(i + 1) * bloques],
        );
    }
}

// ─── La multiplicación ──────────────────────────────────────────────────────

/// Columnas por tarea: como [`crate::ops`], para que una matriz chica no se
/// parta en tareas más caras que su cuenta.
const COLUMNAS_POR_TAREA: usize = 16;

/// `dst[m, n] = lhs[m, k] · W[n, k]ᵀ` con `W` en v12.
pub fn matmul(
    forma: (usize, usize, usize),
    lhs: &[f32],
    pesos: &[u8],
    dst: &mut [f32],
) -> Result<(), String> {
    matmul_con(elegida(), forma, lhs, pesos, dst)
}

/// [`matmul`] con una copia concreta del producto de una fila.
pub fn matmul_con(
    copia: Copia,
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    pesos: &[u8],
    dst: &mut [f32],
) -> Result<(), String> {
    if !k.is_multiple_of(PESOS_BLOQUE) {
        return Err(format!(
            "v12: una fila de {k} no es múltiplo de {PESOS_BLOQUE}"
        ));
    }
    if lhs.len() != m * k || dst.len() != m * n {
        return Err("v12: lhs o dst no miden lo que dicen las formas".into());
    }
    let bytes_fila = k / PESOS_BLOQUE * BYTES_BLOQUE;
    if pesos.len() < n * bytes_fila {
        return Err(format!(
            "v12: hacen falta {} bytes y hay {}",
            n * bytes_fila,
            pesos.len()
        ));
    }
    let d = globales()?;
    // Las m entradas seguidas: cada bloque de 256 se gira y se escala solo, y
    // k es múltiplo de 256, así que es lo mismo que una por una.
    let e = Entrada::nueva(lhs);
    if m == 1 {
        dst.par_chunks_mut(COLUMNAS_POR_TAREA)
            .enumerate()
            .for_each(|(t, salida)| {
                for (j, s) in salida.iter_mut().enumerate() {
                    let c = t * COLUMNAS_POR_TAREA + j;
                    *s = fila_con(
                        copia,
                        d,
                        &pesos[c * bytes_fila..(c + 1) * bytes_fila],
                        &e.q,
                        &e.e,
                    );
                }
            });
        return Ok(());
    }
    // Varias entradas: cada fila de pesos se lee una vez para todas, en orden
    // columna-fila, y se traspone al final.
    let mut t = vec![0f32; n * m];
    t.par_chunks_mut(m * COLUMNAS_POR_TAREA)
        .enumerate()
        .for_each(|(tarea, salida)| {
            for (j, s) in salida.chunks_mut(m).enumerate() {
                let c = tarea * COLUMNAS_POR_TAREA + j;
                let w = &pesos[c * bytes_fila..(c + 1) * bytes_fila];
                filas_con(copia, d, w, &e.q, &e.e, s);
            }
        });
    for c in 0..n {
        for f in 0..m {
            dst[f * n + c] = t[c * m + f];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Diccionarios de prueba al azar, en la grilla de i8, sin entrenar.
    fn de_prueba() -> Diccionarios {
        let mut a = crate::daiss::Azar::con_semilla(12);
        let mut tabla = || -> Vec<[i8; 8]> {
            (0..PUNTOS)
                .map(|_| std::array::from_fn(|_| ((a.siguiente() % 255) as i32 - 127) as i8))
                .collect()
        };
        let mut t0 = tabla();
        let mut t1 = tabla();
        // Que la coordenada más grande sea 127, como la deja `en_i8`.
        t0[0][0] = 127;
        t1[0][0] = -127;
        Diccionarios {
            tablas: [t0, t1],
            pasos: [0.031, 0.0123],
        }
    }

    fn bloques_al_azar(n_bloques: usize, semilla: u64) -> Vec<u8> {
        let mut a = crate::daiss::Azar::con_semilla(semilla);
        let mut v = Vec::new();
        for _ in 0..n_bloques {
            let i1: [u16; GRUPOS] = std::array::from_fn(|_| (a.siguiente() % 4096) as u16);
            let i2: [u16; GRUPOS] = std::array::from_fn(|_| (a.siguiente() % 4096) as u16);
            let s1 = (a.siguiente() % 1000) as f32 / 997.0 + 0.01;
            let s2 = (a.siguiente() % 1000) as f32 / 4001.0;
            empaquetar_bloque(&i1, &i2, s1, s2, &mut v);
        }
        v
    }

    #[test]
    fn empaquetar_y_leer_da_lo_mismo() {
        let mut a = crate::daiss::Azar::con_semilla(3);
        let i1: [u16; GRUPOS] = std::array::from_fn(|_| (a.siguiente() % 4096) as u16);
        let i2: [u16; GRUPOS] = std::array::from_fn(|_| (a.siguiente() % 4096) as u16);
        let mut v = Vec::new();
        empaquetar_bloque(&i1, &i2, 0.5, 0.125, &mut v);
        assert_eq!(v.len(), BYTES_BLOQUE);
        assert_eq!(indices(&v), (i1, i2));
        assert_eq!(escalas(&v), (0.5, 0.125));
    }

    #[test]
    fn los_diccionarios_van_y_vuelven_por_bytes() {
        let d = de_prueba();
        let e = Diccionarios::de_bytes_f32(&d.bytes_f32(0), &d.bytes_f32(1)).unwrap();
        assert!(e.tablas == d.tablas);
        for (p, q) in e.pasos.iter().zip(&d.pasos) {
            assert!((p / q - 1.0).abs() < 1e-6);
        }
    }

    /// La fila contra la cuenta directa en f64 con los pesos descuantizados.
    #[test]
    fn la_fila_es_el_producto_con_los_pesos_girados() {
        let d = de_prueba();
        let k = 4 * PESOS_BLOQUE;
        let w = bloques_al_azar(4, 5);
        let mut a = crate::daiss::Azar::con_semilla(9);
        let x: Vec<f32> = (0..k)
            .map(|_| (a.siguiente() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let e = Entrada::nueva(&x);
        let mut wg = vec![0f32; k];
        descuantizar_girado(&d, &w, &mut wg);
        // La entrada girada sin redondear a i8.
        let mut xg = x.clone();
        crate::lattice::girar(&mut xg, PESOS_BLOQUE, signos());
        let exacto: f64 = wg.iter().zip(&xg).map(|(a, b)| *a as f64 * *b as f64).sum();
        let r = fila_referencia(&d, &w, &e.q, &e.e) as f64;
        // El error es el de pasar la entrada a i8: ~0,4% de su escala.
        let escala: f64 = wg.iter().map(|v| (*v as f64).abs()).sum::<f64>() * 0.01;
        assert!((r - exacto).abs() < escala, "{r} contra {exacto}");
    }

    /// Todas las copias de esta compilación contra la referencia, bit a bit,
    /// con escalas normales, subnormales y cero, y entradas con -127 y 127.
    #[test]
    fn todas_las_copias_dan_lo_mismo() {
        // Con todos los lenguajes y una CPU con AVX2, son las siete.
        #[cfg(all(
            feature = "c",
            feature = "zig",
            feature = "fortran",
            feature = "ada",
            target_arch = "x86_64"
        ))]
        if crate::kernels::cpu_avx2() {
            assert_eq!(disponibles().len(), 7, "{:?}", disponibles());
        }
        let d = de_prueba();
        for (bloques, semilla) in [(1, 11), (8, 12), (38, 13)] {
            let mut w = bloques_al_azar(bloques, semilla);
            // Una escala subnormal y una en cero.
            w[96..98].copy_from_slice(&3u16.to_le_bytes());
            if bloques > 1 {
                w[BYTES_BLOQUE + 98..BYTES_BLOQUE + 100].copy_from_slice(&0u16.to_le_bytes());
            }
            let mut a = crate::daiss::Azar::con_semilla(semilla + 7);
            let x: Vec<f32> = (0..bloques * PESOS_BLOQUE)
                .map(|_| (a.siguiente() % 4001) as f32 / 97.0 - 20.6)
                .collect();
            let e = Entrada::nueva(&x);
            let r = fila_referencia(&d, &w, &e.q, &e.e);
            for copia in disponibles() {
                let f = fila_con(*copia, &d, &w, &e.q, &e.e);
                assert_eq!(
                    r.to_bits(),
                    f.to_bits(),
                    "{copia:?}, {bloques} bloques: {r} contra {f}"
                );
            }
        }
    }

    #[test]
    fn varias_entradas_dan_lo_mismo_que_una_por_una() {
        let d = de_prueba();
        for (bloques, entradas, semilla) in [(1, 1, 21), (3, 4, 22), (10, 7, 23), (38, 9, 24)] {
            let mut w = bloques_al_azar(bloques, semilla);
            // Una escala subnormal y una en cero, como en la de una entrada.
            w[96..98].copy_from_slice(&3u16.to_le_bytes());
            if bloques > 1 {
                w[BYTES_BLOQUE + 98..BYTES_BLOQUE + 100].copy_from_slice(&0u16.to_le_bytes());
            }
            let k = bloques * PESOS_BLOQUE;
            let mut a = crate::daiss::Azar::con_semilla(semilla + 50);
            let x: Vec<f32> = (0..entradas * k)
                .map(|_| (a.siguiente() % 4001) as f32 / 97.0 - 20.6)
                .collect();
            let e = Entrada::nueva(&x);
            for copia in disponibles() {
                let mut s = vec![0f32; entradas];
                filas_con(*copia, &d, &w, &e.q, &e.e, &mut s);
                for (i, v) in s.iter().enumerate() {
                    let r = fila_referencia(
                        &d,
                        &w,
                        &e.q[i * k..(i + 1) * k],
                        &e.e[i * bloques..(i + 1) * bloques],
                    );
                    assert_eq!(
                        r.to_bits(),
                        v.to_bits(),
                        "{copia:?}, entrada {i} de {entradas}"
                    );
                }
            }
        }
    }

    #[test]
    fn el_kernel_da_lo_mismo_que_la_referencia_bit_a_bit() {
        let d = de_prueba();
        for (bloques, semilla) in [(1, 1), (10, 2), (38, 3)] {
            let w = bloques_al_azar(bloques, semilla);
            let mut a = crate::daiss::Azar::con_semilla(semilla + 100);
            let x: Vec<f32> = (0..bloques * PESOS_BLOQUE)
                .map(|_| (a.siguiente() % 2001) as f32 / 300.0 - 3.3)
                .collect();
            let e = Entrada::nueva(&x);
            let r = fila_referencia(&d, &w, &e.q, &e.e);
            let f = fila(&d, &w, &e.q, &e.e);
            assert_eq!(
                r.to_bits(),
                f.to_bits(),
                "{bloques} bloques: {r} contra {f}"
            );
        }
    }

    /// De punta a punta: cuantizar con la Hessiana dejando los códigos,
    /// empaquetar y descuantizar da los mismos pesos que dejó el cuantizador.
    #[test]
    fn empaquetar_reconstruye_lo_que_cuantizo_la_hessiana() {
        let d = de_prueba();
        let puntos = |e: usize| -> Vec<[f32; 8]> {
            d.tablas[e]
                .iter()
                .map(|p| p.map(|q| q as f32 * d.pasos[e]))
                .collect()
        };
        let (p1, p2) = (puntos(0), puntos(1));
        let dic1 = crate::codebook::Diccionario::de_puntos(&p1);
        let dic2 = crate::codebook::Diccionario::de_puntos(&p2);
        let (n, k) = (3, 2 * PESOS_BLOQUE);
        let mut a = crate::daiss::Azar::con_semilla(21);
        let w: Vec<f32> = (0..n * k)
            .map(|_| (a.siguiente() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        // Un factor de Hessiana cualquiera, triangular inferior y con la
        // diagonal positiva.
        let mut m = vec![0f32; k * k];
        for i in 0..k {
            m[i * k + i] = 1.0 + (i % 7) as f32 * 0.1;
            if i > 0 {
                m[i * k + i - 1] = 0.05;
            }
        }
        for metrica in [false, true] {
            let mut q = w.clone();
            let mut codigos = vec![0u16; n * k / 8 * 2];
            let mut escalas = vec![0f32; n * k / PESOS_BLOQUE * 2];
            crate::lattice::cuantizar_con_hessiana_y_codigos(
                &mut q,
                n,
                k,
                &m,
                PESOS_BLOQUE,
                metrica,
                &[
                    crate::lattice::Etapa::Dic(&dic1),
                    crate::lattice::Etapa::Dic(&dic2),
                ],
                &mut codigos,
                &mut escalas,
            );
            let bytes = empaquetar(&codigos, &escalas, n, k).unwrap();
            assert_eq!(bytes.len(), n * k / PESOS_BLOQUE * BYTES_BLOQUE);
            let mut r = vec![0f32; n * k];
            descuantizar_girado(&d, &bytes, &mut r);
            for (x, y) in q.iter().zip(&r) {
                assert!((x - y).abs() <= 1e-5 * (1.0 + x.abs()), "{x} contra {y}");
            }
        }
    }

    /// Girar y desgirar: `descuantizar` deja los pesos de verdad, y el
    /// producto con la entrada sin girar es el mismo.
    #[test]
    fn sin_el_giro_el_producto_no_cambia() {
        let d = de_prueba();
        let w = bloques_al_azar(2, 7);
        let mut wg = vec![0f32; 2 * PESOS_BLOQUE];
        descuantizar_girado(&d, &w, &mut wg);
        let mut wr = wg.clone();
        let s = signos();
        for t in wr.as_chunks_mut::<PESOS_BLOQUE>().0 {
            crate::lattice::hadamard(t);
            t.iter_mut().zip(s).for_each(|(v, s)| *v *= s);
        }
        let mut a = crate::daiss::Azar::con_semilla(8);
        let x: Vec<f32> = (0..2 * PESOS_BLOQUE)
            .map(|_| (a.siguiente() % 101) as f32 / 50.0 - 1.0)
            .collect();
        let mut xg = x.clone();
        crate::lattice::girar(&mut xg, PESOS_BLOQUE, s);
        let p1: f64 = wr.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
        let p2: f64 = wg.iter().zip(&xg).map(|(a, b)| *a as f64 * *b as f64).sum();
        assert!(
            (p1 - p2).abs() < 1e-3 * p1.abs().max(1.0),
            "{p1} contra {p2}"
        );
    }
}
