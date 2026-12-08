//! Pesos como puntos de la red E8, y la cuantización que mira la Hessiana
//! (ROADMAP §12, DECISIONES §40 y §42).
//!
//! ## E8
//!
//! Cada grupo de 8 pesos va al punto más cercano de la red E8 —la de
//! empaquetado de esferas más densa en 8 dimensiones— dentro de la bola de
//! norma² ≤ 10: 56.881 puntos, un índice de 16 bits, 2 bits por peso más una
//! escala f16 por bloque. Antes, cada bloque de la fila se gira con una
//! transformada de Hadamard con signos fijos: no cambia las distancias y deja
//! los pesos más parecidos a una gaussiana. Al usar el modelo, la entrada se
//! gira igual, porque `w · x = (Hw) · (Hx)` con `H` ortogonal.
//!
//! ## La Hessiana
//!
//! Redondear cada grupo al punto más cercano minimiza `‖w − ŵ‖²`, pero lo que
//! importa es la salida de la capa: `‖(w − ŵ) · X‖²` sobre entradas reales,
//! o sea `e · H · eᵀ` con `e = w − ŵ` y `H = Xᵀ X`. Con `H = M Mᵀ`
//! (Cholesky, `M` triangular inferior):
//!
//! ```text
//! e H eᵀ = ‖e M‖²,      (e M)_j = Σ_{i ≥ j} e_i · M_ij
//! ```
//!
//! La coordenada `j` de `e M` solo depende de los errores de las columnas
//! `i ≥ j`. Así que, yendo de la última columna a la primera, cuando le toca
//! al grupo `B` ya se conocen todos los errores que lo afectan, sumados en
//! `acc_B = Σ_{i después de B} e_i · M_iB`, y lo mejor que puede hacer el
//! grupo es anularlos:
//!
//! ```text
//! ‖e_B · M_BB + acc_B‖²  es mínimo con  e_B = −acc_B · M_BB⁻¹
//! ⇒  ŵ_B = E8(w_B + c_B),   c_B · M_BB = acc_B
//! ```
//!
//! Es la misma idea que GPTQ y el LDLQ de QuIP, escrita con el Cholesky de
//! `H` y no con el de su inversa: no hace falta invertir nada. El error de
//! cada grupo se compensa en los que faltan, y lo que queda es solo el
//! redondeo de E8 en la métrica de `M_BB`.
//!
//! Las sumas a `acc` de los bloques ya hechos se aplican de una vez por
//! bloque con la sgemm (`acc[:, ..s] += E · M[s..s+b, ..s]`): es casi todo el
//! cálculo, y en tandas va a la velocidad de la sgemm.

use rayon::prelude::*;

use crate::codebook::Diccionario;
use crate::kernels::sgemm::{sgemm, Mat};
use crate::quant::{f16_a_f32, f32_a_f16};

/// El punto de D8 más cercano a `x`: redondear cada coordenada y, si la suma
/// queda impar, redondear para el otro lado la que más perdió (Conway y
/// Sloane, cap. 20).
pub fn d8(x: &[f32; 8]) -> [f32; 8] {
    let mut r = x.map(f32::round);
    let suma: f32 = r.iter().sum();
    if (suma as i64).rem_euclid(2) != 0 {
        let (i, _) = x
            .iter()
            .zip(&r)
            .map(|(a, b)| (a - b).abs())
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        r[i] += if x[i] > r[i] { 1.0 } else { -1.0 };
    }
    r
}

fn dist2(a: &[f32; 8], b: &[f32; 8]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

fn norma2(a: &[f32; 8]) -> f32 {
    a.iter().map(|x| x * x).sum()
}

/// E8 = D8 ∪ (D8 + ½): el más cercano de los dos.
pub fn e8(x: &[f32; 8]) -> [f32; 8] {
    let a = d8(x);
    let medio = x.map(|v| v - 0.5);
    let b = d8(&medio).map(|v| v + 0.5);
    if dist2(x, &a) <= dist2(x, &b) {
        a
    } else {
        b
    }
}

/// Norma² máxima del código: los puntos de E8 con norma² ≤ 10 son
/// 1 + 240 + 2160 + 6720 + 17520 + 30240 = 56.881, que entran en 16 bits.
pub const BOLA: f32 = 10.0;

/// El punto del código más cercano a `x`. Si el más cercano de la red se sale
/// de la bola, se prueba con `x` encogido hasta que caiga adentro, y se queda
/// el que menos se aleja del `x` original.
pub fn codigo_e8(x: &[f32; 8]) -> [f32; 8] {
    codigo_e8_en(x, BOLA)
}

/// La bola chica de la segunda etapa de [`e8_con_hessiana`] con residuo: el
/// cero y las 240 raíces, 241 puntos en 8 bits.
pub const BOLA_RAICES: f32 = 2.0;

/// Como [`codigo_e8`], con la bola que se pida.
pub fn codigo_e8_en(x: &[f32; 8], bola: f32) -> [f32; 8] {
    if bola == BOLA_RAICES {
        return raiz_mas_cercana(x);
    }
    let p = e8(x);
    if norma2(&p) <= bola {
        return p;
    }
    let mut mejor = [0f32; 8];
    let mut mejor_d = dist2(x, &mejor);
    let mut a = 0.97f32;
    while a > 0.2 {
        let q = e8(&x.map(|v| v * a));
        if norma2(&q) <= bola {
            let d = dist2(x, &q);
            if d < mejor_d {
                mejor = q;
                mejor_d = d;
            }
        }
        a -= 0.03;
    }
    mejor
}

/// El punto más cercano a `x` entre el cero y las 240 raíces, exacto y sin
/// recorrerlas: `‖x − r‖² = ‖x‖² − 2·x·r + 2`, así que gana la raíz de mayor
/// `x·r`, y solo si pasa de 1 le gana al cero. Entre las `±eᵢ ± eⱼ` la mayor
/// toma las dos coordenadas de más `|x|` con su signo; entre las `(±½)⁸`,
/// todos los signos de `x`, y si los negativos quedan impares se da vuelta
/// el de menor `|x|`.
pub fn raiz_mas_cercana(x: &[f32; 8]) -> [f32; 8] {
    let signo = |v: f32| if v < 0.0 { -1.0 } else { 1.0 };
    let mut orden: [usize; 8] = std::array::from_fn(|i| i);
    orden.sort_by(|a, b| x[*b].abs().total_cmp(&x[*a].abs()));
    let (i, j) = (orden[0], orden[1]);
    let p1 = x[i].abs() + x[j].abs();
    let negativos = x.iter().filter(|v| **v < 0.0).count();
    let minimo = orden[7];
    let mut p2 = x.iter().map(|v| v.abs()).sum::<f32>() / 2.0;
    if negativos % 2 == 1 {
        p2 -= x[minimo].abs();
    }
    if p1.max(p2) <= 1.0 {
        return [0.0; 8];
    }
    if p1 >= p2 {
        let mut r = [0f32; 8];
        r[i] = signo(x[i]);
        r[j] = signo(x[j]);
        r
    } else {
        std::array::from_fn(|l| {
            let s = signo(x[l]);
            if negativos % 2 == 1 && l == minimo {
                -s * 0.5
            } else {
                s * 0.5
            }
        })
    }
}

/// `x` por E8 con escala `s`: lo que guardaría y devolvería el modelo.
pub fn grupo_e8(x: &[f32; 8], s: f32) -> [f32; 8] {
    grupo_e8_en(x, s, BOLA)
}

/// Como [`grupo_e8`], con la bola que se pida.
pub fn grupo_e8_en(x: &[f32; 8], s: f32, bola: f32) -> [f32; 8] {
    codigo_e8_en(&x.map(|w| w / s), bola).map(|q| q * s)
}

/// La escala de un bloque, buscada en una grilla alrededor del RMS (un punto
/// de la bola anda por RMS 1) y redondeada a f16, como quedaría guardada.
pub fn escala_e8(x: &[f32]) -> f32 {
    escala_e8_en(x, BOLA)
}

/// Como [`escala_e8`], con la bola que se pida. Con la bola chica, la grilla
/// es geométrica y más ancha (de 0,25 a 4 veces el RMS): lo que deja la
/// primera etapa no se parece en nada a un punto de la bola grande.
pub fn escala_e8_en(x: &[f32], bola: f32) -> f32 {
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
    if rms == 0.0 {
        return 0.0;
    }
    let (grupos, _) = x.as_chunks::<8>();
    let mut mejor = f64::INFINITY;
    let mut mejor_s = 0f32;
    let pasos = if bola == BOLA { 24 } else { 32 };
    for paso in 0..pasos {
        let f = if bola == BOLA {
            0.45 + 0.05 * paso as f32
        } else {
            0.25 * 1.0935f32.powi(paso)
        };
        let s = f16_a_f32(f32_a_f16(rms * f));
        let mut err = 0f64;
        for g in grupos {
            let q = grupo_e8_en(g, s, bola);
            err += g
                .iter()
                .zip(&q)
                .map(|(a, b)| ((a - b) as f64).powi(2))
                .sum::<f64>();
            if err >= mejor {
                break;
            }
        }
        if err < mejor {
            mejor = err;
            mejor_s = s;
        }
    }
    mejor_s
}

/// La escala de un bloque por cuadrados mínimos alternados, como
/// [`crate::codebook::Diccionario::escala_con`]: desde `RMS · f` para cada
/// `f` de `factores`, `pasos` decodificaciones del bloque con la escala ya en
/// f16; cada una da el error de esa escala y la siguiente, `Σ x·q / Σ q·q`.
/// Gana la de menor error de todas las probadas (DECISIONES §63).
pub fn escala_e8_als(x: &[f32], bola: f32, factores: &[f32], pasos: usize) -> f32 {
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
    if rms == 0.0 {
        return 0.0;
    }
    let (grupos, _) = x.as_chunks::<8>();
    let mut mejor = (f64::INFINITY, 0f32);
    for f in factores {
        let mut s = f16_a_f32(f32_a_f16(rms * f));
        for _ in 0..pasos {
            if s.is_nan() || s <= 0.0 {
                break;
            }
            let (mut e, mut xq, mut qq) = (0f64, 0f64, 0f64);
            for g in grupos {
                let q = codigo_e8_en(&g.map(|v| v / s), bola);
                for l in 0..8 {
                    e += ((g[l] - q[l] * s) as f64).powi(2);
                    xq += (g[l] * q[l]) as f64;
                    qq += (q[l] * q[l]) as f64;
                }
            }
            if e < mejor.0 {
                mejor = (e, s);
            }
            if qq == 0.0 {
                break;
            }
            let siguiente = f16_a_f32(f32_a_f16((xq / qq) as f32));
            if siguiente == s {
                break;
            }
            s = siguiente;
        }
    }
    mejor.1
}

/// Un bloque por E8, sin mirar la Hessiana, en su sitio.
pub fn bloque_e8(x: &mut [f32]) {
    let s = escala_e8(x);
    let (grupos, _) = x.as_chunks_mut::<8>();
    for g in grupos {
        *g = if s == 0.0 { [0.0; 8] } else { grupo_e8(g, s) };
    }
}

/// Transformada de Walsh-Hadamard rápida, normalizada: ortogonal y su propia
/// inversa.
pub fn hadamard(x: &mut [f32]) {
    let n = x.len();
    let mut h = 1;
    while h < n {
        for i in (0..n).step_by(2 * h) {
            for j in i..i + h {
                let (a, b) = (x[j], x[j + h]);
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
        h *= 2;
    }
    let f = 1.0 / (n as f32).sqrt();
    x.iter_mut().for_each(|v| *v *= f);
}

/// Signos al azar fijos para el giro: los mismos en todos los bloques, que es
/// lo que permite girar la entrada una sola vez al usar el modelo.
pub fn signos(n: usize) -> Vec<f32> {
    let mut a = crate::daiss::Azar::con_semilla(0xE8);
    (0..n)
        .map(|_| if a.siguiente() & 1 == 0 { 1.0 } else { -1.0 })
        .collect()
}

/// El bloque de giro y de escala para filas de `k`: 256, o la potencia de 2
/// más grande que divida a `k` (128 en el 0,5B, cuyo ancho es 896 = 7 · 128).
pub fn bloque_para(k: usize) -> usize {
    let mut b = 256;
    while b > 8 && !k.is_multiple_of(b) {
        b /= 2;
    }
    b
}

/// Gira cada tramo de `b` de cada fila: `Hadamard(signos · x)`.
pub fn girar(filas: &mut [f32], b: usize, signos: &[f32]) {
    filas.par_chunks_mut(b).for_each(|t| {
        t.iter_mut().zip(signos).for_each(|(v, s)| *v *= s);
        hadamard(t);
    });
}

/// Deshace [`girar`]: Hadamard otra vez y los mismos signos.
pub fn desgirar(filas: &mut [f32], b: usize, signos: &[f32]) {
    filas.par_chunks_mut(b).for_each(|t| {
        hadamard(t);
        t.iter_mut().zip(signos).for_each(|(v, s)| *v *= s);
    });
}

/// `H = Σ xᵀ x` de las entradas de una matriz, en f64.
pub struct Hessiana {
    pub k: usize,
    pub h: Vec<f64>,
    pub tokens: usize,
}

impl Hessiana {
    pub fn nueva(k: usize) -> Self {
        Self {
            k,
            h: vec![0.0; k * k],
            tokens: 0,
        }
    }

    /// Suma `Xᵀ X` de `x` (`t × k`, por token). La tanda va por la sgemm en
    /// f32 y se acumula en f64.
    pub fn sumar(&mut self, x: &[f32]) {
        let k = self.k;
        let t = x.len() / k;
        if t == 0 {
            return;
        }
        let mut c = vec![0f32; k * k];
        let xt = Mat {
            datos: x,
            fila: 1,
            col: k,
        };
        let xm = Mat {
            datos: x,
            fila: k,
            col: 1,
        };
        sgemm((k, k, t), &xt, &xm, &mut c, k);
        self.h
            .par_iter_mut()
            .zip(c.par_iter())
            .for_each(|(h, c)| *h += *c as f64);
        self.tokens += t;
    }

    /// `M` con `H + λ·media(diag)·I = M Mᵀ` (λ: [`AMORTIGUADO`]), en f32 (fila por fila, la parte
    /// de arriba en cero). El amortiguado es el de GPTQ: sin él, con menos
    /// tokens que columnas, `H` no tiene inversa.
    pub fn factor(&self, lambda: f64) -> Result<Vec<f32>, String> {
        let k = self.k;
        let mut a = self.h.clone();
        let media = (0..k).map(|i| a[i * k + i]).sum::<f64>() / k as f64;
        let amort = (lambda * media).max(1e-8);
        for i in 0..k {
            a[i * k + i] += amort;
        }
        cholesky(&mut a, k)?;
        Ok(a.iter().map(|v| *v as f32).collect())
    }
}

/// Ancho de los paneles del Cholesky por bloques: el panel (`k × 64` en f64,
/// 2,4 MB con k = 4864) entra en la caché y cada fila lo lee entero.
const PANEL: usize = 64;

/// Cholesky inferior en su sitio (`A = L Lᵀ`, fila por fila; arriba queda en
/// cero), por bloques: el bloque diagonal, el panel de abajo y la
/// actualización del resto, las dos últimas en paralelo por filas.
pub fn cholesky(a: &mut [f64], k: usize) -> Result<(), String> {
    assert_eq!(a.len(), k * k);
    let mut j0 = 0;
    while j0 < k {
        let jb = PANEL.min(k - j0);
        // 1. El bloque diagonal, sin bloques.
        for j in j0..j0 + jb {
            let mut d = a[j * k + j];
            for p in j0..j {
                d -= a[j * k + p] * a[j * k + p];
            }
            if d.is_nan() || d <= 0.0 {
                return Err(format!("Cholesky: pivote {d} en la columna {j}"));
            }
            let d = d.sqrt();
            a[j * k + j] = d;
            for i in j + 1..j0 + jb {
                let mut v = a[i * k + j];
                for p in j0..j {
                    v -= a[i * k + p] * a[j * k + p];
                }
                a[i * k + j] = v / d;
            }
        }
        let diag: Vec<f64> = (j0..j0 + jb)
            .flat_map(|j| a[j * k + j0..j * k + j0 + jb].to_vec())
            .collect();
        let resto = j0 + jb;
        // 2. El panel: las filas de abajo, columnas j0..j0+jb.
        a[resto * k..].par_chunks_mut(k).for_each(|fila| {
            for j in 0..jb {
                let mut v = fila[j0 + j];
                for p in 0..j {
                    v -= fila[j0 + p] * diag[j * jb + p];
                }
                fila[j0 + j] = v / diag[j * jb + j];
            }
        });
        // 3. El resto: A[i, c] -= L[i, panel] · L[c, panel], para c ≤ i.
        let panel: Vec<f64> = (resto..k)
            .flat_map(|i| a[i * k + j0..i * k + j0 + jb].to_vec())
            .collect();
        a[resto * k..]
            .par_chunks_mut(k)
            .enumerate()
            .for_each(|(ii, fila)| {
                let li = &panel[ii * jb..(ii + 1) * jb];
                for cc in 0..=ii {
                    let lc = &panel[cc * jb..(cc + 1) * jb];
                    let s: f64 = li.iter().zip(lc).map(|(x, y)| x * y).sum();
                    fila[resto + cc] -= s;
                }
            });
        j0 += jb;
    }
    for i in 0..k {
        a[i * k + i + 1..(i + 1) * k].fill(0.0);
    }
    Ok(())
}

/// Cómo se cuantiza una etapa de cada grupo de 8.
#[derive(Clone, Copy)]
pub enum Etapa<'a> {
    /// E8 en la bola de norma² ≤ la que se da ([`BOLA`] o [`BOLA_RAICES`]).
    E8(f32),
    /// Un diccionario de puntos (`codebook`), con búsqueda exacta.
    Dic(&'a Diccionario),
}

impl Etapa<'_> {
    fn escala(&self, x: &[f32]) -> f32 {
        match self {
            Etapa::E8(bola) if *bola == BOLA_RAICES => {
                escala_e8_als(x, *bola, &ESCALA_E8_RAICES, 3)
            }
            Etapa::E8(bola) => escala_e8_als(x, *bola, &ESCALA_E8_GRANDE, 3),
            Etapa::Dic(d) => d.escala(x),
        }
    }

    fn grupo(&self, t: &[f32; 8], s: f32) -> [f32; 8] {
        self.grupo_e_indice(t, s).0
    }

    /// El punto de `t` con escala `s` y su índice en el diccionario (0 en
    /// E8). En un diccionario es lo mismo que `Diccionario::grupo`.
    fn grupo_e_indice(&self, t: &[f32; 8], s: f32) -> ([f32; 8], u16) {
        match self {
            Etapa::E8(bola) => (grupo_e8_en(t, s, *bola), 0),
            Etapa::Dic(d) => {
                let i = d.indice(&t.map(|v| v / s));
                (d.punto(i).map(|q| q * s), i as u16)
            }
        }
    }
}

/// Desde qué múltiplos del RMS busca [`escala_e8_als`] la escala de una
/// etapa de E8 al cuantizar con la Hessiana, con 3 decodificaciones desde
/// cada uno (DECISIONES §63): 12 por grupo en E8 residual, contra las 56 de
/// la grilla de [`escala_e8_en`], con el mismo error de los pesos (0,03121
/// contra 0,03130 en `blk.3.attn_v` del 0,5B) y un quinto de la CPU.
pub const ESCALA_E8_GRANDE: [f32; 2] = [0.8, 1.15];
/// Lo mismo para la segunda etapa, en las raíces.
pub const ESCALA_E8_RAICES: [f32; 2] = [0.6, 1.5];

/// El λ de [`Hessiana::factor`] (DECISIONES §62). GPTQ usa 0,01; con los 8
/// trozos de calibración eso sobreajusta: las columnas con poca activación
/// piden compensaciones grandes que en otro texto empeoran. En el 0,5B, E8
/// residual da KL 0,2305 con 0,01, 0,2037 con 0,03, **0,1898 con 0,1**,
/// 0,2065 con 0,3 y 0,2147 con 1; y los diccionarios de 12 bits sin la
/// métrica pasan de 0,995 a 0,212.
pub const AMORTIGUADO: f64 = 0.1;

/// Cuánto puede alejarse el objetivo compensado de un peso de su valor
/// original, en RMS de su fila: una red de seguridad (DECISIONES §62). La
/// compensación resuelve `c · M_BB = acc`, y con poco amortiguado, en
/// columnas donde la calibración casi no tiene activación, `c` crece. Con
/// λ = 0,01 una fila de `blk.11.ffn_up` del 0,5B terminó con error 19,6
/// veces su norma (KL 0,21 → 1,23): sus compensaciones quedaban entre 3 y 10
/// RMS, pero se iban sumando. Un tope de 3 la arreglaba, pero recortaba
/// compensaciones legítimas de E8 (13 pesos, KL 0,2305 → 0,2595); lo que la
/// arregló de verdad fue [`AMORTIGUADO`]. Con 10, ninguna corrida medida
/// recorta nada. `COSXAMIX_TOPE` lo cambia, para comparar (`0` lo apaga).
pub const TOPE_COMPENSACION: f32 = 10.0;

fn tope_compensacion() -> f32 {
    static T: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        match std::env::var("COSXAMIX_TOPE")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
        {
            Some(t) if t <= 0.0 => f32::INFINITY,
            Some(t) => t,
            None => TOPE_COMPENSACION,
        }
    })
}

/// Cuántos pesos recortó [`TOPE_COMPENSACION`] desde que arrancó el proceso.
pub static RECORTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Cuantiza `w` (`n × k`, ya girada) por E8 mirando la Hessiana: `m` es su
/// factor de [`Hessiana::factor`], en el mismo espacio girado. Deja en `w` lo
/// que reconstruiría el modelo. `b` es el bloque de escala, que también es
/// la tanda de la sgemm.
///
/// Con `metrica`, el punto de cada grupo se busca en la métrica de la
/// Hessiana ([`Metrica`]) y no en la euclídea.
///
/// Con `residuo` (la bola de la segunda etapa), cada grupo es la suma de dos
/// puntos: el primero por E8 con la bola grande, y el segundo, con su propia
/// escala por bloque, cuantiza lo que dejó el primero (DECISIONES §46). Con
/// [`BOLA_RAICES`] son 16 + 8 bits por grupo, 3,125 por peso con las dos
/// escalas; con [`BOLA`], 16 + 16, 4,125.
pub fn e8_con_hessiana(
    w: &mut [f32],
    n: usize,
    k: usize,
    m: &[f32],
    b: usize,
    metrica: bool,
    residuo: Option<f32>,
) {
    match residuo {
        Some(bola) => {
            cuantizar_con_hessiana(w, n, k, m, b, metrica, &[Etapa::E8(BOLA), Etapa::E8(bola)])
        }
        None => cuantizar_con_hessiana(w, n, k, m, b, metrica, &[Etapa::E8(BOLA)]),
    }
}

/// Como [`e8_con_hessiana`], con las etapas que se pidan (una o dos): cada
/// grupo es la suma de un punto por etapa, cada etapa con su escala por
/// bloque, y la segunda cuantiza lo que deja la primera (DECISIONES §46 y
/// §60).
pub fn cuantizar_con_hessiana(
    w: &mut [f32],
    n: usize,
    k: usize,
    m: &[f32],
    b: usize,
    metrica: bool,
    etapas: &[Etapa],
) {
    let mut codigos = vec![0u16; n * k / 8 * etapas.len()];
    let mut escalas = vec![0f32; n * k / b * etapas.len()];
    cuantizar_con_hessiana_y_codigos(w, n, k, m, b, metrica, etapas, &mut codigos, &mut escalas);
}

/// [`cuantizar_con_hessiana`], dejando además lo que se guarda en el archivo
/// (DECISIONES §66): en `codigos`, por fila y por grupo, el índice de cada
/// etapa en su diccionario (`E` seguidos por grupo, con `E` las etapas; 0 en
/// las de E8, que no tienen); en `escalas`, por fila y por bloque, la escala
/// de cada etapa. Los pesos que deja en `w` son exactamente los mismos.
#[allow(clippy::too_many_arguments)]
pub fn cuantizar_con_hessiana_y_codigos(
    w: &mut [f32],
    n: usize,
    k: usize,
    m: &[f32],
    b: usize,
    metrica: bool,
    etapas: &[Etapa],
    codigos: &mut [u16],
    escalas: &mut [f32],
) {
    assert!(matches!(etapas.len(), 1 | 2));
    let ne = etapas.len();
    assert_eq!(codigos.len(), n * k / 8 * ne);
    assert_eq!(escalas.len(), n * k / b * ne);
    let segunda = etapas.get(1).copied();
    assert_eq!(w.len(), n * k);
    assert_eq!(m.len(), k * k);
    assert!(k.is_multiple_of(b) && b.is_multiple_of(8));
    // acc[r, j] = Σ_{i ya hechas} e[r, i] · M[i, j]
    let mut acc = vec![0f32; n * k];
    // El tope de cada fila, con los pesos originales (después se pisan).
    let topes: Vec<f32> = w
        .par_chunks(k)
        .map(|f| tope_compensacion() * (f.iter().map(|v| v * v).sum::<f32>() / k as f32).sqrt())
        .collect();
    let mut errores = vec![0f32; n * b];
    for s0 in (0..k).step_by(b).rev() {
        // Las métricas de los grupos del bloque: dependen de las columnas,
        // no de la fila, así que se calculan una vez para todas.
        let metricas: Vec<Metrica> = if metrica {
            (0..b)
                .step_by(8)
                .map(|g| Metrica::de(m, k, s0 + g).con_diccionarios(etapas))
                .collect()
        } else {
            Vec::new()
        };
        w.par_chunks_mut(k)
            .zip(acc.par_chunks_mut(k))
            .zip(errores.par_chunks_mut(b))
            .zip(topes.par_iter())
            .zip(codigos.par_chunks_mut(k / 8 * ne))
            .zip(escalas.par_chunks_mut(k / b * ne))
            .for_each(|(((((fila, ac), err), tope), cod), esc)| {
                let tope = *tope;
                let recortar = |c: f32| -> f32 {
                    if c.abs() > tope {
                        RECORTES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        c.clamp(-tope, tope)
                    } else {
                        c
                    }
                };
                // La escala del bloque, con los objetivos que se conocen al
                // empezar: los de cada grupo con lo acumulado hasta acá.
                let mut objetivo = [0f32; 512];
                let objetivo = &mut objetivo[..b];
                for g in (0..b).step_by(8) {
                    let c = compensacion(&ac[s0 + g..s0 + g + 8], m, k, s0 + g);
                    for l in 0..8 {
                        objetivo[g + l] = fila[s0 + g + l] + recortar(c[l]);
                    }
                }
                let s = etapas[0].escala(objetivo);
                // La escala de la segunda etapa, con lo que la primera deja
                // de esos mismos objetivos.
                let s2 = match segunda {
                    Some(e2) if s != 0.0 => {
                        let (grupos, _) = objetivo.as_chunks_mut::<8>();
                        for g in grupos.iter_mut() {
                            let q = etapas[0].grupo(g, s);
                            for l in 0..8 {
                                g[l] -= q[l];
                            }
                        }
                        e2.escala(objetivo)
                    }
                    _ => 0.0,
                };
                esc[s0 / b * ne] = s;
                if ne == 2 {
                    esc[s0 / b * ne + 1] = s2;
                }
                // El punto de una etapa, y su índice si es un diccionario.
                let etapa = |t: &[f32; 8], s: f32, cual: usize, g: usize| -> ([f32; 8], u16) {
                    if s == 0.0 {
                        ([0.0; 8], 0)
                    } else if metrica {
                        metricas[g / 8].grupo_e_indice(t, s, etapas[cual], cual)
                    } else {
                        etapas[cual].grupo_e_indice(t, s)
                    }
                };
                for g in (0..b).step_by(8).rev() {
                    let j = s0 + g;
                    let c = compensacion(&ac[j..j + 8], m, k, j);
                    let t: [f32; 8] = std::array::from_fn(|l| fila[j + l] + recortar(c[l]));
                    let (mut q, i1) = etapa(&t, s, 0, g);
                    cod[j / 8 * ne] = i1;
                    if segunda.is_some() {
                        let t2: [f32; 8] = std::array::from_fn(|l| t[l] - q[l]);
                        let (q2, i2) = etapa(&t2, s2, 1, g);
                        cod[j / 8 * ne + 1] = i2;
                        for l in 0..8 {
                            q[l] += q2[l];
                        }
                    }
                    let mut e = [0f32; 8];
                    for l in 0..8 {
                        e[l] = fila[j + l] - q[l];
                        fila[j + l] = q[l];
                        err[g + l] = e[l];
                    }
                    // Los grupos que faltan de este bloque, ya.
                    for (l, el) in e.iter().enumerate() {
                        if *el == 0.0 {
                            continue;
                        }
                        let mf = &m[(j + l) * k + s0..(j + l) * k + j];
                        for (a, mv) in ac[s0..j].iter_mut().zip(mf) {
                            *a += el * mv;
                        }
                    }
                }
            });
        // Los bloques de antes, de una vez: acc[:, ..s0] += E · M[s0.., ..s0].
        if s0 > 0 {
            let ea = Mat {
                datos: &errores,
                fila: b,
                col: 1,
            };
            let mb = Mat {
                datos: &m[s0 * k..],
                fila: k,
                col: 1,
            };
            sgemm((n, s0, b), &ea, &mb, &mut acc, k);
        }
    }
}

/// Las 240 raíces de E8 —los vecinos más cercanos de cada punto—: las 112
/// de la forma `±eᵢ ± eⱼ` y las 128 de la forma `(±½)⁸` con una cantidad par
/// de signos menos.
pub fn raices() -> &'static [[f32; 8]] {
    static R: std::sync::OnceLock<Vec<[f32; 8]>> = std::sync::OnceLock::new();
    R.get_or_init(|| {
        let mut r = Vec::with_capacity(240);
        for i in 0..8 {
            for j in i + 1..8 {
                for (a, b) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                    let mut v = [0f32; 8];
                    v[i] = a;
                    v[j] = b;
                    r.push(v);
                }
            }
        }
        for bits in 0u32..256 {
            if bits.count_ones() % 2 == 0 {
                r.push(std::array::from_fn(|l| {
                    if bits >> l & 1 == 1 {
                        -0.5
                    } else {
                        0.5
                    }
                }));
            }
        }
        r
    })
}

/// [`raices`] por coordenada: `[l][i]` es la coordenada `l` de la raíz `i`.
fn raices_por_coordenada() -> &'static [[f32; 240]; 8] {
    static R: std::sync::OnceLock<[[f32; 240]; 8]> = std::sync::OnceLock::new();
    R.get_or_init(|| std::array::from_fn(|l| std::array::from_fn(|i| raices()[i][l])))
}

/// La métrica de un grupo de 8 columnas: lo que queda de error después de
/// compensar es `‖d · M_BB‖² = d · G · dᵀ` con `G = M_BB · M_BBᵀ`, no `‖d‖²`.
///
/// El punto se busca desde el más cercano en la euclídea, moviéndose a un
/// vecino `q + r` (`r`, una raíz) mientras baje el costo. El cambio es
/// `−2·r·(G·d) + r·G·r`, y `r·G·r` no depende de la fila: se calcula una vez
/// por grupo de columnas para las 240 raíces.
pub struct Metrica {
    g: [[f32; 8]; 8],
    rgr: Vec<f32>,
    /// `c·G·c / 2` de los puntos del diccionario de cada etapa que lo tenga.
    medios: [Vec<f32>; 2],
}

impl Metrica {
    pub fn de(m: &[f32], k: usize, j: usize) -> Self {
        let mb = |p: usize, l: usize| m[(j + p) * k + j + l];
        let mut g = [[0f32; 8]; 8];
        for (p, gp) in g.iter_mut().enumerate() {
            for (q, gpq) in gp.iter_mut().enumerate() {
                *gpq = (0..8).map(|l| mb(p, l) * mb(q, l)).sum();
            }
        }
        let rgr = raices()
            .iter()
            .map(|r| {
                (0..8)
                    .map(|p| r[p] * (0..8).map(|q| g[p][q] * r[q]).sum::<f32>())
                    .sum()
            })
            .collect();
        Self {
            g,
            rgr,
            medios: [Vec::new(), Vec::new()],
        }
    }

    /// Con lo que hace falta para buscar en los diccionarios de `etapas`.
    pub fn con_diccionarios(mut self, etapas: &[Etapa]) -> Self {
        for (i, e) in etapas.iter().enumerate().take(2) {
            if let Etapa::Dic(d) = e {
                self.medios[i] = d.medios_en(&self.g);
            }
        }
        self
    }

    /// `t` por la etapa `etapa` (la número `cual`) con escala `s`, en esta
    /// métrica. En un diccionario, el de menor `(t − c)·G·(t − c)`, exacto:
    /// el de mayor `c·(G·t) − c·G·c / 2`.
    pub fn grupo_de(&self, t: &[f32; 8], s: f32, etapa: Etapa, cual: usize) -> [f32; 8] {
        self.grupo_e_indice(t, s, etapa, cual).0
    }

    /// [`Metrica::grupo_de`] y el índice del punto en el diccionario (0 en
    /// E8).
    pub fn grupo_e_indice(
        &self,
        t: &[f32; 8],
        s: f32,
        etapa: Etapa,
        cual: usize,
    ) -> ([f32; 8], u16) {
        match etapa {
            Etapa::E8(bola) => (self.grupo_en(t, s, bola), 0),
            Etapa::Dic(d) => {
                let tn = t.map(|v| v / s);
                let y: [f32; 8] =
                    std::array::from_fn(|p| (0..8).map(|l| self.g[p][l] * tn[l]).sum());
                let i = d.mejor(&y, &self.medios[cual]);
                (d.punto(i).map(|v| v * s), i as u16)
            }
        }
    }

    /// `t` por E8 con escala `s`, en esta métrica.
    pub fn grupo(&self, t: &[f32; 8], s: f32) -> [f32; 8] {
        self.grupo_en(t, s, BOLA)
    }

    /// Como [`Metrica::grupo`], con la bola que se pida.
    pub fn grupo_en(&self, t: &[f32; 8], s: f32, bola: f32) -> [f32; 8] {
        let tn = t.map(|v| v / s);
        let mut q = codigo_e8_en(&tn, bola);
        let mut norma: f32 = q.iter().map(|v| v * v).sum();
        for _ in 0..8 {
            let d: [f32; 8] = std::array::from_fn(|l| tn[l] - q[l]);
            let gd: [f32; 8] = std::array::from_fn(|p| (0..8).map(|l| self.g[p][l] * d[l]).sum());
            // `r·gd` de las 240 raíces a la vez, con las raíces por
            // coordenada: el mismo orden de sumas que raíz por raíz (da
            // exactamente lo mismo), pero vectorizado (DECISIONES §63).
            let rc = raices_por_coordenada();
            let mut rgd = [0f32; 240];
            for (v, r) in rgd.iter_mut().zip(&rc[0]) {
                *v = r * gd[0];
            }
            for (rl, gl) in rc.iter().zip(&gd).skip(1) {
                for (v, r) in rgd.iter_mut().zip(rl) {
                    *v += r * gl;
                }
            }
            let mut mejor = (-1e-6f32, usize::MAX);
            for (i, (r, rgr)) in raices().iter().zip(&self.rgr).enumerate() {
                let delta = rgr - 2.0 * rgd[i];
                if delta < mejor.0 {
                    let qr: f32 = (0..8).map(|l| q[l] * r[l]).sum();
                    if norma + 2.0 * qr + 2.0 <= bola {
                        mejor = (delta, i);
                    }
                }
            }
            if mejor.1 == usize::MAX {
                break;
            }
            let r = raices()[mejor.1];
            for l in 0..8 {
                q[l] += r[l];
            }
            norma = q.iter().map(|v| v * v).sum();
        }
        q.map(|v| v * s)
    }
}

/// `c` con `c · M_BB = acc_B`, el bloque diagonal de 8 que empieza en `j`.
/// `M_BB` es triangular inferior, así que `M_BBᵀ cᵀ = accᵀ` se resuelve de
/// la última coordenada a la primera.
fn compensacion(acc: &[f32], m: &[f32], k: usize, j: usize) -> [f32; 8] {
    let mut c = [0f32; 8];
    for l in (0..8).rev() {
        let mut v = acc[l];
        for (p, cp) in c.iter().enumerate().skip(l + 1) {
            v -= cp * m[(j + p) * k + j + l];
        }
        c[l] = v / m[(j + l) * k + j + l];
    }
    c
}

/// `Σ_filas e H eᵀ / Σ_filas w H wᵀ`: el error de la salida de la capa sobre
/// las entradas de la Hessiana, relativo. Con `m` (el factor),
/// `e H eᵀ = ‖e M‖²`, y `E · M` va por la sgemm.
pub fn error_en_salida(w: &[f32], q: &[f32], k: usize, m: &[f32]) -> f64 {
    error_contra(w, q, k, m, energia_en_salida(w, k, m))
}

/// `Σ_filas a H aᵀ = ‖A · M‖²`: la energía de la salida de `a` (`n × k`).
pub fn energia_en_salida(a: &[f32], k: usize, m: &[f32]) -> f64 {
    let n = a.len() / k;
    let mut y = vec![0f32; n * k];
    let am = Mat {
        datos: a,
        fila: k,
        col: 1,
    };
    let mm = Mat {
        datos: m,
        fila: k,
        col: 1,
    };
    sgemm((n, k, k), &am, &mm, &mut y, k);
    y.par_iter().map(|v| (*v as f64) * (*v as f64)).sum()
}

/// [`error_en_salida`] con la energía de `w` ya calculada: para medir varias
/// cuantizaciones de la misma matriz sin repetirla.
pub fn error_contra(w: &[f32], q: &[f32], k: usize, m: &[f32], energia_w: f64) -> f64 {
    let e: Vec<f32> = w.par_iter().zip(q.par_iter()).map(|(x, y)| x - y).collect();
    energia_en_salida(&e, k, m) / energia_w
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::daiss::Azar;

    fn gauss(a: &mut Azar) -> f32 {
        // Suma de 12 uniformes: suficiente para un test.
        (0..12)
            .map(|_| (a.siguiente() >> 40) as f32 / 16_777_216.0)
            .sum::<f32>()
            - 6.0
    }

    #[test]
    fn el_cholesky_reconstruye_la_matriz() {
        let k = 150; // más de dos paneles, y uno incompleto
        let mut a = Azar::con_semilla(3);
        let x: Vec<f64> = (0..k * 200).map(|_| gauss(&mut a) as f64).collect();
        let mut h = vec![0f64; k * k];
        for t in x.chunks(k) {
            for i in 0..k {
                for j in 0..k {
                    h[i * k + j] += t[i] * t[j];
                }
            }
        }
        let mut l = h.clone();
        cholesky(&mut l, k).unwrap();
        for i in 0..k {
            for j in 0..k {
                let v: f64 = (0..k).map(|p| l[i * k + p] * l[j * k + p]).sum();
                assert!(
                    (v - h[i * k + j]).abs() < 1e-8 * h[i * k + i].max(1.0),
                    "{i},{j}"
                );
            }
            assert!(l[i * k + i + 1..(i + 1) * k].iter().all(|v| *v == 0.0));
        }
    }

    #[test]
    fn el_giro_se_deshace() {
        let mut a = Azar::con_semilla(5);
        let w: Vec<f32> = (0..3 * 128).map(|_| gauss(&mut a)).collect();
        let s = signos(128);
        let mut g = w.clone();
        girar(&mut g, 128, &s);
        desgirar(&mut g, 128, &s);
        for (x, y) in w.iter().zip(&g) {
            assert!((x - y).abs() < 1e-5);
        }
        assert_eq!(bloque_para(896), 128);
        assert_eq!(bloque_para(4864), 256);
    }

    /// Con entradas correlacionadas —como las de verdad—, compensar con la
    /// Hessiana tiene que bajar el error de la salida respecto de redondear
    /// cada grupo por su cuenta, con los mismos bits.
    #[test]
    fn la_hessiana_baja_el_error_de_la_salida() {
        let (n, k, t) = (16, 128, 600);
        let mut a = Azar::con_semilla(11);
        // Entradas con pocas direcciones dominantes.
        let base: Vec<f32> = (0..8 * k).map(|_| gauss(&mut a)).collect();
        let mut x = vec![0f32; t * k];
        for fila in x.chunks_mut(k) {
            let c: Vec<f32> = (0..8).map(|_| gauss(&mut a)).collect();
            for (j, v) in fila.iter_mut().enumerate() {
                *v = (0..8).map(|p| c[p] * base[p * k + j]).sum::<f32>() + 0.1 * gauss(&mut a);
            }
        }
        let w: Vec<f32> = (0..n * k).map(|_| gauss(&mut a) * 0.02).collect();
        let mut h = Hessiana::nueva(k);
        h.sumar(&x);
        let m = h.factor(0.01).unwrap();

        let mut solo = w.clone();
        solo.chunks_mut(64).for_each(bloque_e8);
        let mut con = w.clone();
        e8_con_hessiana(&mut con, n, k, &m, 64, false, None);
        let mut metrica = w.clone();
        e8_con_hessiana(&mut metrica, n, k, &m, 64, true, None);

        let e_solo = error_en_salida(&w, &solo, k, &m);
        let e_con = error_en_salida(&w, &con, k, &m);
        let e_metrica = error_en_salida(&w, &metrica, k, &m);
        assert!(e_con < 0.7 * e_solo, "con {e_con} contra {e_solo}");
        assert!(
            e_metrica < e_con,
            "en la métrica {e_metrica} contra {e_con}"
        );
    }

    #[test]
    fn la_raiz_mas_cercana_es_la_de_la_busqueda() {
        let mut a = Azar::con_semilla(5);
        for _ in 0..2000 {
            let x: [f32; 8] = std::array::from_fn(|_| gauss(&mut a) * 0.7);
            let d = |r: &[f32; 8]| dist2(&x, r);
            let mejor = raices().iter().map(d).fold(d(&[0.0; 8]), f32::min);
            let r = raiz_mas_cercana(&x);
            assert!(norma2(&r) <= BOLA_RAICES);
            assert!(
                (d(&r) - mejor).abs() < 1e-5,
                "{x:?}: {} contra {mejor}",
                d(&r)
            );
        }
    }

    #[test]
    fn el_residuo_baja_el_error() {
        let (n, k, t) = (16, 128, 400);
        let mut a = Azar::con_semilla(13);
        let x: Vec<f32> = (0..t * k).map(|_| gauss(&mut a)).collect();
        let w: Vec<f32> = (0..n * k).map(|_| gauss(&mut a) * 0.02).collect();
        let mut h = Hessiana::nueva(k);
        h.sumar(&x);
        let m = h.factor(0.01).unwrap();
        let error = |residuo| {
            let mut q = w.clone();
            e8_con_hessiana(&mut q, n, k, &m, 64, true, residuo);
            error_en_salida(&w, &q, k, &m)
        };
        let (uno, tres, cuatro) = (error(None), error(Some(BOLA_RAICES)), error(Some(BOLA)));
        assert!(tres < 0.6 * uno, "3 bits {tres} contra 2 bits {uno}");
        assert!(cuatro < 0.6 * tres, "4 bits {cuatro} contra 3 bits {tres}");
    }

    /// Con diccionarios: la segunda etapa baja el error, y buscar en la
    /// métrica de la Hessiana lo baja más que en la euclídea.
    #[test]
    fn los_diccionarios_van_con_la_hessiana() {
        let (n, k, t) = (16, 128, 400);
        let mut a = Azar::con_semilla(17);
        let x: Vec<f32> = (0..t * k).map(|_| gauss(&mut a)).collect();
        let w: Vec<f32> = (0..n * k).map(|_| gauss(&mut a) * 0.02).collect();
        let mut h = Hessiana::nueva(k);
        h.sumar(&x);
        let m = h.factor(0.01).unwrap();
        let muestras = crate::codebook::gaussianas(20_000, 1);
        let d = crate::codebook::lloyd(&muestras, &crate::codebook::gaussianas(256, 2), 6);
        let error = |metrica, etapas: &[Etapa]| {
            let mut q = w.clone();
            cuantizar_con_hessiana(&mut q, n, k, &m, 64, metrica, etapas);
            error_en_salida(&w, &q, k, &m)
        };
        let una = error(false, &[Etapa::Dic(&d)]);
        let dos = error(false, &[Etapa::Dic(&d), Etapa::Dic(&d)]);
        let dos_m = error(true, &[Etapa::Dic(&d), Etapa::Dic(&d)]);
        assert!(dos < 0.6 * una, "dos etapas {dos} contra una {una}");
        assert!(dos_m < dos, "en la métrica {dos_m} contra {dos}");
    }

    #[test]
    fn las_raices_son_las_240_de_norma_2() {
        let r = raices();
        assert_eq!(r.len(), 240);
        for v in r {
            assert_eq!(v.iter().map(|x| x * x).sum::<f32>(), 2.0);
            // Cada raíz es un punto de E8: sumarla a uno lo deja en la red.
            assert_eq!(e8(v), *v);
        }
    }
}
