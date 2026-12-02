//! Diccionarios de 8 dimensiones dados como lista de puntos, para cuantizar
//! grupos de 8 pesos con un índice por grupo (DECISIONES §59 y §60).
//!
//! La §59 midió que el kernel de E8 lo frena la caché: el diccionario de
//! 56.881 puntos (455 KB) no entra en L2. Con 4.096 puntos (12 bits, 32 KB
//! en i8) entra en L1, y dos etapas de 12 bits —24 bits por grupo, 3,125 por
//! peso con las dos escalas— leen casi a la velocidad de Q4_K. Lo que queda
//! es qué 4.096 puntos poner: 4.096 no es una cantidad que salga de las capas
//! de E8 (1 + 240 + 2.160 = 2.401, y la siguiente tiene 6.720), así que acá
//! se pueden armar a mano o **aprender** con Lloyd (k-medias) sobre millones
//! de grupos.
//!
//! La búsqueda es exhaustiva y exacta: `‖x − c‖² = ‖x‖² − 2·x·c + ‖c‖²`, gana
//! el de mayor `x·c − ‖c‖²/2`, con los puntos guardados por coordenada para
//! que el producto vaya en vectores. En la métrica de la Hessiana es la misma
//! cuenta con `G·x` en lugar de `x` y `c·G·c / 2` en lugar de `‖c‖²/2`.

use rayon::prelude::*;

use crate::daiss::Azar;
use crate::quant::{f16_a_f32, f32_a_f16};

/// Cómo [`Diccionario::escala_con`] busca la escala de un bloque: desde qué
/// múltiplos de la escala típica y cuántas búsquedas desde cada uno. Las
/// búsquedas por grupo son `factores.len() · pasos`, y son casi toda la CPU
/// de cuantizar con diccionarios (DECISIONES §63).
#[derive(Debug, Clone, Copy)]
pub struct Busqueda {
    pub factores: &'static [f32],
    pub pasos: usize,
}

/// La de [`Diccionario::escala`]: desde la escala típica, hasta 4 búsquedas
/// (corta antes si la escala no cambia). Contra las 15 de antes, en dos etapas
/// sobre cinco matrices del 0,5B el error de los pesos sube un 0,35%
/// (0,02850 contra 0,02840 en `blk.20.ffn_up`) con un cuarto de la CPU.
pub const BUSQUEDA: Busqueda = Busqueda {
    factores: &[1.0],
    pasos: 4,
};

/// Un diccionario de puntos de 8 dimensiones.
#[derive(Clone)]
pub struct Diccionario {
    /// Los puntos, por coordenada: `c[l·np + p]` es la coordenada `l` del
    /// punto `p`, con `np` la cantidad rellenada a múltiplo de 64 como pide
    /// [`crate::kernels::codebook`]; los de relleno son el origen.
    c: Vec<f32>,
    /// `‖p‖² / 2` de cada punto; `+∞` en los de relleno, que así nunca ganan.
    medio: Vec<f32>,
    /// Cuántos puntos hay de verdad.
    n: usize,
    /// La escala con la que el diccionario cuantiza mejor una gaussiana de
    /// varianza 1: el punto de partida de la escala de cada bloque.
    pub factor: f32,
}

impl Diccionario {
    pub fn de_puntos(puntos: &[[f32; 8]]) -> Self {
        assert!(!puntos.is_empty());
        let n = puntos.len();
        let np = n.next_multiple_of(64);
        let mut c = vec![0f32; 8 * np];
        for (p, x) in puntos.iter().enumerate() {
            for l in 0..8 {
                c[l * np + p] = x[l];
            }
        }
        let mut medio: Vec<f32> = puntos
            .iter()
            .map(|p| p.iter().map(|v| v * v).sum::<f32>() / 2.0)
            .collect();
        medio.resize(np, f32::INFINITY);
        let mut d = Self {
            c,
            medio,
            n,
            factor: 1.0,
        };
        d.factor = d.ajustar_factor();
        d
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn punto(&self, i: usize) -> [f32; 8] {
        let np = self.medio.len();
        std::array::from_fn(|l| self.c[l * np + i])
    }

    /// Los puntos por coordenada y sus `medio`, rellenados, como los toma
    /// [`crate::kernels::codebook::mejores`].
    pub fn por_coordenada(&self) -> (&[f32], &[f32]) {
        (&self.c, &self.medio)
    }

    pub fn puntos(&self) -> Vec<[f32; 8]> {
        (0..self.len()).map(|i| self.punto(i)).collect()
    }

    /// El índice del punto de mayor `y·c − medio[c]`: el más cercano a `x`
    /// con `y = x` y `medio` los de [`Diccionario`]; en otra métrica, con los
    /// que da [`Diccionario::medios_en`] (rellenados como los de acá).
    pub fn mejor(&self, y: &[f32; 8], medio: &[f32]) -> usize {
        let mut i = [0u32];
        crate::kernels::codebook::mejores(&self.c, medio, std::slice::from_ref(y), &mut i);
        i[0] as usize
    }

    /// [`Diccionario::mejor`] de varias consultas de una vez.
    pub fn mejores(&self, y: &[[f32; 8]], medio: &[f32], salida: &mut [u32]) {
        crate::kernels::codebook::mejores(&self.c, medio, y, salida)
    }

    /// La búsqueda de antes de la §63, en Rust portable, de a 64 puntos con
    /// `max` y `position` por tesela. Queda para medir contra ella
    /// (`examples/measure_codebook_kernel.rs`).
    #[doc(hidden)]
    pub fn mejor_antes(&self, y: &[f32; 8]) -> usize {
        const T: usize = 64;
        let (n, np) = (self.n, self.medio.len());
        let mut mejor = (f32::NEG_INFINITY, 0usize);
        let mut s = [0f32; T];
        for base in (0..n).step_by(T) {
            let m = T.min(n - base);
            let s = &mut s[..m];
            for (v, h) in s.iter_mut().zip(&self.medio[base..base + m]) {
                *v = -h;
            }
            for (l, yl) in y.iter().enumerate() {
                let cl = &self.c[l * np + base..l * np + base + m];
                for (v, cv) in s.iter_mut().zip(cl) {
                    *v += yl * cv;
                }
            }
            let tope = s.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
            if tope > mejor.0 {
                let i = s.iter().position(|v| *v == tope).unwrap_or(0);
                mejor = (tope, base + i);
            }
        }
        mejor.1
    }

    /// El índice del punto más cercano a `x`.
    pub fn indice(&self, x: &[f32; 8]) -> usize {
        self.mejor(x, &self.medio)
    }

    /// El punto más cercano a `x`.
    pub fn cercano(&self, x: &[f32; 8]) -> [f32; 8] {
        self.punto(self.indice(x))
    }

    /// `c·G·c / 2` de cada punto, para buscar en la métrica `G` (simétrica)
    /// con [`Diccionario::mejor`] e `y = G·x`.
    pub fn medios_en(&self, g: &[[f32; 8]; 8]) -> Vec<f32> {
        (0..self.medio.len())
            .map(|i| {
                if i >= self.n {
                    return f32::INFINITY;
                }
                let p = self.punto(i);
                let mut v = 0f32;
                for a in 0..8 {
                    for b in 0..8 {
                        v += p[a] * g[a][b] * p[b];
                    }
                }
                v / 2.0
            })
            .collect()
    }

    /// La escala global que mejor cuantiza gaussianas de varianza 1, por
    /// cuadrados mínimos alternados (con las asignaciones fijas, la mejor
    /// escala es `Σ x·q / Σ q·q`).
    fn ajustar_factor(&self) -> f32 {
        let muestras = gaussianas(1 << 14, 0xFAC7);
        let rms = (self.medio[..self.n].iter().sum::<f32>() * 2.0 / (8 * self.n) as f32).sqrt();
        let mut s = if rms > 0.0 { 1.0 / rms } else { 1.0 };
        for _ in 0..12 {
            let (xq, qq) = muestras
                .par_iter()
                .map(|x| {
                    let q = self.cercano(&x.map(|v| v / s));
                    let xq: f32 = x.iter().zip(&q).map(|(a, b)| a * b).sum();
                    let qq: f32 = q.iter().map(|v| v * v).sum();
                    (xq as f64, qq as f64)
                })
                .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
            if qq == 0.0 {
                break;
            }
            s = (xq / qq) as f32;
        }
        s
    }

    /// La escala de un bloque (grupos de 8 seguidos), con [`BUSQUEDA`].
    pub fn escala(&self, x: &[f32]) -> f32 {
        self.escala_con(x, &BUSQUEDA)
    }

    /// La escala de un bloque: desde `RMS · factor · f` para cada `f` de
    /// `b.factores`, `b.pasos` búsquedas. Cada búsqueda cuantiza todos los
    /// grupos del bloque de una vez con la escala ya redondeada a f16 (como
    /// quedaría guardada) y da dos cosas con las mismas asignaciones: el
    /// error de esa escala y la siguiente por cuadrados mínimos,
    /// `Σ x·q / Σ q·q`. Gana la de menor error de todas las probadas.
    pub fn escala_con(&self, x: &[f32], b: &Busqueda) -> f32 {
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        if rms == 0.0 {
            return 0.0;
        }
        let (grupos, _) = x.as_chunks::<8>();
        let mut y = vec![[0f32; 8]; grupos.len()];
        let mut idx = vec![0u32; grupos.len()];
        let mut mejor = (f64::INFINITY, 0f32);
        for f in b.factores {
            let mut s = f16_a_f32(f32_a_f16(rms * self.factor * f));
            for _ in 0..b.pasos {
                if s.is_nan() || s <= 0.0 {
                    break;
                }
                for (yg, g) in y.iter_mut().zip(grupos) {
                    *yg = g.map(|v| v / s);
                }
                self.mejores(&y, &self.medio, &mut idx);
                let (mut e, mut xq, mut qq) = (0f64, 0f64, 0f64);
                for (g, &i) in grupos.iter().zip(&idx) {
                    let q = self.punto(i as usize);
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

    /// La escala como se buscaba antes de la §63: dos vueltas de cuadrados
    /// mínimos sin redondear y el error al final, 15 búsquedas por grupo.
    /// Queda para medir contra ella.
    #[doc(hidden)]
    pub fn escala_antes(&self, x: &[f32]) -> f32 {
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        if rms == 0.0 {
            return 0.0;
        }
        let (grupos, _) = x.as_chunks::<8>();
        let error = |s: f32| -> f64 {
            grupos
                .iter()
                .map(|g| {
                    let q = self.cercano(&g.map(|v| v / s));
                    g.iter()
                        .zip(&q)
                        .map(|(a, b)| ((a - b * s) as f64).powi(2))
                        .sum::<f64>()
                })
                .sum()
        };
        let mut mejor = (f64::INFINITY, 0f32);
        for f in [0.7f32, 0.85, 1.0, 1.2, 1.45] {
            let mut s = rms * self.factor * f;
            for _ in 0..2 {
                let (mut xq, mut qq) = (0f64, 0f64);
                for g in grupos {
                    let q = self.cercano(&g.map(|v| v / s));
                    xq += g.iter().zip(&q).map(|(a, b)| (a * b) as f64).sum::<f64>();
                    qq += q.iter().map(|v| (v * v) as f64).sum::<f64>();
                }
                if qq == 0.0 {
                    break;
                }
                s = (xq / qq) as f32;
            }
            let s = f16_a_f32(f32_a_f16(s));
            if s > 0.0 {
                let e = error(s);
                if e < mejor.0 {
                    mejor = (e, s);
                }
            }
        }
        mejor.1
    }

    /// `x` con escala `s`: lo que guardaría y devolvería el modelo.
    pub fn grupo(&self, x: &[f32; 8], s: f32) -> [f32; 8] {
        self.cercano(&x.map(|v| v / s)).map(|q| q * s)
    }

    /// Los puntos llevados a una grilla de i8 (lo que leería el kernel): la
    /// coordenada más grande va a ±127. Devuelve el diccionario redondeado.
    pub fn en_i8(&self) -> Self {
        let tope = self.c.iter().fold(0f32, |a, b| a.max(b.abs()));
        if tope == 0.0 {
            return self.clone();
        }
        let paso = tope / 127.0;
        let puntos: Vec<[f32; 8]> = self
            .puntos()
            .iter()
            .map(|p| p.map(|v| (v / paso).round().clamp(-127.0, 127.0) * paso))
            .collect();
        Self::de_puntos(&puntos)
    }
}

/// `n` grupos de 8 gaussianas de varianza 1.
pub fn gaussianas(n: usize, semilla: u64) -> Vec<[f32; 8]> {
    let mut a = Azar::con_semilla(semilla);
    (0..n)
        .map(|_| {
            let mut g = [0f32; 8];
            for par in g.chunks_mut(2) {
                let (x, y) = a.normales(1.0);
                par[0] = x;
                par[1] = y;
            }
            g
        })
        .collect()
}

/// El error medio por coordenada de cuantizar `muestras` con `d`, sin escala.
pub fn error_medio(d: &Diccionario, muestras: &[[f32; 8]]) -> f64 {
    let e: f64 = muestras
        .par_iter()
        .map(|x| {
            let q = d.cercano(x);
            x.iter()
                .zip(&q)
                .map(|(a, b)| ((a - b) as f64).powi(2))
                .sum::<f64>()
        })
        .sum();
    e / (8 * muestras.len()) as f64
}

/// Lloyd (k-medias) desde `inicial`: cada vuelta asigna cada muestra a su
/// punto más cercano y mueve cada punto al promedio de las suyas. Un punto
/// que se queda sin muestras salta a la muestra peor cuantizada de esa vuelta.
pub fn lloyd(muestras: &[[f32; 8]], inicial: &[[f32; 8]], vueltas: usize) -> Diccionario {
    lloyd_con_peso(muestras, inicial, vueltas, 0.0)
}

/// [`lloyd`] con cada muestra pesando `‖x‖^potencia` en el promedio de su
/// punto (con 0, todas igual). Con potencia positiva los puntos de afuera se
/// acercan a las muestras grandes —las colas—, que son pocas y en el
/// promedio común casi no cuentan (DECISIONES §64).
pub fn lloyd_con_peso(
    muestras: &[[f32; 8]],
    inicial: &[[f32; 8]],
    vueltas: usize,
    potencia: f32,
) -> Diccionario {
    let mut d = Diccionario::de_puntos(inicial);
    let n = d.len();
    let mut idx = Vec::new();
    for _ in 0..vueltas {
        asignar(&d, muestras, &mut idx);
        let puntos = promedios(&d, muestras, &idx, potencia, |x, _| *x);
        d = Diccionario::de_puntos(&puntos[..n]);
    }
    d
}

/// El índice del punto más cercano de cada muestra, por tandas.
fn asignar(d: &Diccionario, muestras: &[[f32; 8]], idx: &mut Vec<u32>) {
    idx.resize(muestras.len(), 0);
    muestras
        .par_chunks(4096)
        .zip(idx.par_chunks_mut(4096))
        .for_each(|(m, i)| d.mejores(m, &d.medio, i));
}

/// El paso de Lloyd: cada punto de `d` al promedio, pesado con
/// `‖x‖^potencia`, de `objetivo(x, i)` sobre las muestras `x` asignadas a él
/// (la muestra `i`). Un punto que se queda sin muestras salta a la peor
/// cuantizada de todas.
fn promedios(
    d: &Diccionario,
    muestras: &[[f32; 8]],
    idx: &[u32],
    potencia: f32,
    objetivo: impl Fn(&[f32; 8], usize) -> [f32; 8] + Sync,
) -> Vec<[f32; 8]> {
    let n = d.len();
    type Parcial = (Vec<[f64; 8]>, Vec<f64>, (f32, [f32; 8]));
    let (sumas, pesos, peor): Parcial = muestras
        .par_chunks(4096)
        .enumerate()
        .map(|(t, tanda)| {
            let mut sumas = vec![[0f64; 8]; n];
            let mut pesos = vec![0f64; n];
            let mut peor = (0f32, [0f32; 8]);
            for (k, x) in tanda.iter().enumerate() {
                let m = t * 4096 + k;
                let i = idx[m] as usize;
                let y = objetivo(x, m);
                let p = d.punto(i);
                let e: f32 = y.iter().zip(&p).map(|(a, b)| (a - b) * (a - b)).sum();
                if e > peor.0 {
                    peor = (e, y);
                }
                let w = if potencia == 0.0 {
                    1.0
                } else {
                    (x.iter().map(|v| (v * v) as f64).sum::<f64>()).powf(potencia as f64 / 2.0)
                };
                for l in 0..8 {
                    sumas[i][l] += w * y[l] as f64;
                }
                pesos[i] += w;
            }
            (sumas, pesos, peor)
        })
        .reduce(
            || (vec![[0f64; 8]; n], vec![0f64; n], (0f32, [0f32; 8])),
            |mut a, b| {
                for (s, t) in a.0.iter_mut().zip(&b.0) {
                    for l in 0..8 {
                        s[l] += t[l];
                    }
                }
                for (c, t) in a.1.iter_mut().zip(&b.1) {
                    *c += t;
                }
                if b.2 .0 > a.2 .0 {
                    a.2 = b.2;
                }
                a
            },
        );
    let mut vacio = Some(peor.1);
    (0..n)
        .map(|i| {
            if pesos[i] == 0.0 {
                vacio.take().unwrap_or_else(|| d.punto(i))
            } else {
                sumas[i].map(|v| (v / pesos[i]) as f32)
            }
        })
        .collect()
}

/// Entrena las dos etapas juntas: `x ≈ s₁·a[i] + s₂·b[j]` con las escalas
/// fijas (`s₁` el factor de `a`, `s₂` el de `b` por el RMS del residuo), y
/// en cada vuelta mueve `a` al promedio de `(x − s₂·b[j]) / s₁` y después `b`
/// al de `(x − s₁·a[i]) / s₂`, reasignando antes de cada paso como se
/// cuantiza (primero `i`, después `j` sobre lo que deja). Lloyd por separado
/// entrena `a` sin saber que viene una segunda etapa (DECISIONES §64).
pub fn par_conjunto(
    muestras: &[[f32; 8]],
    a: &Diccionario,
    b: &Diccionario,
    vueltas: usize,
    potencia: f32,
) -> (Diccionario, Diccionario) {
    let (mut a, mut b) = (a.clone(), b.clone());
    let s1 = a.factor;
    let r0 = residuos_sin_normalizar(&a, muestras, s1);
    let s2 = b.factor * rms(&r0);
    let (mut i, mut j) = (Vec::new(), Vec::new());
    let segunda = |a: &Diccionario, i: &[u32]| -> Vec<[f32; 8]> {
        muestras
            .par_iter()
            .zip(i)
            .map(|(x, &k)| {
                let p = a.punto(k as usize);
                std::array::from_fn(|l| (x[l] - s1 * p[l]) / s2)
            })
            .collect()
    };
    for _ in 0..vueltas {
        // La primera etapa, con la segunda fija.
        let escalada: Vec<[f32; 8]> = muestras.par_iter().map(|x| x.map(|v| v / s1)).collect();
        asignar(&a, &escalada, &mut i);
        asignar(&b, &segunda(&a, &i), &mut j);
        let pa = promedios(&a, muestras, &i, potencia, |x, m| {
            let q = b.punto(j[m] as usize);
            std::array::from_fn(|l| (x[l] - s2 * q[l]) / s1)
        });
        a = Diccionario::de_puntos(&pa);
        // La segunda, con la primera nueva.
        asignar(&a, &escalada, &mut i);
        let res = segunda(&a, &i);
        asignar(&b, &res, &mut j);
        let pb = promedios(&b, muestras, &j, potencia, |_, m| res[m]);
        b = Diccionario::de_puntos(&pb);
    }
    (a, b)
}

fn rms(r: &[[f32; 8]]) -> f32 {
    (r.iter().flatten().map(|v| (v * v) as f64).sum::<f64>() / (8 * r.len().max(1)) as f64).sqrt()
        as f32
}

fn residuos_sin_normalizar(d: &Diccionario, muestras: &[[f32; 8]], s: f32) -> Vec<[f32; 8]> {
    muestras
        .par_iter()
        .map(|x| {
            let q = d.grupo(x, s);
            std::array::from_fn(|l| x[l] - q[l])
        })
        .collect()
}

/// Lo que deja `d` de cada muestra con su escala global, llevado a varianza
/// 1: con qué se entrena el diccionario de una segunda etapa.
pub fn residuos(d: &Diccionario, muestras: &[[f32; 8]]) -> Vec<[f32; 8]> {
    let r = residuos_sin_normalizar(d, muestras, d.factor);
    let rms = rms(&r);
    r.iter().map(|x| x.map(|v| v / rms)).collect()
}

/// Los dos diccionarios de 4.096 puntos de la §60, ya en la grilla de i8: el
/// primero, Lloyd sobre un millón de grupos gaussianos desde los 4.096 puntos
/// de `E8 + ¼` más cercanos al origen; el segundo, Lloyd sobre lo que deja el
/// primero, desde el primero. Siempre salen iguales (semillas fijas); se
/// entrenan una vez por proceso, en cerca de un minuto.
pub fn par_12() -> &'static (Diccionario, Diccionario) {
    static PAR: std::sync::OnceLock<(Diccionario, Diccionario)> = std::sync::OnceLock::new();
    PAR.get_or_init(|| par_desde(&gaussianas(1 << 20, 0x1EA2)))
}

/// Un par como el de [`par_12`], entrenado sobre `muestras`.
pub fn par_desde(muestras: &[[f32; 8]]) -> (Diccionario, Diccionario) {
    let (a, b) = par_sin_redondear(muestras, 0.0);
    (a.en_i8(), b.en_i8())
}

/// Los dos de [`par_desde`] antes de llevarlos a i8, con
/// [`lloyd_con_peso`] de potencia `potencia`.
pub fn par_sin_redondear(muestras: &[[f32; 8]], potencia: f32) -> (Diccionario, Diccionario) {
    let primero = lloyd_con_peso(muestras, &e8_corrida(4096, [0.25; 8]), 25, potencia);
    let segundo = lloyd_con_peso(
        &residuos(&primero, muestras),
        &primero.puntos(),
        25,
        potencia,
    );
    (primero, segundo)
}

/// Grupos de 8 pesos reales para aprender diccionarios: filas repartidas de
/// todas las matrices de las capas del modelo en `ruta` (menos las capas de
/// `salvo`), giradas como las cuantiza `lattice` y divididas por el RMS de su
/// bloque, que es lo que ve el diccionario después de la escala. Unos `n`
/// grupos en total.
pub fn muestras_reales(
    ruta: &std::path::Path,
    n: usize,
    salvo: &[usize],
) -> Result<Vec<[f32; 8]>, String> {
    use crate::gguf::{Gguf, Pesos};
    let g = Gguf::abrir(ruta)?;
    let mapa = Pesos::abrir(&g, ruta)?;
    let capa = |nombre: &str| -> Option<usize> {
        nombre.strip_prefix("blk.")?.split('.').next()?.parse().ok()
    };
    let matrices: Vec<_> = g
        .tensores
        .iter()
        .filter(|t| t.dims.len() == 2 && capa(&t.nombre).is_some_and(|c| !salvo.contains(&c)))
        .collect();
    if matrices.is_empty() {
        return Err("el modelo no tiene matrices de capas".into());
    }
    let por_matriz = n.div_ceil(matrices.len());
    let mut salida = Vec::with_capacity(n);
    for info in matrices {
        let (k, filas) = (info.dims[0] as usize, info.dims[1] as usize);
        let mut w = vec![0f32; info.elementos()];
        crate::quant::descuantizar(info.tipo, mapa.de(info)?, &mut w)?;
        let quiero = (por_matriz * 8).div_ceil(k).clamp(1, filas);
        let paso = filas / quiero;
        let mut elegidas: Vec<f32> = (0..quiero)
            .flat_map(|i| w[i * paso * k..(i * paso + 1) * k].to_vec())
            .collect();
        let b = crate::lattice::bloque_para(k);
        crate::lattice::girar(&mut elegidas, b, &crate::lattice::signos(b));
        for bloque in elegidas.chunks(b) {
            let rms = (bloque.iter().map(|v| v * v).sum::<f32>() / b as f32).sqrt();
            if rms == 0.0 {
                continue;
            }
            let (grupos, _) = bloque.as_chunks::<8>();
            salida.extend(grupos.iter().map(|g| g.map(|v| v / rms)));
        }
    }
    Ok(salida)
}

/// Los `n` puntos de `E8 + corrimiento` más cercanos al origen. Con el
/// corrimiento en cero son las capas de E8 enteras hasta llenar, cortadas en
/// el orden de la enumeración; con uno genérico no hay empates.
pub fn e8_corrida(n: usize, corrimiento: [f32; 8]) -> Vec<[f32; 8]> {
    let mut puntos: Vec<[f32; 8]> = Vec::new();
    // D8 con coordenadas en −3..3 y D8 + ½ con −3,5..3,5: de sobra para los
    // primeros 26.641 (norma² ≤ 8).
    for mitad in [0.0f32, 0.5] {
        let rango: i32 = if mitad == 0.0 { 3 } else { 4 };
        let lado = (2 * rango + 1) as usize;
        let total = lado.pow(8);
        for codigo in 0..total {
            let mut c = codigo;
            let mut p = [0f32; 8];
            let mut suma = 0i32;
            for v in p.iter_mut() {
                let e = (c % lado) as i32 - rango;
                c /= lado;
                suma += e;
                *v = e as f32 + mitad;
            }
            if mitad > 0.0 && p.iter().any(|v| v.abs() > 3.5) {
                continue;
            }
            // En D8 la suma es par; en D8 + ½, la suma de los enteros de
            // abajo (e = v − ½) también.
            if suma.rem_euclid(2) != 0 {
                continue;
            }
            if p.iter().map(|v| v * v).sum::<f32>() <= 8.0 {
                puntos.push(p);
            }
        }
    }
    let d = |p: &[f32; 8]| -> f32 {
        p.iter()
            .zip(&corrimiento)
            .map(|(a, b)| (a + b) * (a + b))
            .sum()
    };
    puntos.sort_by(|a, b| d(a).total_cmp(&d(b)));
    puntos.truncate(n);
    puntos
        .iter()
        .map(|p| std::array::from_fn(|l| p[l] + corrimiento[l]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn la_busqueda_da_el_mas_cercano() {
        let puntos = gaussianas(300, 1);
        let d = Diccionario::de_puntos(&puntos);
        for x in gaussianas(500, 2) {
            let dist =
                |p: &[f32; 8]| -> f32 { x.iter().zip(p).map(|(a, b)| (a - b) * (a - b)).sum() };
            let minimo = puntos.iter().map(dist).fold(f32::INFINITY, f32::min);
            assert!((dist(&d.cercano(&x)) - minimo).abs() < 1e-4);
        }
    }

    #[test]
    fn la_busqueda_en_la_metrica_da_el_de_menor_costo() {
        let puntos = gaussianas(200, 3);
        let d = Diccionario::de_puntos(&puntos);
        // G = A·Aᵀ, simétrica y definida positiva.
        let a = gaussianas(8, 4);
        let g: [[f32; 8]; 8] = std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..8).map(|l| a[i][l] * a[j][l]).sum())
        });
        let medios = d.medios_en(&g);
        for x in gaussianas(300, 5) {
            let costo = |p: &[f32; 8]| -> f32 {
                let e: [f32; 8] = std::array::from_fn(|l| x[l] - p[l]);
                (0..8)
                    .map(|i| e[i] * (0..8).map(|j| g[i][j] * e[j]).sum::<f32>())
                    .sum()
            };
            let gx: [f32; 8] = std::array::from_fn(|i| (0..8).map(|j| g[i][j] * x[j]).sum());
            let elegido = costo(&d.punto(d.mejor(&gx, &medios)));
            let minimo = puntos.iter().map(costo).fold(f32::INFINITY, f32::min);
            assert!(
                (elegido - minimo).abs() < 1e-3 * minimo.max(1.0),
                "{elegido} contra {minimo}"
            );
        }
    }

    #[test]
    fn lloyd_baja_el_error() {
        let muestras = gaussianas(20_000, 6);
        let inicial = &gaussianas(64, 7);
        let antes = error_medio(&Diccionario::de_puntos(inicial), &muestras);
        let despues = error_medio(&lloyd(&muestras, inicial, 8), &muestras);
        assert!(despues < 0.9 * antes, "{despues} contra {antes}");
    }

    /// El error de dos etapas con las escalas fijas de [`par_conjunto`].
    fn error_dos(a: &Diccionario, b: &Diccionario, muestras: &[[f32; 8]], s1: f32, s2: f32) -> f64 {
        muestras
            .iter()
            .map(|x| {
                let q1 = a.grupo(x, s1);
                let r: [f32; 8] = std::array::from_fn(|l| x[l] - q1[l]);
                let q2 = b.grupo(&r, s2);
                (0..8).map(|l| ((r[l] - q2[l]) as f64).powi(2)).sum::<f64>()
            })
            .sum()
    }

    #[test]
    fn entrenar_juntas_baja_el_error_de_las_dos_etapas() {
        let muestras = gaussianas(20_000, 8);
        let a = lloyd(&muestras, &gaussianas(64, 9), 6);
        let b = lloyd(&residuos(&a, &muestras), &gaussianas(64, 10), 6);
        let s1 = a.factor;
        let s2 = b.factor * rms(&residuos_sin_normalizar(&a, &muestras, s1));
        let antes = error_dos(&a, &b, &muestras, s1, s2);
        let (ja, jb) = par_conjunto(&muestras, &a, &b, 4, 0.0);
        let despues = error_dos(&ja, &jb, &muestras, s1, s2);
        assert!(despues < antes, "{despues} contra {antes}");
    }

    #[test]
    fn pesar_con_cero_es_lloyd() {
        let muestras = gaussianas(5_000, 11);
        let inicial = gaussianas(64, 12);
        let a = lloyd(&muestras, &inicial, 3).puntos();
        let b = lloyd_con_peso(&muestras, &inicial, 3, 0.0).puntos();
        assert_eq!(a, b);
        let c = lloyd_con_peso(&muestras, &inicial, 3, 2.0).puntos();
        assert_ne!(a, c);
    }

    #[test]
    fn e8_sin_corrimiento_son_las_capas() {
        let p = e8_corrida(2401, [0.0; 8]);
        assert_eq!(p.len(), 2401);
        assert!(p
            .iter()
            .all(|v| v.iter().map(|x| x * x).sum::<f32>() <= 4.0 + 1e-6));
        // Cada punto está en E8.
        for v in p.iter().take(300) {
            assert_eq!(crate::lattice::e8(v), *v);
        }
    }
}
