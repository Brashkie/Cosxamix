//! Elegir el siguiente token a partir de los logits, sin candle.
//!
//! Reproduce la **semántica** del `LogitsProcessor` de candle que usa el
//! motor actual —temperatura, y núcleo de probabilidad acumulada (top-p)—
//! para que los dos motores sean comparables. No reproduce su generador de
//! números: candle usa `StdRng` del crate `rand` y acá va el `Azar` propio,
//! así que con temperatura las secuencias **no** coinciden token a token. Con
//! temperatura cero las dos eligen el máximo y sí coinciden, que es lo que
//! comprueba `compare_forward`.
//!
//! ## Por qué no se ordena el vocabulario entero
//!
//! El núcleo de top-p pide los tokens ordenados por probabilidad, y ordenar
//! 151.936 en cada paso son varios milisegundos contra los ~36 que cuesta el
//! paso entero de decode. Pero el núcleo casi siempre es chico: con la
//! temperatura de un bot la masa se concentra en unas decenas de tokens. Así
//! que primero se separan los `CANDIDATOS` más probables —selección parcial,
//! lineal— y solo esos se ordenan. Si esos no alcanzan la masa pedida, que
//! pasa con distribuciones muy planas, se cae al orden completo: el atajo
//! nunca cambia el resultado, solo lo apura.

use crate::daiss::Azar;

/// La regla del motor (DECISIONES §55): con la temperatura de un bot, min-p
/// 0,05 acierta 9,92 de 15 en la batería del 3B contra 9,42 de top-p 0,9,
/// con 12 semillas, y varía casi lo mismo.
pub const MIN_P_POR_DEFECTO: f32 = 0.05;

/// Cuántos candidatos se ordenan antes de recurrir al vocabulario entero.
const CANDIDATOS: usize = 1024;

/// Cómo se recorta la distribución antes de sortear (DECISIONES §55).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Regla {
    /// El núcleo de probabilidad acumulada, como candle: lo de siempre.
    TopP(f32),
    /// Quedan los tokens con probabilidad de al menos `m` veces la del más
    /// probable, medida sin temperatura.
    MinP(f32),
    /// Si la entropía de la distribución (en nats, sin temperatura) es menor
    /// que `umbral`, el máximo, sin azar; si no, min-p. El modelo seguro
    /// responde como en voraz; el que duda, varía.
    Entropia { umbral: f32, min_p: f32 },
    /// La temperatura proporcional a la entropía, `T · min(1, H / h0)`, con
    /// min-p: lo mismo sin el salto de la compuerta.
    EntropiaContinua { h0: f32, min_p: f32 },
}

/// Elige tokens con temperatura y una [`Regla`].
pub struct Muestreador {
    azar: Azar,
    temperatura: f32,
    top_p: f32,
    regla: Regla,
    /// Buffer de probabilidades, reusado entre pasos: el vocabulario son
    /// 151.936 valores y reservarlos en cada token sería churn sin motivo.
    probs: Vec<f32>,
    orden: Vec<u32>,
}

impl Muestreador {
    /// `temperatura <= 0` significa voraz: siempre el máximo, sin azar.
    pub fn nuevo(semilla: u64, temperatura: f32, top_p: f32) -> Self {
        Self {
            azar: Azar::con_semilla(semilla),
            temperatura,
            top_p: top_p.clamp(0.0, 1.0),
            regla: Regla::TopP(top_p.clamp(0.0, 1.0)),
            probs: Vec::new(),
            orden: Vec::new(),
        }
    }

    /// Con otra regla que top-p.
    pub fn con_regla(semilla: u64, temperatura: f32, regla: Regla) -> Self {
        let top_p = match regla {
            Regla::TopP(p) => p.clamp(0.0, 1.0),
            _ => 1.0,
        };
        Self {
            regla,
            ..Self::nuevo(semilla, temperatura, top_p)
        }
    }

    /// La regla que dice `COSXAMIX_MUESTREO`: `top-p` (o `top-p:0.95`),
    /// `min-p:0.1`, `entropia:1.0:0.1` (umbral y min-p) o
    /// `entropia-continua:2.0:0.1`. Sin poner, [`MIN_P_POR_DEFECTO`].
    pub fn regla_del_entorno(top_p: f32) -> Regla {
        match std::env::var("COSXAMIX_MUESTREO") {
            Ok(v) if !v.is_empty() => Self::regla_de(&v, top_p),
            _ => Regla::MinP(MIN_P_POR_DEFECTO),
        }
    }

    /// La regla escrita como en `COSXAMIX_MUESTREO`.
    pub fn regla_de(v: &str, top_p: f32) -> Regla {
        let partes: Vec<&str> = v.split(':').collect();
        let num = |i: usize, d: f32| partes.get(i).and_then(|x| x.parse().ok()).unwrap_or(d);
        match partes[0] {
            "top-p" => Regla::TopP(num(1, top_p)),
            "min-p" => Regla::MinP(num(1, 0.1)),
            "entropia" => Regla::Entropia {
                umbral: num(1, 1.0),
                min_p: num(2, 0.1),
            },
            "entropia-continua" => Regla::EntropiaContinua {
                h0: num(1, 2.0),
                min_p: num(2, 0.1),
            },
            _ => Regla::TopP(top_p),
        }
    }

    /// La distribución de la que se sortea, en `self.probs` (sin normalizar):
    /// los tokens posibles y su masa. `None` es el máximo, sin azar.
    fn distribucion(&mut self, logits: &[f32]) -> Option<(Vec<u32>, f32)> {
        if self.temperatura <= 0.0 {
            return None;
        }
        match self.regla {
            Regla::TopP(_) => Some(self.nucleo(logits)),
            Regla::MinP(m) => Some(self.min_p(logits, self.temperatura, m)),
            Regla::Entropia { umbral, min_p } => {
                if entropia(logits) < umbral {
                    None
                } else {
                    Some(self.min_p(logits, self.temperatura, min_p))
                }
            }
            Regla::EntropiaContinua { h0, min_p } => {
                let t = self.temperatura * (entropia(logits) / h0).min(1.0);
                if t < 0.05 {
                    None
                } else {
                    Some(self.min_p(logits, t, min_p))
                }
            }
        }
    }

    /// Los tokens con logit de al menos `max + ln m` —probabilidad `m` veces
    /// la del máximo—, con su peso a temperatura `t`. Una pasada lineal, sin
    /// ordenar ni softmax del vocabulario entero.
    fn min_p(&mut self, logits: &[f32], t: f32, m: f32) -> (Vec<u32>, f32) {
        let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let corte = max + m.max(1e-30).ln();
        self.probs.resize(logits.len(), 0.0);
        let inv = 1.0 / t;
        let mut quedan = Vec::new();
        let mut total = 0f32;
        for (i, l) in logits.iter().enumerate() {
            if *l >= corte {
                let p = ((l - max) * inv).exp();
                self.probs[i] = p;
                total += p;
                quedan.push(i as u32);
            }
        }
        (quedan, total)
    }

    pub fn voraz() -> Self {
        Self::nuevo(0, 0.0, 1.0)
    }

    /// Un número uniforme en [0, 1).
    fn uniforme(&mut self) -> f32 {
        // 24 bits, que es lo que cabe exacto en la mantisa de un f32.
        (self.azar.siguiente() >> 40) as f32 / 16_777_216.0
    }

    /// El siguiente token.
    pub fn elegir(&mut self, logits: &[f32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        if self.temperatura <= 0.0 {
            return argmax(logits);
        }

        // El uniforme se saca ANTES de tomar prestadas las probabilidades: el
        // generador muta y el buffer se presta, y los dos son de `self`.
        let u = self.uniforme();
        let Some((nucleo, total)) = self.distribucion(logits) else {
            return argmax(logits);
        };
        // Muestrear dentro del nucleo, renormalizado.
        muestrear_acumulando(&self.probs, nucleo.iter(), u * total)
    }

    /// El siguiente token cuando un borrador ya propuso uno (DECISIONES §52):
    /// devuelve el token y si es el propuesto.
    ///
    /// Es la regla de la especulativa con muestreo para un borrador que
    /// propone un token fijo: se acepta con su probabilidad `p` bajo la misma
    /// distribución que usa [`Self::elegir`] —temperatura y núcleo—, y si se
    /// rechaza, se muestrea del resto del núcleo renormalizado. Así el
    /// propuesto sale con probabilidad `p` y cualquier otro `x` con
    /// `(1 − p) · p(x) / (1 − p) = p(x)`: la distribución es la de `elegir`.
    /// Con temperatura cero, el máximo, y se acepta si coincide.
    pub fn elegir_con_borrador(&mut self, logits: &[f32], propuesto: u32) -> (u32, bool) {
        if logits.is_empty() || self.temperatura <= 0.0 {
            let t = argmax(logits);
            return (t, t == propuesto);
        }
        let u = self.uniforme();
        let v = self.uniforme();
        let Some((nucleo, total)) = self.distribucion(logits) else {
            let t = argmax(logits);
            return (t, t == propuesto);
        };
        let p = if nucleo.contains(&propuesto) {
            self.probs[propuesto as usize] / total
        } else {
            0.0
        };
        if u < p {
            return (propuesto, true);
        }
        let resto: Vec<u32> = nucleo.into_iter().filter(|t| *t != propuesto).collect();
        let masa: f32 = resto.iter().map(|t| self.probs[*t as usize]).sum();
        if resto.is_empty() {
            return (propuesto, true);
        }
        (
            muestrear_acumulando(&self.probs, resto.iter(), v * masa),
            false,
        )
    }

    /// Temperatura, softmax y núcleo de top-p sobre `self.probs`: los tokens
    /// del núcleo, del más probable al menos, y su masa total.
    fn nucleo(&mut self, logits: &[f32]) -> (Vec<u32>, f32) {
        // Temperatura y softmax, sobre el buffer reusado.
        self.probs.clear();
        let inv = 1.0 / self.temperatura;
        self.probs.extend(logits.iter().map(|l| l * inv));
        let n = self.probs.len();
        // `softmax` resta el maximo y no puede dar NaN; si `n` es 0 ya se
        // salio arriba.
        let _ = crate::ops::softmax(&mut self.probs, n);

        // Sin nucleo: la distribucion entera, que suma 1.
        if self.top_p >= 1.0 {
            return ((0..n as u32).collect(), 1.0);
        }

        // El atajo: los CANDIDATOS mas probables, por seleccion parcial.
        self.orden.clear();
        self.orden.extend(0..n as u32);
        let probs = &self.probs;
        let k = CANDIDATOS.min(n);
        if k < n {
            self.orden.select_nth_unstable_by(k - 1, |a, b| {
                probs[*b as usize].total_cmp(&probs[*a as usize])
            });
        }
        let mut nucleo: Vec<u32> = self.orden[..k].to_vec();
        nucleo.sort_unstable_by(|a, b| probs[*b as usize].total_cmp(&probs[*a as usize]));

        let masa: f32 = nucleo.iter().map(|i| probs[*i as usize]).sum();
        if masa < self.top_p && k < n {
            // Distribucion muy plana: los candidatos no alcanzan. Orden
            // completo, que es lo correcto aunque cueste mas.
            nucleo = (0..n as u32).collect();
            nucleo.sort_unstable_by(|a, b| probs[*b as usize].total_cmp(&probs[*a as usize]));
        }

        // Recortar al nucleo: los primeros cuya masa acumulada llega a top_p.
        // El token que cruza el umbral entra, como en candle.
        let mut acumulada = 0f32;
        let mut corte = nucleo.len();
        for (i, t) in nucleo.iter().enumerate() {
            acumulada += probs[*t as usize];
            if acumulada >= self.top_p {
                corte = i + 1;
                break;
            }
        }
        nucleo.truncate(corte);
        let total: f32 = nucleo.iter().map(|t| probs[*t as usize]).sum();
        (nucleo, total)
    }
}

/// El indice del maximo. En empate, el primero, que es lo que hace candle.
pub fn argmax(v: &[f32]) -> u32 {
    let mut mejor = 0usize;
    for (i, x) in v.iter().enumerate() {
        if *x > v[mejor] {
            mejor = i;
        }
    }
    mejor as u32
}

/// La entropía de `softmax(logits)`, en nats: `ln Σ e^d − Σ d·e^d / Σ e^d`
/// con `d = l − max`. Con la copia de [`crate::kernels::entropy::elegida`]:
/// por defecto la de Rust en f32 con la exponencial propia (DECISIONES §58).
pub fn entropia(logits: &[f32]) -> f32 {
    crate::kernels::entropy::entropia_con(crate::kernels::entropy::elegida(), logits)
}

/// La referencia: en f64, con la `exp` de la biblioteca, un valor por vez.
pub fn entropia_f64(logits: &[f32]) -> f32 {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let (mut s, mut sd) = (0f64, 0f64);
    for l in logits {
        let d = f64::from(l - max);
        let e = d.exp();
        s += e;
        sd += d * e;
    }
    (s.ln() - sd / s) as f32
}

/// Recorre `indices` acumulando `probs` y devuelve el primero que pasa `u`.
fn muestrear_acumulando<'a>(probs: &[f32], indices: impl Iterator<Item = &'a u32>, u: f32) -> u32 {
    let mut acumulada = 0f32;
    let mut ultimo = 0u32;
    for t in indices {
        acumulada += probs[*t as usize];
        ultimo = *t;
        if acumulada > u {
            return *t;
        }
    }
    // Redondeo: si `u` quedo justo en el borde superior, el ultimo.
    ultimo
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Con temperatura cero es el maximo, siempre, y en empate el primero.
    #[test]
    fn voraz_es_el_maximo() {
        let mut m = Muestreador::voraz();
        assert_eq!(m.elegir(&[0.1, 3.0, 2.0, 3.0]), 1);
        assert_eq!(m.elegir(&[-5.0, -1.0, -3.0]), 1);
        assert_eq!(argmax(&[1.0]), 0);
    }

    /// Con top-p chico, solo puede salir el token dominante.
    ///
    /// Un logit de 10 contra el resto en 0 se lleva casi toda la masa; con
    /// top-p de 0,5 el nucleo es solo el. Es la propiedad que distingue un
    /// top-p bien hecho de uno que muestrea de todo el vocabulario.
    #[test]
    fn el_nucleo_recorta_la_cola() {
        let mut logits = vec![0f32; 5000];
        logits[42] = 10.0;
        let mut m = Muestreador::nuevo(7, 1.0, 0.5);
        for _ in 0..200 {
            assert_eq!(m.elegir(&logits), 42);
        }
    }

    /// Las frecuencias tienen que seguir a las probabilidades.
    ///
    /// Tres tokens con probabilidades 0,5 / 0,3 / 0,2 y top-p 1: tras muchas
    /// muestras cada uno tiene que aparecer en su proporcion. Atrapa un
    /// muestreo sesgado, que es el error que no da ningun fallo visible.
    #[test]
    fn las_frecuencias_siguen_a_las_probabilidades() {
        let logits = [0.5f32.ln(), 0.3f32.ln(), 0.2f32.ln()];
        let mut m = Muestreador::nuevo(12345, 1.0, 1.0);
        let n = 30_000;
        let mut cuenta = [0usize; 3];
        for _ in 0..n {
            cuenta[m.elegir(&logits) as usize] += 1;
        }
        for (i, esperado) in [0.5f32, 0.3, 0.2].iter().enumerate() {
            let visto = cuenta[i] as f32 / n as f32;
            assert!(
                (visto - esperado).abs() < 0.015,
                "el token {i} salio {visto} y deberia {esperado}"
            );
        }
    }

    /// Una distribucion plana sobre mas tokens que CANDIDATOS tiene que caer
    /// al orden completo y seguir siendo correcta.
    #[test]
    fn la_distribucion_plana_usa_el_orden_completo() {
        // Todos iguales: el nucleo de 0,9 son el 90% del vocabulario, muy por
        // encima de los 1024 candidatos.
        let logits = vec![1.0f32; 5000];
        let mut m = Muestreador::nuevo(3, 1.0, 0.9);
        let mut vistos = std::collections::HashSet::new();
        for _ in 0..3000 {
            vistos.insert(m.elegir(&logits));
        }
        assert!(
            vistos.len() > 1024,
            "salieron {} tokens distintos: el atajo no cayo al orden completo",
            vistos.len()
        );
    }

    /// Con borrador, la distribución tiene que ser la misma que sin él: el
    /// propuesto sale con su probabilidad y los demás con la suya (§52). Se
    /// prueba proponiendo el más probable, uno del medio y uno fuera del
    /// núcleo, con top-p que deja afuera al cuarto.
    #[test]
    fn con_borrador_la_distribucion_no_cambia() {
        let probs = [0.5f32, 0.3, 0.15, 0.05];
        let logits: Vec<f32> = probs.iter().map(|p| p.ln()).collect();
        // Núcleo de 0,9: los tres primeros, renormalizados por 0,95.
        let esperado = [0.5 / 0.95, 0.3 / 0.95, 0.15 / 0.95, 0.0];
        for propuesto in [0u32, 1, 3] {
            let mut m = Muestreador::nuevo(777 + propuesto as u64, 1.0, 0.9);
            let n = 40_000;
            let mut cuenta = [0usize; 4];
            let mut aceptados = 0;
            for _ in 0..n {
                let (t, ok) = m.elegir_con_borrador(&logits, propuesto);
                assert_eq!(ok, t == propuesto);
                cuenta[t as usize] += 1;
                aceptados += usize::from(ok);
            }
            for (i, e) in esperado.iter().enumerate() {
                let visto = cuenta[i] as f32 / n as f32;
                assert!(
                    (visto - e).abs() < 0.012,
                    "propuesto {propuesto}: el token {i} salió {visto} y debería {e}"
                );
            }
            let a = aceptados as f32 / n as f32;
            assert!((a - esperado[propuesto as usize]).abs() < 0.012);
        }
    }

    #[test]
    fn la_entropia_es_la_de_la_formula() {
        assert!((entropia(&[0.0; 8]) - 8f32.ln()).abs() < 1e-5);
        let p = [0.5f32, 0.3, 0.2];
        let l: Vec<f32> = p.iter().map(|x| x.ln() + 3.0).collect();
        let h: f32 = -p.iter().map(|x| x * x.ln()).sum::<f32>();
        assert!((entropia(&l) - h).abs() < 1e-5);
    }

    /// min-p deja afuera lo que no llega a `m` veces el máximo, y el resto
    /// sale en su proporción.
    #[test]
    fn min_p_recorta_y_respeta_las_proporciones() {
        let probs = [0.5f32, 0.3, 0.15, 0.05];
        let logits: Vec<f32> = probs.iter().map(|p| p.ln()).collect();
        // 0,05 / 0,5 = 0,1 < 0,2: el cuarto queda afuera.
        let mut m = Muestreador::con_regla(5, 1.0, Regla::MinP(0.2));
        let n = 40_000;
        let mut cuenta = [0usize; 4];
        for _ in 0..n {
            cuenta[m.elegir(&logits) as usize] += 1;
        }
        assert_eq!(cuenta[3], 0);
        for (i, e) in [0.5 / 0.95, 0.3 / 0.95, 0.15 / 0.95].iter().enumerate() {
            let visto = cuenta[i] as f32 / n as f32;
            assert!((visto - e).abs() < 0.012, "token {i}: {visto} contra {e}");
        }
    }

    /// Con la compuerta: segura, el máximo siempre; dudosa, varía. Y con
    /// borrador la distribución sigue siendo la de `elegir`.
    #[test]
    fn la_compuerta_de_entropia() {
        let regla = Regla::Entropia {
            umbral: 0.5,
            min_p: 0.05,
        };
        let mut seguro = vec![0f32; 1000];
        seguro[7] = 15.0;
        let mut m = Muestreador::con_regla(1, 1.0, regla);
        for _ in 0..500 {
            assert_eq!(m.elegir(&seguro), 7);
        }
        let dudoso = [1.0f32, 0.9, 0.8, 0.7];
        let vistos: std::collections::HashSet<u32> = (0..500).map(|_| m.elegir(&dudoso)).collect();
        assert_eq!(vistos.len(), 4);
        // Con borrador: el propuesto sale con su probabilidad.
        let probs = [0.5f32, 0.3, 0.2];
        let logits: Vec<f32> = probs.iter().map(|p| p.ln()).collect();
        let regla = Regla::Entropia {
            umbral: 0.1,
            min_p: 0.01,
        };
        let mut m = Muestreador::con_regla(9, 1.0, regla);
        let n = 40_000;
        let mut cuenta = [0usize; 3];
        for _ in 0..n {
            cuenta[m.elegir_con_borrador(&logits, 1).0 as usize] += 1;
        }
        for (i, e) in probs.iter().enumerate() {
            let visto = cuenta[i] as f32 / n as f32;
            assert!((visto - e).abs() < 0.012, "token {i}: {visto} contra {e}");
        }
    }

    /// La misma semilla da la misma secuencia.
    #[test]
    fn la_semilla_manda() {
        let logits: Vec<f32> = (0..300).map(|i| (i as f32 * 0.07).sin()).collect();
        let a: Vec<u32> = {
            let mut m = Muestreador::nuevo(99, 0.8, 0.9);
            (0..50).map(|_| m.elegir(&logits)).collect()
        };
        let b: Vec<u32> = {
            let mut m = Muestreador::nuevo(99, 0.8, 0.9);
            (0..50).map(|_| m.elegir(&logits)).collect()
        };
        assert_eq!(a, b);
    }
}
