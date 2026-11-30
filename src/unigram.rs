//! Tokenizador unigram: el vocabulario con una probabilidad por pieza, y cada
//! palabra partida por **Viterbi**, la segmentación más probable de todas.
//!
//! BPE parte por codicia: aplica sus fusiones en el orden en que las aprendió,
//! y lo que sale no es la mejor partición posible, es la que dejó ese orden.
//! Unigram (Kudo, 2018; es lo que usa SentencePiece) le da a cada pieza una
//! probabilidad `p(x)` y elige, de todas las particiones de la palabra, la que
//! maximiza `Σ log p(x)`. Eso es un camino de máximo peso sobre un grafo de
//! posiciones —Viterbi—, y se hace en `O(n · L)` con `L` el largo de la pieza
//! más larga.
//!
//! ## Entrenar
//!
//! 1. **Semillas**: todas las subcadenas de las palabras del corpus, de 2 a
//!    [`LARGO_SEMILLA`] bytes, que empiezan y terminan en un borde de
//!    carácter y aparecen al menos dos veces. Se quedan las de más
//!    `frecuencia × largo`, unas cuantas veces el vocabulario pedido.
//! 2. **EM**: con las probabilidades de ahora, forward-backward sobre cada
//!    palabra da cuántas veces se espera usar cada pieza; esas cuentas,
//!    normalizadas, son las probabilidades nuevas.
//! 3. **Podar**: a cada pieza se le calcula cuánto empeora el corpus si se la
//!    saca —las veces que Viterbi la usa por lo que se pierde partiéndola en
//!    las otras— y se va el cuarto que menos pierde. Se repite 2 y 3 hasta el
//!    tamaño pedido.
//!
//! Los 256 bytes están siempre, y nunca se podan: como en el BPE propio, no
//! existe un token desconocido.

use rayon::prelude::*;

use crate::tokenizer::{
    contar_palabras, cortes_en_lineas, recorrer_piezas, MapaRapido, BASE, TEXTO_LARGO,
    TROZO_PARALELO,
};

type Resultado<T> = Result<T, String>;

/// El largo máximo de una semilla, en bytes. Una pieza más larga casi nunca
/// sobrevive a la poda, y alargarlo multiplica las subcadenas que contar.
pub const LARGO_SEMILLA: usize = 16;

/// Cuántas semillas por cada pieza del vocabulario pedido.
const SEMILLAS_POR_PIEZA: usize = 8;

/// Qué parte del vocabulario sobrevive a cada poda.
const QUEDA_EN_CADA_PODA: f64 = 0.75;

/// Pasos de EM antes de cada poda, y al final.
const PASOS_EM: usize = 2;

/// La probabilidad más chica: una pieza que el EM dejó sin uso no queda en
/// `-inf`, que rompería las sumas.
const LOG_MINIMO: f32 = -30.0;

/// Un tokenizador unigram entrenado.
#[derive(Debug, Clone)]
pub struct Unigram {
    /// Los bytes de cada pieza; las primeras 256 son los bytes sueltos.
    piezas: Vec<Vec<u8>>,
    /// `log p` de cada pieza.
    logp: Vec<f32>,
    mapa: MapaRapido<Vec<u8>, u32>,
    /// La pieza más larga, en bytes: hasta ahí mira Viterbi.
    largo_max: usize,
    /// El trie para codificar (DECISIONES §57), armado la primera vez que se
    /// codifica. Cada cambio de probabilidades lo vacía.
    trie: std::sync::OnceLock<crate::viterbi::Trie>,
}

/// `log(e^a + e^b)` sin desbordar.
#[inline]
fn sumar_log(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    let (m, n) = if a > b { (a, b) } else { (b, a) };
    m + (n - m).exp().ln_1p()
}

/// Si `b` es el primer byte de un carácter UTF-8 (o un byte ASCII).
#[inline]
fn empieza_caracter(b: u8) -> bool {
    (b & 0xC0) != 0x80
}

impl Unigram {
    /// Arma el tokenizador desde sus piezas y probabilidades. Las primeras
    /// [`BASE`] tienen que ser los bytes, en orden.
    pub fn de_piezas(piezas: Vec<Vec<u8>>, logp: Vec<f32>) -> Resultado<Self> {
        if piezas.len() != logp.len() {
            return Err("piezas y probabilidades de largo distinto".into());
        }
        if piezas.len() < BASE || (0..BASE).any(|b| piezas[b] != [b as u8]) {
            return Err("las primeras 256 piezas tienen que ser los bytes".into());
        }
        let mut mapa = MapaRapido::default();
        let mut largo_max = 1;
        for (i, p) in piezas.iter().enumerate() {
            if p.is_empty() {
                return Err(format!("la pieza {i} está vacía"));
            }
            if mapa.insert(p.clone(), i as u32).is_some() {
                return Err(format!("la pieza {i} está repetida"));
            }
            largo_max = largo_max.max(p.len());
        }
        Ok(Self {
            piezas,
            logp,
            mapa,
            largo_max,
            trie: std::sync::OnceLock::new(),
        })
    }

    pub fn tamano(&self) -> usize {
        self.piezas.len()
    }

    pub fn pieza(&self, id: u32) -> Option<&[u8]> {
        self.piezas.get(id as usize).map(Vec::as_slice)
    }

    pub fn logp(&self, id: u32) -> Option<f32> {
        self.logp.get(id as usize).copied()
    }

    /// Entrena un vocabulario de `objetivo` piezas, bytes incluidos.
    pub fn entrenar(corpus: &str, objetivo: usize) -> Self {
        let objetivo = objetivo.max(BASE);
        let palabras: Vec<(Vec<u8>, u64)> = contar_palabras(corpus)
            .into_iter()
            .map(|(p, n)| (p.into_iter().map(|b| b as u8).collect(), n))
            .collect();

        let mut u = Self::sembrar(&palabras, objetivo * SEMILLAS_POR_PIEZA);
        loop {
            for _ in 0..PASOS_EM {
                u = u.paso_em(&palabras);
            }
            if u.tamano() <= objetivo {
                break;
            }
            let queda = ((u.tamano() as f64 * QUEDA_EN_CADA_PODA) as usize).max(objetivo);
            u = u.podar(&palabras, queda);
        }
        u.ordenada()
    }

    /// Un vocabulario ya hecho —el de un BPE, por ejemplo— con sus
    /// probabilidades estimadas por EM sobre `corpus`. Las primeras [`BASE`]
    /// piezas tienen que ser los bytes. Sirve para separar las dos cosas que
    /// cambia unigram: el vocabulario y la forma de partir.
    pub fn reestimar(piezas: Vec<Vec<u8>>, corpus: &str, pasos: usize) -> Resultado<Self> {
        let palabras: Vec<(Vec<u8>, u64)> = contar_palabras(corpus)
            .into_iter()
            .map(|(p, n)| (p.into_iter().map(|b| b as u8).collect(), n))
            .collect();
        let logp = vec![-(piezas.len() as f32).ln(); piezas.len()];
        let mut u = Self::de_piezas(piezas, logp)?;
        for _ in 0..pasos {
            u = u.paso_em(&palabras);
        }
        Ok(u)
    }

    /// Los bytes y las `n` subcadenas de más `frecuencia × largo`.
    fn sembrar(palabras: &[(Vec<u8>, u64)], n: usize) -> Self {
        let cuenta = palabras
            .par_chunks(4096)
            .map(|tanda| {
                let mut m: MapaRapido<&[u8], u64> = MapaRapido::default();
                for (p, c) in tanda {
                    for i in (0..p.len()).filter(|i| empieza_caracter(p[*i])) {
                        for f in i + 2..=p.len().min(i + LARGO_SEMILLA) {
                            if f == p.len() || empieza_caracter(p[f]) {
                                *m.entry(&p[i..f]).or_insert(0) += c;
                            }
                        }
                    }
                }
                m
            })
            .reduce(MapaRapido::default, |mut a, b| {
                for (k, v) in b {
                    *a.entry(k).or_insert(0) += v;
                }
                a
            });
        let mut semillas: Vec<(&[u8], u64)> = cuenta.into_iter().filter(|(_, c)| *c >= 2).collect();
        // Mayor frecuencia × largo primero; a igual, por bytes, para que no
        // dependa del orden de la tabla.
        semillas.par_sort_unstable_by(|a, b| {
            (b.1 * b.0.len() as u64)
                .cmp(&(a.1 * a.0.len() as u64))
                .then(a.0.cmp(b.0))
        });
        semillas.truncate(n.saturating_sub(BASE));

        // Las probabilidades de partida: la frecuencia de cada byte y de cada
        // semilla, sobre el total.
        let mut bytes = [0u64; BASE];
        for (p, c) in palabras {
            for b in p {
                bytes[*b as usize] += c;
            }
        }
        let mut piezas: Vec<Vec<u8>> = (0..BASE).map(|b| vec![b as u8]).collect();
        let mut cuentas: Vec<f64> = bytes.iter().map(|c| *c as f64).collect();
        for (p, c) in semillas {
            piezas.push(p.to_vec());
            cuentas.push(c as f64);
        }
        let total: f64 = cuentas.iter().sum();
        let logp = cuentas.iter().map(|c| a_log(*c, total)).collect();
        Self::de_piezas(piezas, logp).expect("las semillas son distintas y no vacías")
    }

    /// Un paso de EM: las cuentas esperadas con forward-backward, normalizadas.
    fn paso_em(self, palabras: &[(Vec<u8>, u64)]) -> Self {
        let v = self.tamano();
        let cuentas = palabras
            .par_chunks(1024)
            .map(|tanda| {
                let mut c = vec![0f64; v];
                let mut aristas = Vec::new();
                for (p, n) in tanda {
                    self.esperadas(p, *n as f64, &mut aristas, &mut c);
                }
                c
            })
            .reduce(
                || vec![0f64; v],
                |mut a, b| {
                    a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                    a
                },
            );
        let total: f64 = cuentas.iter().sum();
        let logp = cuentas.iter().map(|c| a_log(*c, total)).collect();
        Self {
            logp,
            trie: std::sync::OnceLock::new(),
            ..self
        }
    }

    /// Suma en `cuentas` las veces que se espera usar cada pieza en `p`,
    /// multiplicadas por `peso`.
    fn esperadas(
        &self,
        p: &[u8],
        peso: f64,
        aristas: &mut Vec<(u32, u32, u32)>,
        cuentas: &mut [f64],
    ) {
        let n = p.len();
        aristas.clear();
        let mut alfa = vec![f64::NEG_INFINITY; n + 1];
        alfa[0] = 0.0;
        for i in 0..n {
            if alfa[i] == f64::NEG_INFINITY {
                continue;
            }
            for f in i + 1..=n.min(i + self.largo_max) {
                if let Some(&id) = self.mapa.get(&p[i..f]) {
                    aristas.push((i as u32, f as u32, id));
                    alfa[f] = sumar_log(alfa[f], alfa[i] + f64::from(self.logp[id as usize]));
                }
            }
        }
        let mut beta = vec![f64::NEG_INFINITY; n + 1];
        beta[n] = 0.0;
        // Las aristas salieron en orden de inicio: al revés, cada `beta[f]`
        // ya está completo cuando se lo usa.
        for &(i, f, id) in aristas.iter().rev() {
            let (i, f) = (i as usize, f as usize);
            beta[i] = sumar_log(beta[i], beta[f] + f64::from(self.logp[id as usize]));
        }
        let z = alfa[n];
        for &(i, f, id) in aristas.iter() {
            let (i, f) = (i as usize, f as usize);
            let lp = alfa[i] + f64::from(self.logp[id as usize]) + beta[f] - z;
            cuentas[id as usize] += peso * lp.exp();
        }
    }

    /// Deja `queda` piezas: se van las que menos empeoran el corpus al
    /// sacarlas. Los bytes no se tocan.
    fn podar(self, palabras: &[(Vec<u8>, u64)], queda: usize) -> Self {
        let v = self.tamano();
        // Cuántas veces usa Viterbi cada pieza.
        let usos = palabras
            .par_chunks(1024)
            .map(|tanda| {
                let mut c = vec![0f64; v];
                let mut ids = Vec::new();
                for (p, n) in tanda {
                    ids.clear();
                    self.viterbi(p, u32::MAX, &mut ids);
                    for id in &ids {
                        c[*id as usize] += *n as f64;
                    }
                }
                c
            })
            .reduce(
                || vec![0f64; v],
                |mut a, b| {
                    a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                    a
                },
            );
        // Lo que se pierde sin cada pieza: sus usos por la diferencia entre
        // su `log p` y el de la mejor partición sin ella.
        let mut perdida: Vec<(f64, u32)> = (BASE..v)
            .into_par_iter()
            .map(|id| {
                if usos[id] == 0.0 {
                    return (0.0, id as u32);
                }
                let mut alt = Vec::new();
                let s = self.viterbi(&self.piezas[id], id as u32, &mut alt);
                (usos[id] * (f64::from(self.logp[id]) - s), id as u32)
            })
            .collect();
        perdida.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        perdida.truncate(queda.saturating_sub(BASE));
        perdida.sort_unstable_by_key(|(_, id)| *id);

        let mut piezas: Vec<Vec<u8>> = self.piezas[..BASE].to_vec();
        let mut logp: Vec<f32> = self.logp[..BASE].to_vec();
        for (_, id) in perdida {
            piezas.push(self.piezas[id as usize].clone());
            logp.push(self.logp[id as usize]);
        }
        Self::de_piezas(piezas, logp).expect("un subconjunto de piezas válidas")
    }

    /// Los ids en orden: los bytes y después de la más probable a la menos.
    fn ordenada(self) -> Self {
        let mut resto: Vec<usize> = (BASE..self.tamano()).collect();
        resto.sort_by(|a, b| {
            self.logp[*b]
                .total_cmp(&self.logp[*a])
                .then(self.piezas[*a].cmp(&self.piezas[*b]))
        });
        let orden = (0..BASE).chain(resto);
        let (piezas, logp) = orden
            .map(|i| (self.piezas[i].clone(), self.logp[i]))
            .unzip();
        Self::de_piezas(piezas, logp).expect("las mismas piezas en otro orden")
    }

    /// La partición más probable de `p` sin usar la pieza `excluir`; la deja
    /// en `salida` y devuelve su `Σ log p`.
    fn viterbi(&self, p: &[u8], excluir: u32, salida: &mut Vec<u32>) -> f64 {
        let n = p.len();
        let mut mejor = vec![f64::NEG_INFINITY; n + 1];
        let mut desde = vec![(0u32, 0u32); n + 1];
        mejor[0] = 0.0;
        for i in 0..n {
            if mejor[i] == f64::NEG_INFINITY {
                continue;
            }
            for f in i + 1..=n.min(i + self.largo_max) {
                if let Some(&id) = self.mapa.get(&p[i..f]) {
                    if id == excluir {
                        continue;
                    }
                    let s = mejor[i] + f64::from(self.logp[id as usize]);
                    // Estricto: a igual puntaje gana la pieza más corta, que
                    // se probó primero. Determinista.
                    if s > mejor[f] {
                        mejor[f] = s;
                        desde[f] = (i as u32, id);
                    }
                }
            }
        }
        let inicio = salida.len();
        let mut f = n;
        while f > 0 {
            let (i, id) = desde[f];
            salida.push(id);
            f = i as usize;
        }
        salida[inicio..].reverse();
        mejor[n]
    }

    /// Codifica un texto: lo parte en palabras como el BPE propio y cada una
    /// por Viterbi. Un texto largo recuerda las palabras ya vistas, y uno de
    /// megabytes se reparte en los núcleos.
    pub fn codificar(&self, texto: &str) -> Vec<u32> {
        if texto.len() >= TROZO_PARALELO {
            let cortes = cortes_en_lineas(texto, TROZO_PARALELO);
            let partes: Vec<Vec<u32>> = cortes
                .par_windows(2)
                .map(|c| self.codificar_recordando(&texto[c[0]..c[1]]))
                .collect();
            return partes.concat();
        }
        if texto.len() >= TEXTO_LARGO {
            return self.codificar_recordando(texto);
        }
        let mut salida = Vec::with_capacity(texto.len() / 2 + 8);
        let mut espacio = crate::viterbi::Espacio::default();
        recorrer_piezas(texto, |p| {
            self.partir(p.as_bytes(), &mut espacio, &mut salida);
        });
        salida
    }

    /// Parte una palabra para codificar: por el trie, con la copia de
    /// [`crate::viterbi::elegida`] —la mitad de tiempo que el `HashMap`, y
    /// los mismos tokens—, o por el de hash si se pide ese.
    fn partir(&self, p: &[u8], espacio: &mut crate::viterbi::Espacio, salida: &mut Vec<u32>) {
        match crate::viterbi::elegida() {
            crate::viterbi::Copia::Hash => {
                self.viterbi(p, u32::MAX, salida);
            }
            copia => {
                let t = self.trie.get_or_init(|| self.trie());
                crate::viterbi::segmentar_con(copia, t, p, espacio, salida);
            }
        }
    }

    fn codificar_recordando(&self, texto: &str) -> Vec<u32> {
        let mut salida: Vec<u32> = Vec::with_capacity(texto.len() / 2 + 8);
        let mut vistas: MapaRapido<&[u8], (u32, u32)> = MapaRapido::default();
        let mut espacio = crate::viterbi::Espacio::default();
        recorrer_piezas(texto, |p| {
            let b = p.as_bytes();
            if b.len() == 1 {
                salida.push(u32::from(b[0]));
                return;
            }
            if let Some((i, n)) = vistas.get(b) {
                let i = *i as usize;
                salida.extend_from_within(i..i + *n as usize);
                return;
            }
            let i = salida.len();
            self.partir(b, &mut espacio, &mut salida);
            vistas.insert(b, (i as u32, (salida.len() - i) as u32));
        });
        salida
    }

    /// Codifica **sorteando** la partición de cada palabra, con probabilidad
    /// proporcional a `Π p(x)^alfa`: la regularización de subpalabras de Kudo
    /// (2018). Con `alfa` grande se acerca a Viterbi; con `alfa` = 0, todas
    /// las particiones valen lo mismo. Es para entrenar: el mismo texto
    /// partido de varias formas. La misma `semilla` da lo mismo.
    pub fn codificar_muestreando(&self, texto: &str, alfa: f32, semilla: u64) -> Vec<u32> {
        let cortes = cortes_en_lineas(texto, TROZO_PARALELO);
        let partes: Vec<Vec<u32>> = cortes
            .par_windows(2)
            .enumerate()
            .map(|(n, c)| {
                let mut azar = semilla ^ (n as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let mut salida = Vec::with_capacity((c[1] - c[0]) / 2 + 8);
                let mut aristas = Vec::new();
                recorrer_piezas(&texto[c[0]..c[1]], |p| {
                    self.muestrear(p.as_bytes(), alfa, &mut azar, &mut aristas, &mut salida)
                });
                salida
            })
            .collect();
        partes.concat()
    }

    /// Una partición de `p` al azar, con probabilidad `∝ Π p(x)^alfa`:
    /// forward sobre el retículo y después, desde el final, cada arista que
    /// llega elegida por `alfa_hacia[inicio] + alfa · log p`.
    fn muestrear(
        &self,
        p: &[u8],
        alfa: f32,
        azar: &mut u64,
        aristas: &mut Vec<(u32, u32, u32)>,
        salida: &mut Vec<u32>,
    ) {
        let n = p.len();
        if n == 1 {
            salida.push(u32::from(p[0]));
            return;
        }
        let a = f64::from(alfa);
        aristas.clear();
        let mut hacia = vec![f64::NEG_INFINITY; n + 1];
        hacia[0] = 0.0;
        for i in 0..n {
            for f in i + 1..=n.min(i + self.largo_max) {
                if let Some(&id) = self.mapa.get(&p[i..f]) {
                    aristas.push((f as u32, i as u32, id));
                    hacia[f] =
                        sumar_log(hacia[f], hacia[i] + a * f64::from(self.logp[id as usize]));
                }
            }
        }
        // Agrupadas por dónde terminan, para elegir de atrás para adelante.
        aristas.sort_unstable();
        let inicio = salida.len();
        let mut f = n;
        while f > 0 {
            let desde = aristas.partition_point(|e| (e.0 as usize) < f);
            let hasta = aristas.partition_point(|e| (e.0 as usize) <= f);
            // xorshift64*: rápido y suficiente para sortear.
            *azar ^= *azar >> 12;
            *azar ^= *azar << 25;
            *azar ^= *azar >> 27;
            let u = (azar.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64;
            let mut resto = u;
            let mut elegida = aristas[hasta - 1];
            for e in &aristas[desde..hasta] {
                let w =
                    (hacia[e.1 as usize] + a * f64::from(self.logp[e.2 as usize]) - hacia[f]).exp();
                resto -= w;
                if resto <= 0.0 {
                    elegida = *e;
                    break;
                }
            }
            salida.push(elegida.2);
            f = elegida.1 as usize;
        }
        salida[inicio..].reverse();
    }

    /// El vocabulario como trie en arreglos planos, para los Viterbi de
    /// [`crate::viterbi`] (DECISIONES §57).
    pub fn trie(&self) -> crate::viterbi::Trie {
        let piezas: Vec<&[u8]> = self.piezas.iter().map(Vec::as_slice).collect();
        crate::viterbi::Trie::nuevo(&piezas, &self.logp)
    }

    /// Codifica partiendo cada palabra con una copia dada del Viterbi, sin
    /// recordar palabras: para comparar las copias. `Hash` es el de acá.
    pub fn codificar_con(
        &self,
        copia: crate::viterbi::Copia,
        trie: &crate::viterbi::Trie,
        texto: &str,
    ) -> Vec<u32> {
        let mut salida = Vec::with_capacity(texto.len() / 2 + 8);
        let mut espacio = crate::viterbi::Espacio::default();
        recorrer_piezas(texto, |p| {
            if copia == crate::viterbi::Copia::Hash {
                self.viterbi(p.as_bytes(), u32::MAX, &mut salida);
            } else {
                crate::viterbi::segmentar_con(copia, trie, p.as_bytes(), &mut espacio, &mut salida);
            }
        });
        salida
    }

    /// Codifica bytes crudos, sin partir en palabras: pueden no ser UTF-8.
    pub fn codificar_bytes(&self, bytes: &[u8]) -> Vec<u32> {
        let mut salida = Vec::new();
        // De a trozos: Viterbi pide memoria por byte, y una palabra no pasa
        // de esto en la práctica.
        for t in bytes.chunks(1 << 16) {
            self.viterbi(t, u32::MAX, &mut salida);
        }
        salida
    }

    pub fn decodificar_bytes(&self, ids: &[u32]) -> Resultado<Vec<u8>> {
        let mut b = Vec::with_capacity(ids.len() * 4);
        for id in ids {
            b.extend_from_slice(
                self.pieza(*id)
                    .ok_or_else(|| format!("token {id} fuera del vocabulario"))?,
            );
        }
        Ok(b)
    }

    pub fn decodificar(&self, ids: &[u32]) -> Resultado<String> {
        String::from_utf8(self.decodificar_bytes(ids)?).map_err(|e| e.to_string())
    }

    /// El formato guardado: una línea por pieza, `log p` y los bytes en hex.
    /// Texto, para poder mirarlo; con 8.192 piezas son unos 150 KB.
    pub fn guardar(&self, ruta: &std::path::Path) -> Resultado<()> {
        let mut s = String::from("cosxamix-unigram 1\n");
        for (p, l) in self.piezas.iter().zip(&self.logp) {
            s.push_str(&format!("{l}\t"));
            for b in p {
                s.push_str(&format!("{b:02x}"));
            }
            s.push('\n');
        }
        std::fs::write(ruta, s).map_err(|e| e.to_string())
    }

    pub fn cargar(ruta: &std::path::Path) -> Resultado<Self> {
        let s = std::fs::read_to_string(ruta).map_err(|e| e.to_string())?;
        let mut lineas = s.lines();
        if lineas.next() != Some("cosxamix-unigram 1") {
            return Err("no es un unigram de Cosxamix".into());
        }
        let (mut piezas, mut logp) = (Vec::new(), Vec::new());
        for (n, l) in lineas.enumerate() {
            let (lp, hex) = l
                .split_once('\t')
                .ok_or(format!("línea {n}: falta el tabulador"))?;
            logp.push(lp.parse().map_err(|_| format!("línea {n}: log p"))?);
            if hex.len() % 2 != 0 {
                return Err(format!("línea {n}: hex impar"));
            }
            piezas.push(
                (0..hex.len() / 2)
                    .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16))
                    .collect::<Result<_, _>>()
                    .map_err(|_| format!("línea {n}: hex"))?,
            );
        }
        Self::de_piezas(piezas, logp)
    }
}

fn a_log(c: f64, total: f64) -> f32 {
    if c <= 0.0 {
        LOG_MINIMO
    } else {
        ((c / total).ln() as f32).max(LOG_MINIMO)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXTO: &str = "la casa de la colina, la casita del cerro y las casas \
        de las colinas; el cerrito, la cerrada y el casamiento de la casera. ";

    fn texto_largo() -> String {
        TEXTO.repeat(40)
    }

    #[test]
    fn entrena_el_tamano_pedido_y_vuelve_igual() {
        let t = texto_largo();
        let u = Unigram::entrenar(&t, 300);
        assert_eq!(u.tamano(), 300);
        let ids = u.codificar(&t);
        assert!(
            ids.len() < t.len() / 3,
            "{} tokens para {} bytes",
            ids.len(),
            t.len()
        );
        assert_eq!(u.decodificar(&ids).unwrap(), t);
        // El camino corto, sin recordar, da lo mismo. Sin el espacio del
        // final, que en el texto repetido va pegado a la palabra siguiente.
        let corto = u.codificar(TEXTO.trim_end());
        assert_eq!(corto, ids[..corto.len()]);
    }

    #[test]
    fn entrenar_dos_veces_da_lo_mismo() {
        let t = texto_largo();
        let a = Unigram::entrenar(&t, 290);
        let b = Unigram::entrenar(&t, 290);
        assert_eq!(a.piezas, b.piezas);
        assert_eq!(a.logp, b.logp);
    }

    #[test]
    fn cualquier_byte_se_codifica() {
        let u = Unigram::entrenar(&texto_largo(), 280);
        let mut x = 12345u64;
        let bytes: Vec<u8> = (0..3000)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                (x >> 56) as u8
            })
            .collect();
        let ids = u.codificar_bytes(&bytes);
        assert_eq!(u.decodificar_bytes(&ids).unwrap(), bytes);
    }

    /// Viterbi contra probar todas las particiones de cada palabra.
    #[test]
    fn viterbi_es_la_mejor_particion() {
        let u = Unigram::entrenar(&texto_largo(), 300);
        fn todas(u: &Unigram, p: &[u8]) -> f64 {
            if p.is_empty() {
                return 0.0;
            }
            (1..=p.len())
                .filter_map(|f| {
                    u.mapa
                        .get(&p[..f])
                        .map(|id| f64::from(u.logp[*id as usize]) + todas(u, &p[f..]))
                })
                .fold(f64::NEG_INFINITY, f64::max)
        }
        for p in [" casamiento", " colinas", " cerrito", " casera", " cosaca"] {
            let mut ids = Vec::new();
            let s = u.viterbi(p.as_bytes(), u32::MAX, &mut ids);
            assert!((s - todas(&u, p.as_bytes())).abs() < 1e-9, "{p}");
            let suma: f64 = ids.iter().map(|i| f64::from(u.logp[*i as usize])).sum();
            assert!((s - suma).abs() < 1e-9);
        }
    }

    #[test]
    fn muestrear_vuelve_igual_y_varia() {
        let t = texto_largo();
        let u = Unigram::entrenar(&t, 300);
        let a = u.codificar_muestreando(&t, 0.2, 1);
        let b = u.codificar_muestreando(&t, 0.2, 2);
        assert_eq!(u.decodificar(&a).unwrap(), t);
        assert_eq!(u.decodificar(&b).unwrap(), t);
        assert_ne!(a, b, "con alfa chico las particiones cambian");
        assert_eq!(
            a,
            u.codificar_muestreando(&t, 0.2, 1),
            "la misma semilla da lo mismo"
        );
        // Con alfa enorme es Viterbi.
        assert_eq!(u.codificar_muestreando(&t, 1e4, 3), u.codificar(&t));
    }

    #[test]
    fn guardar_y_cargar() {
        let u = Unigram::entrenar(&texto_largo(), 300);
        let ruta = std::env::temp_dir().join("cosxamix-unigram-test.txt");
        u.guardar(&ruta).unwrap();
        let v = Unigram::cargar(&ruta).unwrap();
        let _ = std::fs::remove_file(&ruta);
        assert_eq!(u.piezas, v.piezas);
        assert_eq!(u.logp, v.logp);
    }
}
