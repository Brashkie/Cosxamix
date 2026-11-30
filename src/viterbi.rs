//! El Viterbi del tokenizador unigram sobre un trie, en varios lenguajes
//! (DECISIONES §57).
//!
//! [`crate::unigram::Unigram`] parte cada palabra buscando en un `HashMap`
//! cada subcadena de hasta `largo_max` bytes: 16 hashes por posición. Acá el
//! vocabulario es un **trie en arreglos planos** —lo que puede leer cualquier
//! lenguaje por la ABI de C—: desde cada posición se baja por el trie byte a
//! byte y se corta en cuanto no hay hijo. Es el mismo Viterbi —las mismas
//! sumas en f64, el mismo `>` estricto, los finales en el mismo orden—, así
//! que todas las copias dan los mismos tokens que el de hash:
//!
//! - Rust: [`segmentar_rust`];
//! - C (`kernels/viterbi.c`), portable, sin intrínsecos;
//! - Zig (`kernels/viterbi.zig`);
//! - Ada/SPARK (`ada/src/viterbi_trie.adb`), con la prueba de GNATprove de
//!   que ningún acceso cae fuera de los arreglos aunque el trie esté roto, y
//!   de que los tokens que devuelve son piezas que existen.
//!
//! `COSXAMIX_VITERBI` elige una para codificar: `hash`, `rust`, `c`, `zig` o
//! `ada`.

use std::sync::OnceLock;

/// Un nodo sin pieza.
pub const NADA: u32 = u32::MAX;

/// El vocabulario como trie, en arreglos planos.
#[derive(Debug, Clone)]
pub struct Trie {
    /// El nodo de cada byte suelto: los hijos de la raíz, directo.
    raiz: [u32; 256],
    /// La pieza que termina en cada nodo, o [`NADA`].
    pieza: Vec<u32>,
    /// Los hijos del nodo `n` son `desde[n]..desde[n + 1]` en `hbyte` y `hnodo`,
    /// ordenados por byte.
    desde: Vec<u32>,
    hbyte: Vec<u8>,
    hnodo: Vec<u32>,
    logp: Vec<f32>,
}

/// Lo que ven las copias que no son de Rust: punteros a los arreglos.
#[repr(C)]
pub struct TrieC {
    raiz: *const u32,
    pieza: *const u32,
    desde: *const u32,
    hbyte: *const u8,
    hnodo: *const u32,
    logp: *const f32,
    // Los largos, al final: C y Zig no los leen; Ada comprueba cada índice
    // contra ellos.
    nodos: u64,
    hijos: u64,
    piezas: u64,
}

impl Trie {
    /// Desde las piezas y sus `log p`. Las primeras 256 tienen que ser los bytes.
    pub fn nuevo(piezas: &[&[u8]], logp: &[f32]) -> Self {
        // Primero con mapas por nodo; después, aplanado.
        let mut hijos: Vec<std::collections::BTreeMap<u8, u32>> = vec![Default::default()];
        let mut pieza = vec![NADA];
        for (id, p) in piezas.iter().enumerate() {
            let mut n = 0usize;
            for b in *p {
                n = match hijos[n].get(b) {
                    Some(h) => *h as usize,
                    None => {
                        let nuevo = hijos.len() as u32;
                        hijos[n].insert(*b, nuevo);
                        hijos.push(Default::default());
                        pieza.push(NADA);
                        nuevo as usize
                    }
                };
            }
            pieza[n] = id as u32;
        }
        let mut desde = Vec::with_capacity(hijos.len() + 1);
        let (mut hbyte, mut hnodo) = (Vec::new(), Vec::new());
        for h in &hijos {
            desde.push(hbyte.len() as u32);
            for (b, n) in h {
                hbyte.push(*b);
                hnodo.push(*n);
            }
        }
        desde.push(hbyte.len() as u32);
        let mut raiz = [0u32; 256];
        for (b, r) in raiz.iter_mut().enumerate() {
            *r = *hijos[0].get(&(b as u8)).expect("los 256 bytes son piezas");
        }
        Self {
            raiz,
            pieza,
            desde,
            hbyte,
            hnodo,
            logp: logp.to_vec(),
        }
    }

    pub fn nodos(&self) -> usize {
        self.pieza.len()
    }

    fn para_c(&self) -> TrieC {
        TrieC {
            raiz: self.raiz.as_ptr(),
            pieza: self.pieza.as_ptr(),
            desde: self.desde.as_ptr(),
            hbyte: self.hbyte.as_ptr(),
            hnodo: self.hnodo.as_ptr(),
            logp: self.logp.as_ptr(),
            nodos: self.pieza.len() as u64,
            hijos: self.hbyte.len() as u64,
            piezas: self.logp.len() as u64,
        }
    }
}

/// Los lenguajes en los que está escrito.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Copia {
    /// El de [`crate::unigram::Unigram`], con `HashMap` y sin trie.
    Hash,
    Rust,
    C,
    Zig,
    Ada,
}

/// La forma de las copias que no están en Rust.
type Kernel = unsafe extern "C" fn(
    *const TrieC,
    *const u8,
    usize,
    *mut f64,
    *mut u32,
    *mut u32,
    *mut u32,
) -> usize;

#[cfg(feature = "c")]
unsafe extern "C" {
    fn cosxamix_viterbi_c(
        t: *const TrieC,
        p: *const u8,
        n: usize,
        mejor: *mut f64,
        atras_i: *mut u32,
        atras_id: *mut u32,
        salida: *mut u32,
    ) -> usize;
}

#[cfg(feature = "zig")]
unsafe extern "C" {
    fn cosxamix_viterbi_zig(
        t: *const TrieC,
        p: *const u8,
        n: usize,
        mejor: *mut f64,
        atras_i: *mut u32,
        atras_id: *mut u32,
        salida: *mut u32,
    ) -> usize;
}

#[cfg(feature = "ada")]
unsafe extern "C" {
    fn cosxamix_viterbi_ada(
        raiz: *const u32,
        pieza: *const u32,
        desde: *const u32,
        hbyte: *const u8,
        hnodo: *const u32,
        logp: *const f32,
        nodos: u64,
        hijos: u64,
        piezas: u64,
        p: *const u8,
        n: u64,
        mejor: *mut f64,
        atras_i: *mut u32,
        atras_id: *mut u32,
        salida: *mut u32,
        k: *mut u64,
    );
}

/// La copia de Ada con la forma de las otras. Si el trie está roto, Ada lo
/// detecta y devuelve `u64::MAX`, que llega como `usize::MAX`.
#[cfg(feature = "ada")]
unsafe extern "C" fn viterbi_ada(
    t: *const TrieC,
    p: *const u8,
    n: usize,
    mejor: *mut f64,
    atras_i: *mut u32,
    atras_id: *mut u32,
    salida: *mut u32,
) -> usize {
    let mut k = 0u64;
    // SAFETY: lo mismo que pide `Kernel`; los largos de `TrieC` son los de
    // los `Vec` del trie.
    unsafe {
        let t = &*t;
        cosxamix_viterbi_ada(
            t.raiz, t.pieza, t.desde, t.hbyte, t.hnodo, t.logp, t.nodos, t.hijos, t.piezas, p,
            n as u64, mejor, atras_i, atras_id, salida, &mut k,
        );
    }
    usize::try_from(k).unwrap_or(usize::MAX)
}

/// Las copias que trae esta compilación (las del trie; `Hash` está siempre).
pub fn disponibles() -> Vec<Copia> {
    #[allow(unused_mut)]
    let mut v = vec![Copia::Hash, Copia::Rust];
    #[cfg(feature = "c")]
    v.push(Copia::C);
    #[cfg(feature = "zig")]
    v.push(Copia::Zig);
    #[cfg(feature = "ada")]
    v.push(Copia::Ada);
    v
}

/// La de `COSXAMIX_VITERBI`, o la de Rust con trie.
pub fn elegida() -> Copia {
    static COPIA: OnceLock<Copia> = OnceLock::new();
    *COPIA.get_or_init(|| {
        let pedida =
            std::env::var("COSXAMIX_VITERBI")
                .ok()
                .and_then(|v| match v.to_lowercase().as_str() {
                    "hash" => Some(Copia::Hash),
                    "rust" => Some(Copia::Rust),
                    "c" => Some(Copia::C),
                    "zig" => Some(Copia::Zig),
                    "ada" => Some(Copia::Ada),
                    _ => None,
                });
        pedida
            .filter(|p| disponibles().contains(p))
            .unwrap_or(Copia::Rust)
    })
}

/// La memoria de un Viterbi, reusada entre palabras.
#[derive(Default)]
pub struct Espacio {
    mejor: Vec<f64>,
    atras_i: Vec<u32>,
    atras_id: Vec<u32>,
    salida: Vec<u32>,
}

impl Espacio {
    fn preparar(&mut self, n: usize) {
        if self.mejor.len() < n + 1 {
            self.mejor.resize(n + 1, 0.0);
            self.atras_i.resize(n + 1, 0);
            self.atras_id.resize(n + 1, 0);
            self.salida.resize(n, 0);
        }
    }
}

/// La referencia en Rust: lo mismo que escriben C y Zig.
pub fn segmentar_rust(
    t: &Trie,
    p: &[u8],
    mejor: &mut [f64],
    atras_i: &mut [u32],
    atras_id: &mut [u32],
    salida: &mut [u32],
) -> usize {
    let n = p.len();
    mejor[0] = 0.0;
    mejor[1..=n].fill(f64::NEG_INFINITY);
    for i in 0..n {
        let base = mejor[i];
        if base == f64::NEG_INFINITY {
            continue;
        }
        let mut nodo = t.raiz[p[i] as usize] as usize;
        let mut f = i + 1;
        loop {
            let id = t.pieza[nodo];
            if id != NADA {
                let s = base + f64::from(t.logp[id as usize]);
                if s > mejor[f] {
                    mejor[f] = s;
                    atras_i[f] = i as u32;
                    atras_id[f] = id;
                }
            }
            if f == n {
                break;
            }
            let (a, b) = (t.desde[nodo] as usize, t.desde[nodo + 1] as usize);
            match t.hbyte[a..b].iter().position(|x| *x == p[f]) {
                Some(k) => nodo = t.hnodo[a + k] as usize,
                None => break,
            }
            f += 1;
        }
    }
    let mut k = 0;
    let mut f = n;
    while f > 0 {
        salida[k] = atras_id[f];
        k += 1;
        f = atras_i[f] as usize;
    }
    salida[..k].reverse();
    k
}

fn kernel_de(copia: Copia) -> Option<Kernel> {
    match copia {
        #[cfg(feature = "c")]
        Copia::C => Some(cosxamix_viterbi_c),
        #[cfg(feature = "zig")]
        Copia::Zig => Some(cosxamix_viterbi_zig),
        #[cfg(feature = "ada")]
        Copia::Ada => Some(viterbi_ada),
        _ => None,
    }
}

/// Parte `p` con una copia del trie y agrega los tokens a `salida`. `Hash`
/// no es de este módulo: el que llama usa el de `Unigram`.
pub fn segmentar_con(copia: Copia, t: &Trie, p: &[u8], e: &mut Espacio, salida: &mut Vec<u32>) {
    let n = p.len();
    if n == 0 {
        return;
    }
    e.preparar(n);
    let k = kernel_de(copia).map(|k| {
        let tc = t.para_c();
        // SAFETY: `preparar` dejó `n + 1` lugares en `mejor` y los de atrás,
        // y `n` en la salida (cada token cubre al menos un byte); el trie
        // vive mientras dura la llamada, y sus índices salen de `nuevo`.
        unsafe {
            k(
                &tc,
                p.as_ptr(),
                n,
                e.mejor.as_mut_ptr(),
                e.atras_i.as_mut_ptr(),
                e.atras_id.as_mut_ptr(),
                e.salida.as_mut_ptr(),
            )
        }
    });
    // Ada devuelve `usize::MAX` con un trie roto; uno armado por `nuevo`
    // nunca lo está.
    let k = match k {
        Some(k) if k <= n => k,
        _ => segmentar_rust(
            t,
            p,
            &mut e.mejor,
            &mut e.atras_i,
            &mut e.atras_id,
            &mut e.salida,
        ),
    };
    salida.extend_from_slice(&e.salida[..k]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unigram::Unigram;

    /// Todas las copias dan los mismos tokens que el Viterbi de hash: con
    /// texto que el entrenamiento no vio, con acentos, y con bytes al azar
    /// (que no son UTF-8).
    #[test]
    fn todas_las_copias_dan_lo_mismo_que_el_de_hash() {
        let entreno = "la casa de la colina, la casita del cerro y las casas \
            de las colinas; el cerrito, la cerrada y el casamiento de la casera. "
            .repeat(30);
        let u = Unigram::entrenar(&entreno, 320);
        let t = u.trie();
        let prueba = "El casamiento en la cerrería: ¿colinas o cerros? Ñandú, \
            camión, 12345 y emojis 🙂🙃 en una casa casi casera.";
        let referencia = u.codificar_con(Copia::Hash, &t, prueba);
        assert_eq!(u.decodificar(&referencia).unwrap(), prueba);
        for copia in disponibles() {
            assert_eq!(u.codificar_con(copia, &t, prueba), referencia, "{copia:?}");
        }
        let mut x = 7u64;
        let bytes: Vec<u8> = (0..5000)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                (x >> 56) as u8
            })
            .collect();
        let referencia = u.codificar_bytes(&bytes);
        for copia in disponibles().into_iter().filter(|c| *c != Copia::Hash) {
            let mut e = Espacio::default();
            let mut v = Vec::new();
            segmentar_con(copia, &t, &bytes, &mut e, &mut v);
            assert_eq!(v, referencia, "{copia:?}, bytes al azar");
        }
    }

    /// Con el trie roto —hijos que apuntan a nodos que no existen, rangos
    /// fuera de `hbyte`, piezas fuera del vocabulario—, la copia de Ada lo
    /// detecta y devuelve `usize::MAX` sin leer fuera de nada; las otras
    /// confían en `nuevo` y no se prueban así.
    #[cfg(feature = "ada")]
    #[test]
    fn ada_detecta_un_trie_roto() {
        let u = Unigram::entrenar(&"la casa de la colina y las casas. ".repeat(40), 300);
        let sano = u.trie();
        let texto = b"la casa de las colinas";
        type Rotura = Box<dyn Fn(&mut Trie)>;
        let romper: Vec<Rotura> = vec![
            Box::new(|t| t.hnodo.iter_mut().for_each(|x| *x = u32::MAX - 1)),
            Box::new(|t| {
                let n = t.desde.len();
                t.desde[n - 1] = u32::MAX;
                t.desde
                    .iter_mut()
                    .skip(1)
                    .for_each(|x| *x = x.saturating_mul(1000));
            }),
            Box::new(|t| {
                t.pieza.iter_mut().for_each(|x| {
                    if *x != NADA {
                        *x += 1_000_000
                    }
                })
            }),
            Box::new(|t| t.raiz.iter_mut().for_each(|x| *x = 99_999_999)),
        ];
        for (i, f) in romper.iter().enumerate() {
            let mut t = sano.clone();
            f(&mut t);
            let tc = t.para_c();
            let mut e = Espacio::default();
            e.preparar(texto.len());
            // SAFETY: los arreglos tienen los largos que dice `tc`.
            let k = unsafe {
                viterbi_ada(
                    &tc,
                    texto.as_ptr(),
                    texto.len(),
                    e.mejor.as_mut_ptr(),
                    e.atras_i.as_mut_ptr(),
                    e.atras_id.as_mut_ptr(),
                    e.salida.as_mut_ptr(),
                )
            };
            assert_eq!(k, usize::MAX, "rotura {i}");
        }
    }
}
