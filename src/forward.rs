//! El forward de Qwen2 y Qwen3 **sobre la pila propia**, sin candle.
//!
//! Las dos arquitecturas comparten casi todo. Qwen3 cambia tres cosas, y las
//! tres se leen del archivo en vez de suponerse:
//!
//! - q, k y v **sin sesgo**;
//! - una RMSNorm **por cabeza** sobre q y k antes de RoPE (`attn_q_norm`,
//!   `attn_k_norm`), que es lo que estabiliza la atención sin el sesgo;
//! - el ancho de cabeza **no sale de dividir**: en el 4B son 32 cabezas de 128
//!   sobre un `dim` de 2560, no de 80. Lo dice `<arq>.attention.key_length`.
//!
//! Es la fase 3 del motor propio, y el momento en que las piezas de las fases
//! anteriores dejan de ser ejercicios: lector de GGUF, descuantización,
//! `matmul` con despacho automático, RoPE, atención y softmax, todas nuestras,
//! encadenadas hasta producir logits.
//!
//! ## Cómo se verifica
//!
//! Comparando los **logits** contra candle sobre el mismo modelo y el mismo
//! prompt. No el texto generado: dos implementaciones que difieran en el
//! último bit pueden elegir tokens distintos y divergir, y entonces la
//! comparación no dice nada. Los logits sí se comparan número a número.
//!
//! ## Lo que no hace
//!
//! No muestrea ni genera: devuelve los logits del último token y ahí termina.
//! Elegir el siguiente token es otra cosa y ya existe más arriba.
//!
//! Los pesos se leen **mapeados y sin copiar** con [`crate::gguf::Pesos`], así
//! que el pico de memoria es el de las activaciones y no el del modelo.

use std::path::{Path, PathBuf};

use crate::gguf::{Gguf, InfoTensor, Pesos, TipoGgml};
use crate::ops;

type Resultado<T> = Result<T, String>;

/// De a cuántos valores se aplica SiLU en su sitio: lo que entra en L1 junto
/// con el tramo de `gate`.
const TRAMO_SILU: usize = 1024;

/// Desde cuántos tokens por tanda la atención pasa el caché de la capa a f32
/// una vez en vez de leerlo en f16: con muchos tokens nuevos cada clave se lee
/// muchas veces, y convertirla cada vez costaría más que convertirla una.
const ATENCION_F32_DESDE: usize = 16;

/// Una proyección para [`Modelo::proyectar_varias`]: los pesos, el sesgo si
/// lo hay, y dónde va el resultado.
type Proyeccion<'a> = (&'a Peso, Option<&'a Vec<f32>>, &'a mut Vec<f32>);

/// Qué entrada de una capa ve un [`Observador`]: lo que multiplica cada matriz.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Entrada {
    /// La entrada normalizada de q, k y v.
    Atencion,
    /// La salida de la atención, entrada de `attn_output`.
    SalidaAtencion,
    /// La entrada normalizada de gate y up.
    Ffn,
    /// `silu(gate) · up`, entrada de `ffn_down`.
    Down,
}

/// Ve las entradas de cada matriz de cada capa (`t × ancho`, por token). Si
/// devuelve `false` el forward se corta ahí y devuelve logits vacíos: sirve
/// para no calcular las capas que siguen a la que se quiere observar.
///
/// Es lo que necesita la cuantización con la Hessiana (`X^T X` de cada
/// entrada, `examples/measure_lattice.rs`).
pub type Observador<'a> = &'a mut dyn FnMut(usize, Entrada, &[f32]) -> bool;

/// Los buffers de una pasada, reusados por todas las capas.
struct Buffers {
    xn: Vec<f32>,
    peso: Vec<f32>,
    sesgo_q: Vec<f32>,
    sesgo_k: Vec<f32>,
    sesgo_v: Vec<f32>,
    q: Vec<f32>,
    kk: Vec<f32>,
    vv: Vec<f32>,
    att: Vec<f32>,
    proy: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    tramo_silu: Vec<f32>,
    /// El caché de la capa en f32, para la atención.
    k32: Vec<f32>,
    v32: Vec<f32>,
}

impl Buffers {
    fn nuevos(cfg: &Config, t: usize) -> Self {
        Self {
            xn: vec![0f32; t * cfg.dim],
            peso: Vec::new(),
            sesgo_q: Vec::new(),
            sesgo_k: Vec::new(),
            sesgo_v: Vec::new(),
            q: Vec::new(),
            kk: Vec::new(),
            vv: Vec::new(),
            att: vec![0f32; t * cfg.dim_q()],
            proy: Vec::new(),
            gate: Vec::new(),
            up: Vec::new(),
            tramo_silu: vec![0f32; TRAMO_SILU],
            k32: Vec::new(),
            v32: Vec::new(),
        }
    }
}

/// La configuración, leída del archivo.
#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub capas: usize,
    pub dim: usize,
    pub cabezas: usize,
    pub cabezas_kv: usize,
    pub vocab: usize,
    pub contexto: usize,
    pub eps: f32,
    pub rope: f32,
    /// El ancho de cada cabeza de atención. En Qwen2 es `dim / cabezas`; en
    /// Qwen3 lo fija el archivo y puede ser otro.
    pub cabeza: usize,
}

impl Config {
    pub fn dim_cabeza(&self) -> usize {
        self.cabeza
    }

    /// El ancho de q y de la salida de la atención: `cabezas × dim_cabeza`,
    /// que en Qwen3 no es `dim`.
    pub fn dim_q(&self) -> usize {
        self.cabezas * self.cabeza
    }

    pub fn dim_kv(&self) -> usize {
        self.cabezas_kv * self.dim_cabeza()
    }
}

/// El caché de claves y valores de una conversación.
///
/// Crece por tokens. Es lo que hace que el segundo turno no reprocese el
/// primero, y lo que obliga a que la máscara causal use la posición absoluta
/// y no el índice dentro de la tanda.
///
/// **En f16**, la mitad que en f32: en Qwen3-4B (8 cabezas de clave y valor de
/// 128) son 147 KB por token en vez de 294, ~600 MB menos en una charla de
/// 4.000 tokens. Cada capa pasa su tramo a f32 antes de la atención, en un
/// búfer que se reusa entre capas (ver [`Modelo::forward`]). Es lo que hace
/// llama.cpp por defecto.
///
/// **O en Q8_0** (DECISIONES §53): cada fila de una cabeza, en bloques de 32
/// valores en `i8` con una escala en f16, 34 bytes contra 64. Las claves y
/// los valores se eligen por separado ([`FormatoKv`], o `COSXAMIX_KV`); hace
/// falta que la dimensión de la cabeza sea múltiplo de 32, y si no quedan en
/// f16.
pub struct Cache {
    k: Vec<Vec<u16>>,
    v: Vec<Vec<u16>>,
    /// En Q8_0: los bloques de cada capa, fila tras fila.
    kq: Vec<Vec<u8>>,
    vq: Vec<Vec<u8>>,
    q8_k: bool,
    q8_v: bool,
    /// Con las claves en Q8_0: la escala de cada canal de cada capa
    /// (`dim_kv` valores), fijada en el primer prefill. Vacía si no hay.
    ek: Vec<Vec<f32>>,
    /// La dimensión de una cabeza: los pares de RoPE comparten escala.
    dim_cabeza: usize,
    /// Claves (o valores) por token: `cabezas_kv × dim_cabeza`.
    dim_kv: usize,
    largo: usize,
}

/// Si las claves en Q8_0 se equilibran por canal antes de cuantizar
/// (DECISIONES §53). `COSXAMIX_KV_SIN_EQUILIBRIO` lo apaga, para comparar.
fn equilibrar_claves() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var_os("COSXAMIX_KV_SIN_EQUILIBRIO").is_none())
}

/// Cuántos tokens tiene que traer el primer prefill para fijar con ellos la
/// escala por canal de las claves. Con menos, el máximo de cada canal no dice
/// nada: con un solo token, un canal que ahí valía casi cero queda con una
/// escala ínfima, después se dispara y se come la precisión de su bloque (en
/// el 0,5B, KL 1,27 contra 0,11, midiendo de a un token; DECISIONES §61). Ese
/// caché queda sin equilibrar, que es lo que medía 0,0255 en la §53. 16 es el
/// primer prefill más corto que midió la §53.
const TOKENS_PARA_EQUILIBRAR: usize = 16;

/// En qué formato van las claves y los valores del caché.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormatoKv {
    /// Las dos en f16.
    F16,
    /// Las claves en f16 y los valores en Q8_0.
    ValoresQ8,
    /// Las dos en Q8_0.
    Q8,
}

/// El formato del caché cuando nadie pide otro con `COSXAMIX_KV`.
pub const KV_POR_DEFECTO: FormatoKv = FormatoKv::Q8;

/// El formato que pide `COSXAMIX_KV` (`f16`, `q8v` o `q8`), o el de por
/// defecto.
fn formato_kv() -> FormatoKv {
    static F: std::sync::OnceLock<FormatoKv> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("COSXAMIX_KV").ok().as_deref() {
        Some("q8") => FormatoKv::Q8,
        Some("q8v") => FormatoKv::ValoresQ8,
        Some("f16") => FormatoKv::F16,
        _ => KV_POR_DEFECTO,
    })
}

impl Cache {
    pub fn nuevo(cfg: &Config) -> Self {
        Self::nuevo_con(cfg, formato_kv())
    }

    /// Con el formato elegido.
    pub fn nuevo_con(cfg: &Config, formato: FormatoKv) -> Self {
        let cabe = cfg.dim_cabeza().is_multiple_of(32);
        Self {
            k: vec![Vec::new(); cfg.capas],
            v: vec![Vec::new(); cfg.capas],
            kq: vec![Vec::new(); cfg.capas],
            vq: vec![Vec::new(); cfg.capas],
            q8_k: cabe && formato == FormatoKv::Q8,
            q8_v: cabe && formato != FormatoKv::F16,
            ek: vec![Vec::new(); cfg.capas],
            dim_cabeza: cfg.dim_cabeza(),
            dim_kv: cfg.dim_kv(),
            largo: 0,
        }
    }

    /// La escala por canal de las claves de una capa, si la hay: la atención
    /// multiplica `q` por ella, porque el caché guarda `k / s` y
    /// `q · k = (q ⊙ s) · (k / s)`.
    fn escala_claves(&self, capa: usize) -> Option<&[f32]> {
        let e = &self.ek[capa];
        (!e.is_empty()).then_some(e.as_slice())
    }

    /// El formato en que quedó (si la cabeza no es múltiplo de 32, f16).
    pub fn formato(&self) -> FormatoKv {
        match (self.q8_k, self.q8_v) {
            (true, _) => FormatoKv::Q8,
            (false, true) => FormatoKv::ValoresQ8,
            _ => FormatoKv::F16,
        }
    }

    /// Una capa de las claves y una de los valores, como las lee la atención.
    fn capas_kv(&self, i: usize) -> (crate::ops::CapaKv<'_>, crate::ops::CapaKv<'_>) {
        use crate::ops::CapaKv;
        let k = if self.q8_k {
            CapaKv::Q8(&self.kq[i])
        } else {
            CapaKv::F16(&self.k[i])
        };
        let v = if self.q8_v {
            CapaKv::Q8(&self.vq[i])
        } else {
            CapaKv::F16(&self.v[i])
        };
        (k, v)
    }

    /// Agrega las claves y los valores de los tokens nuevos de una capa, en
    /// f32 (`tokens × dim_kv`).
    fn agregar(&mut self, capa: usize, k: &[f32], v: &[f32]) -> Resultado<()> {
        use crate::gguf::TipoGgml;
        if self.q8_k {
            // Unos pocos canales de las claves son mucho más grandes que el
            // resto, y en un bloque de 32 le quitan precisión a los demás.
            // Dividir cada canal por su máximo los deja en el mismo rango, y
            // multiplicar `q` por lo mismo deja el producto igual. La escala
            // sale de los tokens del primer prefill y queda fija; los dos
            // canales que RoPE gira juntos (j y j + mitad) comparten la suya.
            // Si el primer prefill es corto, la escala es 1 y queda así: no
            // se puede cambiar después sin rehacer lo que ya se guardó.
            let dim_kv = self.dim_kv;
            if self.ek[capa].is_empty()
                && equilibrar_claves()
                && k.len() < TOKENS_PARA_EQUILIBRAR * dim_kv
            {
                self.ek[capa] = vec![1.0; dim_kv];
            }
            if self.ek[capa].is_empty() && equilibrar_claves() {
                // El máximo de cada canal. Probadas y peores en la KL: la raíz
                // de la media de los cuadrados, y el máximo con un piso en la
                // mediana de la cabeza (DECISIONES §53).
                let mut m = vec![0f32; dim_kv];
                for fila in k.chunks(dim_kv) {
                    for (a, x) in m.iter_mut().zip(fila) {
                        *a = a.max(x.abs());
                    }
                }
                let d = self.dim_cabeza;
                for cabeza in m.chunks_mut(d) {
                    for j in 0..d / 2 {
                        let par = cabeza[j].max(cabeza[j + d / 2]);
                        cabeza[j] = par;
                        cabeza[j + d / 2] = par;
                    }
                    for e in cabeza.iter_mut() {
                        *e = e.max(1e-6);
                    }
                }
                self.ek[capa] = m;
            }
            if let Some(s) = self.escala_claves(capa) {
                let s = s.to_vec();
                let dividida: Vec<f32> = k
                    .chunks(s.len())
                    .flat_map(|fila| fila.iter().zip(&s).map(|(x, e)| x / e))
                    .collect();
                crate::quant::cuantizar_bloques(TipoGgml::Q8_0, &dividida, &mut self.kq[capa])?;
            } else {
                crate::quant::cuantizar_bloques(TipoGgml::Q8_0, k, &mut self.kq[capa])?;
            }
        } else {
            crate::kernels::sgemm::f32_a_f16_agregar(k, &mut self.k[capa]);
        }
        if self.q8_v {
            crate::quant::cuantizar_bloques(TipoGgml::Q8_0, v, &mut self.vq[capa])?;
        } else {
            crate::kernels::sgemm::f32_a_f16_agregar(v, &mut self.v[capa]);
        }
        Ok(())
    }

    /// Cuántos tokens tiene una capa, por lo que ocupa. Es lo que usa
    /// [`Modelo::pasar_capa`], que llena las capas de a una.
    fn tokens_en_capa(&self, capa: usize, dim_kv: usize) -> usize {
        if self.q8_k {
            self.kq[capa].len() / (dim_kv / 32 * 34)
        } else {
            self.k[capa].len() / dim_kv
        }
    }

    pub fn largo(&self) -> usize {
        self.largo
    }

    pub fn limpiar(&mut self) {
        for (k, v) in self.k.iter_mut().zip(self.v.iter_mut()) {
            k.clear();
            v.clear();
        }
        for (k, v) in self.kq.iter_mut().zip(self.vq.iter_mut()) {
            k.clear();
            v.clear();
        }
        for e in &mut self.ek {
            e.clear();
        }
        self.largo = 0;
    }

    /// Se queda con los primeros `n` tokens.
    ///
    /// Es lo que permite reutilizar el prefijo común entre dos prompts: el
    /// segundo mensaje de WinsiBot comparte el *system* con el primero y
    /// después diverge, así que se conserva lo común y se tira el resto. Sin
    /// recortar, la atención miraría tokens que ya no están en el prompt.
    ///
    /// Cada capa guarda `largo * dim_kv` valores, así que el ancho por token
    /// sale de dividir.
    pub fn truncar(&mut self, n: usize) {
        if n >= self.largo {
            return;
        }
        // Cada vector con su ancho: con las claves en f16 y los valores en
        // Q8_0, los de claves en Q8_0 están vacíos y no dicen nada del resto.
        let largo = self.largo;
        for x in self.k.iter_mut().chain(self.v.iter_mut()) {
            let ancho = x.len() / largo;
            x.truncate(n * ancho);
        }
        for x in self.kq.iter_mut().chain(self.vq.iter_mut()) {
            let ancho = x.len() / largo;
            x.truncate(n * ancho);
        }
        self.largo = n;
    }

    /// Una copia de los primeros `n` tokens.
    ///
    /// Es lo que deja que una conversación nueva arranque con el prefijo de
    /// otra: el caché de un token depende solo de los tokens anteriores, así
    /// que si dos prompts empiezan igual, ese tramo es el mismo en las dos.
    pub fn prefijo(&self, n: usize) -> Cache {
        let n = n.min(self.largo);
        let largo = self.largo.max(1);
        let corte_u16 = |x: &Vec<u16>| x[..n * (x.len() / largo)].to_vec();
        let corte_u8 = |x: &Vec<u8>| x[..n * (x.len() / largo)].to_vec();
        Cache {
            k: self.k.iter().map(corte_u16).collect(),
            v: self.v.iter().map(corte_u16).collect(),
            kq: self.kq.iter().map(corte_u8).collect(),
            vq: self.vq.iter().map(corte_u8).collect(),
            q8_k: self.q8_k,
            q8_v: self.q8_v,
            ek: self.ek.clone(),
            dim_cabeza: self.dim_cabeza,
            dim_kv: self.dim_kv,
            largo: n,
        }
    }

    /// Lo que ocupa, en bytes.
    pub fn bytes(&self) -> usize {
        self.k
            .iter()
            .chain(&self.v)
            .map(|x| x.len() * 2)
            .sum::<usize>()
            + self.kq.iter().chain(&self.vq).map(Vec::len).sum::<usize>()
    }
}

/// Un tensor del modelo, ya localizado.
struct Peso {
    info: InfoTensor,
}

impl Peso {
    /// `(k, n)` en el orden que pide `matmul`: entradas y salidas.
    fn forma(&self) -> (usize, usize) {
        (self.info.dims[0] as usize, self.info.dims[1] as usize)
    }
}

/// Los pesos de una capa.
struct Capa {
    attn_norm: Peso,
    q: Peso,
    q_bias: Option<Peso>,
    k: Peso,
    k_bias: Option<Peso>,
    v: Peso,
    v_bias: Option<Peso>,
    /// Las normas por cabeza de Qwen3; `None` en Qwen2.
    q_norm: Option<Peso>,
    k_norm: Option<Peso>,
    salida: Peso,
    ffn_norm: Peso,
    gate: Peso,
    up: Peso,
    down: Peso,
}

/// El modelo, listo para hacer forward.
pub struct Modelo {
    pub cfg: Config,
    gguf: Gguf,
    mapa: Pesos,
    ruta: PathBuf,
    capas: Vec<Capa>,
    embd: Peso,
    norma_final: Peso,
    salida: Peso,
    /// La proyección de salida comparte los pesos con los embeddings cuando el
    /// archivo no trae `output.weight`, que es lo que hacen los modelos con
    /// *tied embeddings* —el 0,5B de Qwen2.5 entre ellos—.
    salida_atada: bool,
    forzar_f32: bool,
    /// Tensores reemplazados en memoria, por nombre ([`Modelo::sustituir`]).
    /// Vacío en el uso normal.
    sustitutos: std::collections::HashMap<String, Vec<u8>>,
}

impl Modelo {
    pub fn abrir(ruta: &Path) -> Resultado<Self> {
        let gguf = Gguf::abrir(ruta)?;
        let mapa = Pesos::abrir(&gguf, ruta)?;

        // Los diccionarios de las matrices en v12 vienen en el archivo.
        if let (Some(a), Some(b)) = (
            gguf.tensor(crate::v12::NOMBRES[0]),
            gguf.tensor(crate::v12::NOMBRES[1]),
        ) {
            crate::v12::registrar(crate::v12::Diccionarios::de_bytes_f32(
                mapa.de(a)?,
                mapa.de(b)?,
            )?)?;
        }

        // Las claves llevan el nombre de la arquitectura delante: `qwen2.` o
        // `qwen3.`. Un daiss se escribe como `qwen2`.
        let arq = match gguf
            .metadatos
            .get("general.architecture")
            .and_then(|v| v.texto())
        {
            Some(a @ ("qwen2" | "qwen3")) => a.to_string(),
            Some(otra) => return Err(format!("arquitectura {otra}: se leen qwen2 y qwen3")),
            None => "qwen2".to_string(),
        };
        let entero = |clave: &str| -> Resultado<usize> {
            let clave = format!("{arq}.{clave}");
            gguf.meta_entero(&clave)
                .map(|v| v as usize)
                .ok_or_else(|| format!("falta el metadato {clave}"))
        };
        let dim = entero("embedding_length")?;
        let cabezas = entero("attention.head_count")?;
        let cfg = Config {
            capas: entero("block_count")?,
            dim,
            cabezas,
            cabezas_kv: entero("attention.head_count_kv")?,
            vocab: 0, // se completa con la forma de la tabla
            contexto: entero("context_length")?,
            eps: gguf
                .meta_decimal(&format!("{arq}.attention.layer_norm_rms_epsilon"))
                .unwrap_or(1e-6) as f32,
            rope: gguf
                .meta_decimal(&format!("{arq}.rope.freq_base"))
                .unwrap_or(10_000.0) as f32,
            cabeza: entero("attention.key_length").unwrap_or(dim / cabezas),
        };

        let buscar = |nombre: &str| -> Resultado<Peso> {
            gguf.tensor(nombre)
                .map(|info| Peso { info: info.clone() })
                .ok_or_else(|| format!("falta el tensor {nombre}"))
        };

        let quizas = |nombre: &str| gguf.tensor(nombre).map(|info| Peso { info: info.clone() });

        let embd = buscar("token_embd.weight")?;
        let vocab = embd.info.dims[1] as usize;
        let (salida, salida_atada) = match gguf.tensor("output.weight") {
            Some(info) => (Peso { info: info.clone() }, false),
            None => (
                Peso {
                    info: embd.info.clone(),
                },
                true,
            ),
        };

        let norma_final = buscar("output_norm.weight")?;

        let mut capas = Vec::with_capacity(cfg.capas);
        for i in 0..cfg.capas {
            let p = format!("blk.{i}");
            capas.push(Capa {
                attn_norm: buscar(&format!("{p}.attn_norm.weight"))?,
                q: buscar(&format!("{p}.attn_q.weight"))?,
                q_bias: quizas(&format!("{p}.attn_q.bias")),
                k: buscar(&format!("{p}.attn_k.weight"))?,
                k_bias: quizas(&format!("{p}.attn_k.bias")),
                v: buscar(&format!("{p}.attn_v.weight"))?,
                v_bias: quizas(&format!("{p}.attn_v.bias")),
                q_norm: quizas(&format!("{p}.attn_q_norm.weight")),
                k_norm: quizas(&format!("{p}.attn_k_norm.weight")),
                salida: buscar(&format!("{p}.attn_output.weight"))?,
                ffn_norm: buscar(&format!("{p}.ffn_norm.weight"))?,
                gate: buscar(&format!("{p}.ffn_gate.weight"))?,
                up: buscar(&format!("{p}.ffn_up.weight"))?,
                down: buscar(&format!("{p}.ffn_down.weight"))?,
            });
        }

        Ok(Self {
            cfg: Config { vocab, ..cfg },
            gguf,
            mapa,
            ruta: ruta.to_path_buf(),
            capas,
            embd,
            norma_final,
            salida,
            salida_atada,
            forzar_f32: std::env::var("COSXAMIX_MATMUL").is_ok_and(|v| v == "f32"),
            sustitutos: Default::default(),
        })
    }

    pub fn ruta(&self) -> &Path {
        &self.ruta
    }

    pub fn salida_atada(&self) -> bool {
        self.salida_atada
    }

    /// Cuántos bytes de pesos tiene el modelo, por el archivo.
    pub fn bytes(&self) -> usize {
        self.gguf.tensores.iter().map(|t| t.bytes()).sum()
    }

    fn bytes_de(&self, p: &Peso) -> Resultado<&[u8]> {
        if !self.sustitutos.is_empty() {
            if let Some(b) = self.sustitutos.get(&p.info.nombre) {
                return Ok(b);
            }
        }
        self.mapa.de(&p.info)
    }

    /// Reemplaza en memoria los bytes de un tensor, con el mismo formato y
    /// largo: el forward usa estos en vez de los del archivo. Es lo que deja
    /// calibrar cada capa con las anteriores ya cuantizadas
    /// (`examples/measure_lattice.rs`, DECISIONES §42).
    pub fn sustituir(&mut self, nombre: &str, bytes: Vec<u8>) -> Resultado<()> {
        let info = self
            .gguf
            .tensor(nombre)
            .ok_or_else(|| format!("no hay un tensor {nombre}"))?;
        if bytes.len() != info.bytes() {
            return Err(format!(
                "{nombre}: {} bytes, el tensor tiene {}",
                bytes.len(),
                info.bytes()
            ));
        }
        self.sustitutos.insert(nombre.to_string(), bytes);
        Ok(())
    }

    /// Descuantiza un vector de `f32` —normas y sesgos, que van sin
    /// cuantizar— a un buffer.
    fn vector(&self, p: &Peso, destino: &mut Vec<f32>) -> Resultado<()> {
        let n = p.info.elementos();
        destino.clear();
        destino.resize(n, 0.0);
        crate::quant::descuantizar(p.info.tipo, self.bytes_de(p)?, destino)
    }

    /// Como [`Self::vector`], para lo que no todas las arquitecturas traen:
    /// sin el tensor, `destino` queda vacío y devuelve `false`.
    fn vector_si_hay(&self, p: Option<&Peso>, destino: &mut Vec<f32>) -> Resultado<bool> {
        match p {
            Some(p) => self.vector(p, destino).map(|_| true),
            None => {
                destino.clear();
                Ok(false)
            }
        }
    }

    /// La RMSNorm por cabeza de Qwen3: cada tramo de `dim_cabeza` se normaliza
    /// por separado, con el mismo peso para todas las cabezas.
    fn norma_por_cabeza(
        &self,
        x: &mut [f32],
        p: Option<&Peso>,
        peso: &mut Vec<f32>,
    ) -> Resultado<()> {
        if !self.vector_si_hay(p, peso)? {
            return Ok(());
        }
        let mut tramo = vec![0f32; self.cfg.cabeza];
        for cabeza in x.chunks_mut(self.cfg.cabeza) {
            tramo.copy_from_slice(cabeza);
            crate::kernels::rmsnorm(cabeza, &tramo, peso, self.cfg.eps);
        }
        Ok(())
    }

    /// `destino = x · W^T + sesgo`, con el camino que corresponda.
    fn proyectar(
        &self,
        x: &[f32],
        tokens: usize,
        w: &Peso,
        sesgo: Option<&[f32]>,
        destino: &mut Vec<f32>,
    ) -> Resultado<()> {
        let (k, n) = w.forma();
        destino.clear();
        destino.resize(tokens * n, 0.0);
        let bytes = self.bytes_de(w)?;
        // `COSXAMIX_MATMUL=f32` fuerza el camino que NO cuantiza la entrada.
        // Existe para separar dos cosas que se confunden: si el forward propio
        // se aparta de candle por el error de cuantizar —esperable— o por un
        // error de implementación. Si forzando `f32` se acerca, es lo primero.
        if self.forzar_f32 {
            ops::matmul((tokens, k, n), x, bytes, w.info.tipo, destino)?;
        } else {
            ops::matmul_auto((tokens, k, n), x, bytes, w.info.tipo, destino)?;
        }
        if let Some(b) = sesgo {
            for fila in destino.chunks_mut(n) {
                for (d, s) in fila.iter_mut().zip(b) {
                    *d += s;
                }
            }
        }
        Ok(())
    }

    /// Varias proyecciones del mismo `x` —q, k y v, o gate y up—.
    ///
    /// Con un solo token van en **una** pasada paralela
    /// ([`ops::matmul_varias_una_fila`]): medido dentro del forward, q, k y v
    /// por separado iban a 12 GB/s, porque `attn_k` y `attn_v` son tan chicas
    /// que el costo fijo de cada llamada paralela era casi todo. Con más
    /// tokens, o con `COSXAMIX_MATMUL=f32`, una por una.
    fn proyectar_varias(
        &self,
        x: &[f32],
        tokens: usize,
        trabajos: &mut [Proyeccion<'_>],
    ) -> Resultado<()> {
        // `COSXAMIX_SIN_VARIAS` vuelve a una llamada por matriz, para comparar.
        static VARIAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let varias = *VARIAS.get_or_init(|| std::env::var_os("COSXAMIX_SIN_VARIAS").is_none());
        if tokens != 1 || self.forzar_f32 || !varias {
            for (w, sesgo, destino) in trabajos.iter_mut() {
                self.proyectar(x, tokens, w, sesgo.map(|v| v.as_slice()), destino)?;
            }
            return Ok(());
        }
        let mut pesos = Vec::with_capacity(trabajos.len());
        for (w, _, destino) in trabajos.iter_mut() {
            let (_, n) = w.forma();
            destino.clear();
            destino.resize(n, 0.0);
            pesos.push((self.bytes_de(w)?, w.info.tipo));
        }
        let mut destinos: Vec<&mut [f32]> = trabajos
            .iter_mut()
            .map(|(_, _, d)| d.as_mut_slice())
            .collect();
        ops::matmul_varias_una_fila(x, &pesos, &mut destinos)?;
        for (_, sesgo, destino) in trabajos.iter_mut() {
            if let Some(b) = sesgo {
                for (d, s) in destino.iter_mut().zip(b.iter()) {
                    *d += s;
                }
            }
        }
        Ok(())
    }

    /// Los logits del **último** token de `tokens`.
    ///
    /// `cache` se extiende con los tokens nuevos, así que llamar dos veces
    /// seguidas continúa la secuencia en vez de reempezarla. Eso es lo que
    /// hace que el decode cueste un token y no todo el contexto.
    pub fn forward(&self, tokens: &[u32], cache: &mut Cache) -> Resultado<Vec<f32>> {
        self.forward_con(tokens, cache, None, 1)
    }

    /// Los logits de las **últimas `n`** posiciones de `tokens`, seguidos:
    /// `n × vocab`. Es lo que pide verificar un borrador
    /// ([`Self::generar_especulativo`]): cada posición dice qué token vendría
    /// después de ella.
    pub fn forward_ultimos(
        &self,
        tokens: &[u32],
        cache: &mut Cache,
        n: usize,
    ) -> Resultado<Vec<f32>> {
        if n == 0 || n > tokens.len() {
            return Err(format!("{n} posiciones de {} tokens", tokens.len()));
        }
        self.forward_con(tokens, cache, None, n)
    }

    /// [`Self::forward`] con un [`Observador`] de las entradas de cada capa.
    pub fn forward_observado(
        &self,
        tokens: &[u32],
        cache: &mut Cache,
        obs: Observador<'_>,
    ) -> Resultado<Vec<f32>> {
        self.forward_con(tokens, cache, Some(obs), 1)
    }

    fn forward_con(
        &self,
        tokens: &[u32],
        cache: &mut Cache,
        mut obs: Option<Observador<'_>>,
        ultimos: usize,
    ) -> Resultado<Vec<f32>> {
        // Si el observador corta, el forward termina sin logits.
        let mut ver = |capa: usize, e: Entrada, x: &[f32]| match obs.as_mut() {
            Some(o) => o(capa, e, x),
            None => true,
        };
        if tokens.is_empty() {
            return Err("no hay tokens que procesar".into());
        }
        let cfg = &self.cfg;
        let t = tokens.len();
        let total = cache.largo + t;
        if total > cfg.contexto {
            return Err(format!(
                "{total} tokens pasan el contexto de {}",
                cfg.contexto
            ));
        }

        // ── embeddings ──────────────────────────────────────────────────────
        // La tabla es [dim, vocab]: cada fila es un token y mide `dim`.
        let bytes_embd = self.bytes_de(&self.embd)?;
        let por_bloque = self.embd.info.tipo.valores_por_bloque();
        let bytes_fila = cfg.dim / por_bloque * self.embd.info.tipo.bytes_por_bloque();
        let mut x = vec![0f32; t * cfg.dim];
        for (i, tok) in tokens.iter().enumerate() {
            if *tok as usize >= cfg.vocab {
                return Err(format!("el token {tok} no entra en {} palabras", cfg.vocab));
            }
            let desde = *tok as usize * bytes_fila;
            crate::quant::descuantizar(
                self.embd.info.tipo,
                &bytes_embd[desde..desde + bytes_fila],
                &mut x[i * cfg.dim..(i + 1) * cfg.dim],
            )?;
        }

        // Los senos y cosenos de RoPE de las posiciones de esta tanda, una vez
        // para todas las capas (ver `ops::frecuencias_rope_desde`).
        let (cos, sin) = ops::frecuencias_rope_desde(cfg.dim_cabeza(), cfg.rope, cache.largo, t);

        // Buffers reusados por todas las capas: aca si vale la pena, porque
        // son 36 capas y no una llamada suelta.
        let mut buf = Buffers::nuevos(cfg, t);
        for i in 0..self.capas.len() {
            if !self.capa(i, &mut x, t, total, (&cos, &sin), cache, &mut buf, &mut ver)? {
                return Ok(Vec::new());
            }
        }
        let peso = &mut buf.peso;

        // ── norma final y logits, de los `ultimos` tokens ───────────────────
        self.vector(&self.norma_final, peso)?;
        let mut final_ = vec![0f32; ultimos * cfg.dim];
        for (dst, src) in final_
            .chunks_mut(cfg.dim)
            .zip(x[(t - ultimos) * cfg.dim..].chunks(cfg.dim))
        {
            crate::kernels::rmsnorm(dst, src, peso, cfg.eps);
        }

        let mut logits = Vec::new();
        self.proyectar(&final_, ultimos, &self.salida, None, &mut logits)?;

        cache.largo = total;
        Ok(logits)
    }

    /// Una capa del forward sobre `x` (`t × dim`, el residuo), en su sitio.
    /// Devuelve `false` si el observador cortó.
    #[allow(clippy::too_many_arguments)]
    fn capa(
        &self,
        i: usize,
        x: &mut [f32],
        t: usize,
        total: usize,
        (cos, sin): (&[f32], &[f32]),
        cache: &mut Cache,
        buf: &mut Buffers,
        ver: &mut dyn FnMut(usize, Entrada, &[f32]) -> bool,
    ) -> Resultado<bool> {
        let cfg = &self.cfg;
        let capa = &self.capas[i];
        let dim_cabeza = cfg.dim_cabeza();
        // ── atencion ────────────────────────────────────────────────────
        self.vector(&capa.attn_norm, &mut buf.peso)?;
        for (dst, src) in buf.xn.chunks_mut(cfg.dim).zip(x.chunks(cfg.dim)) {
            crate::kernels::rmsnorm(dst, src, &buf.peso, cfg.eps);
        }
        if !ver(i, Entrada::Atencion, &buf.xn) {
            return Ok(false);
        }

        let hay_q = self.vector_si_hay(capa.q_bias.as_ref(), &mut buf.sesgo_q)?;
        let hay_k = self.vector_si_hay(capa.k_bias.as_ref(), &mut buf.sesgo_k)?;
        let hay_v = self.vector_si_hay(capa.v_bias.as_ref(), &mut buf.sesgo_v)?;
        self.proyectar_varias(
            &buf.xn,
            t,
            &mut [
                (&capa.q, hay_q.then_some(&buf.sesgo_q), &mut buf.q),
                (&capa.k, hay_k.then_some(&buf.sesgo_k), &mut buf.kk),
                (&capa.v, hay_v.then_some(&buf.sesgo_v), &mut buf.vv),
            ],
        )?;
        self.norma_por_cabeza(&mut buf.q, capa.q_norm.as_ref(), &mut buf.peso)?;
        self.norma_por_cabeza(&mut buf.kk, capa.k_norm.as_ref(), &mut buf.peso)?;

        ops::rope(&mut buf.q, (t, cfg.cabezas, dim_cabeza), cos, sin, 0)?;
        ops::rope(&mut buf.kk, (t, cfg.cabezas_kv, dim_cabeza), cos, sin, 0)?;

        cache.agregar(i, &buf.kk, &buf.vv)?;

        let dims = (t, total, cfg.cabezas, cfg.cabezas_kv, dim_cabeza);
        // El caché guarda las claves divididas por su escala por canal: `q`,
        // multiplicada por la misma, da el mismo producto.
        if let Some(s) = cache.escala_claves(i) {
            let por_grupo = cfg.cabezas / cfg.cabezas_kv;
            for fila in buf.q.chunks_mut(cfg.cabezas * dim_cabeza) {
                for (h, cabeza) in fila.chunks_mut(dim_cabeza).enumerate() {
                    let e = &s[(h / por_grupo) * dim_cabeza..][..dim_cabeza];
                    for (x, f) in cabeza.iter_mut().zip(e) {
                        *x *= f;
                    }
                }
            }
        }
        if t < ATENCION_F32_DESDE {
            // El decode: se lee el caché en f16 directo.
            let (k, v) = cache.capas_kv(i);
            ops::atencion_kv(&buf.q, k, v, dims, &mut buf.att)?;
        } else {
            // El prefill: cada clave se lee una vez por token nuevo, así
            // que conviene pasar la capa a f32 una sola vez.
            let n = total * cfg.dim_kv();
            buf.k32.resize(n, 0.0);
            buf.v32.resize(n, 0.0);
            use crate::gguf::TipoGgml;
            if cache.q8_k {
                crate::quant::descuantizar(TipoGgml::Q8_0, &cache.kq[i], &mut buf.k32)?;
            } else {
                crate::kernels::sgemm::f16_a_f32(&cache.k[i], &mut buf.k32);
            }
            if cache.q8_v {
                crate::quant::descuantizar(TipoGgml::Q8_0, &cache.vq[i], &mut buf.v32)?;
            } else {
                crate::kernels::sgemm::f16_a_f32(&cache.v[i], &mut buf.v32);
            }
            ops::atencion(&buf.q, &buf.k32, &buf.v32, dims, &mut buf.att)?;
        }

        if !ver(i, Entrada::SalidaAtencion, &buf.att) {
            return Ok(false);
        }
        self.proyectar(&buf.att, t, &capa.salida, None, &mut buf.proy)?;
        for (a, b) in x.iter_mut().zip(&buf.proy) {
            *a += b;
        }

        // ── FFN ─────────────────────────────────────────────────────────
        self.vector(&capa.ffn_norm, &mut buf.peso)?;
        for (dst, src) in buf.xn.chunks_mut(cfg.dim).zip(x.chunks(cfg.dim)) {
            crate::kernels::rmsnorm(dst, src, &buf.peso, cfg.eps);
        }
        if !ver(i, Entrada::Ffn, &buf.xn) {
            return Ok(false);
        }

        self.proyectar_varias(
            &buf.xn,
            t,
            &mut [
                (&capa.gate, None, &mut buf.gate),
                (&capa.up, None, &mut buf.up),
            ],
        )?;
        // SwiGLU: silu(gate) * up, en su sitio sobre `gate`. Antes iba a un
        // búfer nuevo de `t × ffn` por capa: 14,7 MB con 333 tokens en el
        // 3B, pedidos 36 veces por forward.
        for (g, u) in buf
            .gate
            .chunks_mut(TRAMO_SILU)
            .zip(buf.up.chunks(TRAMO_SILU))
        {
            buf.tramo_silu[..g.len()].copy_from_slice(g);
            crate::kernels::silu(g, &buf.tramo_silu[..g.len()]);
            for (a, b) in g.iter_mut().zip(u) {
                *a *= b;
            }
        }
        if !ver(i, Entrada::Down, &buf.gate) {
            return Ok(false);
        }
        self.proyectar(&buf.gate, t, &capa.down, None, &mut buf.proy)?;
        for (a, b) in x.iter_mut().zip(&buf.proy) {
            *a += b;
        }
        Ok(true)
    }

    /// Los embeddings de `tokens`: el residuo antes de la primera capa.
    pub fn embeber(&self, tokens: &[u32]) -> Resultado<Vec<f32>> {
        let cfg = &self.cfg;
        let bytes_embd = self.bytes_de(&self.embd)?;
        let por_bloque = self.embd.info.tipo.valores_por_bloque();
        let bytes_fila = cfg.dim / por_bloque * self.embd.info.tipo.bytes_por_bloque();
        let mut x = vec![0f32; tokens.len() * cfg.dim];
        for (i, tok) in tokens.iter().enumerate() {
            if *tok as usize >= cfg.vocab {
                return Err(format!("el token {tok} no entra en {} palabras", cfg.vocab));
            }
            let desde = *tok as usize * bytes_fila;
            crate::quant::descuantizar(
                self.embd.info.tipo,
                &bytes_embd[desde..desde + bytes_fila],
                &mut x[i * cfg.dim..(i + 1) * cfg.dim],
            )?;
        }
        Ok(x)
    }

    /// Pasa el residuo `x` (`t × dim`) por la capa `i` sola, con su caché.
    /// Es el forward de a una capa: con él la cuantización con la Hessiana
    /// propaga los estados de calibración capa por capa en vez de correr el
    /// modelo entero para cada una (`examples/measure_lattice.rs`).
    pub fn pasar_capa(
        &self,
        i: usize,
        x: &mut [f32],
        cache: &mut Cache,
        obs: Option<Observador<'_>>,
    ) -> Resultado<bool> {
        let cfg = &self.cfg;
        let t = x.len() / cfg.dim;
        let antes = cache.tokens_en_capa(i, cfg.dim_kv());
        let total = antes + t;
        if t == 0 || total > cfg.contexto {
            return Err(format!("{total} tokens: fuera del contexto"));
        }
        let (cos, sin) = ops::frecuencias_rope_desde(cfg.dim_cabeza(), cfg.rope, antes, t);
        let mut buf = Buffers::nuevos(cfg, t);
        let mut siempre = |_: usize, _: Entrada, _: &[f32]| true;
        let ver: &mut dyn FnMut(usize, Entrada, &[f32]) -> bool = match obs {
            Some(o) => o,
            None => &mut siempre,
        };
        self.capa(i, x, t, total, (&cos, &sin), cache, &mut buf, ver)
    }

    /// Quita lo que puso [`Self::sustituir`].
    pub fn quitar_sustitutos(&mut self) {
        self.sustitutos.clear();
    }
}

impl Modelo {
    /// El token de fin de texto, del archivo.
    ///
    /// En los Qwen2.5 de chat es `<|im_end|>`, 151645, que es donde el motor
    /// de candle también para. Se lee de `tokenizer.ggml.eos_token_id` en vez
    /// de fijarlo, porque un daiss con tokenizador propio tiene otro.
    pub fn fin(&self) -> Option<u32> {
        self.gguf
            .meta_entero("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32)
    }

    /// Genera hasta `max` tokens a continuación de `prompt`.
    ///
    /// Llama a `al_token` con cada token apenas sale, que es lo que permite
    /// mandarlo en streaming. Si devuelve `false` se para en el acto: es el
    /// caso del cliente que cerró la conexión, y seguir generando para nadie
    /// es tirar segundos de CPU.
    ///
    /// Para también en el token de fin —que no se devuelve— y antes de pasarse
    /// del contexto, donde el forward fallaría.
    ///
    /// El prompt se procesa entero de una vez y después va de a un token: el
    /// prefill aprovecha el lote, que es donde la matmul propia le gana a
    /// candle, y el decode no tiene lote que aprovechar.
    pub fn generar(
        &self,
        prompt: &[u32],
        max: usize,
        muestreador: &mut crate::sampler::Muestreador,
        cache: &mut Cache,
        mut al_token: impl FnMut(u32) -> bool,
    ) -> Resultado<Vec<u32>> {
        let fin = self.fin();
        let mut salida = Vec::with_capacity(max);
        let mut logits = self.forward(prompt, cache)?;
        for _ in 0..max {
            let t = muestreador.elegir(&logits);
            if Some(t) == fin {
                break;
            }
            salida.push(t);
            if !al_token(t) {
                break;
            }
            // El último no pasa por `forward`: sus logits no se usarían, y
            // eran ~70 ms tirados por respuesta en el 3B (DECISIONES §52).
            if cache.largo() >= self.cfg.contexto || salida.len() >= max {
                break;
            }
            logits = self.forward(&[t], cache)?;
        }
        Ok(salida)
    }

    /// [`Self::generar`] en voraz con un **borrador** (DECISIONES §50): un
    /// modelo chico con el mismo vocabulario propone `k` tokens, y este los
    /// verifica todos en **un** forward de `k + 1` posiciones. Se acepta el
    /// prefijo que coincide con el máximo de este modelo, más el token que
    /// este elige en la primera posición que no coincide —o después del
    /// último, si coinciden todos—. Así cada ronda avanza entre 1 y `k + 1`
    /// tokens, y la salida es la del voraz sin borrador: el borrador solo
    /// decide cuántos se confirman por forward, nunca cuáles.
    ///
    /// `cache` y `cache_borrador` empiezan vacías o con el mismo prefijo
    /// (cada una del modelo que corresponde). Devuelve los tokens y la
    /// [`Especulacion`] de la corrida.
    #[allow(clippy::too_many_arguments)]
    pub fn generar_especulativo(
        &self,
        borrador: &Modelo,
        prompt: &[u32],
        max: usize,
        k: usize,
        cache: &mut Cache,
        cache_borrador: &mut Cache,
        mut al_token: impl FnMut(u32) -> bool,
    ) -> Resultado<(Vec<u32>, Especulacion)> {
        use crate::sampler::argmax;
        use std::time::Instant;
        let mut e = Especulacion::default();
        if k == 0 {
            return Err("k tiene que ser al menos 1".into());
        }
        // Más, y verificar podría no dar lo mismo que de a uno.
        let k = k.min(MAX_BORRADOR);
        if borrador.cfg.vocab != self.cfg.vocab {
            return Err(format!(
                "el borrador tiene {} palabras y el modelo {}",
                borrador.cfg.vocab, self.cfg.vocab
            ));
        }
        let fin = self.fin();
        let mut salida = Vec::with_capacity(max);
        // El prompt va al borrador junto con el primer token, en la ronda.
        let mut pendientes: Vec<u32> = prompt.to_vec();
        let t0 = Instant::now();
        let mut siguiente = argmax(&self.forward(prompt, cache)?);
        e.ms_prefill = t0.elapsed().as_secs_f64() * 1e3;
        'rondas: loop {
            // `siguiente` ya es del modelo grande: se emite.
            if Some(siguiente) == fin || salida.len() >= max {
                break;
            }
            salida.push(siguiente);
            if !al_token(siguiente) || salida.len() >= max {
                break;
            }
            let k = k.min(self.cfg.contexto.saturating_sub(cache.largo() + 2));
            if k == 0 {
                break;
            }

            // El borrador: lo pendiente y `siguiente` de una vez, y después de
            // a un token.
            let t0 = Instant::now();
            pendientes.push(siguiente);
            let base_b = cache_borrador.largo() + pendientes.len();
            let mut d = Vec::with_capacity(k);
            d.push(argmax(&borrador.forward(&pendientes, cache_borrador)?));
            pendientes.clear();
            while d.len() < k {
                let ultimo = *d.last().expect("hay uno");
                d.push(argmax(&borrador.forward(&[ultimo], cache_borrador)?));
            }

            e.ms_borrador += t0.elapsed().as_secs_f64() * 1e3;

            // La verificación: `siguiente` y los `k` del borrador.
            let t0 = Instant::now();
            let base = cache.largo();
            let mut bloque = Vec::with_capacity(k + 1);
            bloque.push(siguiente);
            bloque.extend_from_slice(&d);
            let l = self.forward_ultimos(&bloque, cache, k + 1)?;
            let vocab = self.cfg.vocab;
            let elegido = |i: usize| argmax(&l[i * vocab..(i + 1) * vocab]);
            let mut j = 0;
            while j < k && elegido(j) == d[j] {
                j += 1;
            }
            e.rondas += 1;
            e.propuestos += k;
            e.aceptados += j;

            // Las cachés, a lo confirmado: `siguiente` y `d[..j]`.
            cache.truncar(base + 1 + j);
            if j < k {
                cache_borrador.truncar(base_b + j);
            } else {
                // El borrador nunca vio el último que propuso.
                pendientes.push(d[k - 1]);
            }
            e.ms_verificar += t0.elapsed().as_secs_f64() * 1e3;
            for &t in &d[..j] {
                if Some(t) == fin || salida.len() >= max {
                    break 'rondas;
                }
                salida.push(t);
                if !al_token(t) {
                    break 'rondas;
                }
            }
            siguiente = elegido(j);
        }
        Ok((salida, e))
    }
}

impl Modelo {
    /// La especulativa con **n-gramas del mismo texto** de borrador
    /// (DECISIONES §51): sin otro modelo, sin RAM extra. Si el final del texto
    /// (3 tokens, si no 2) ya apareció antes —en el prompt o en lo generado—,
    /// se proponen hasta `k` de los tokens que lo siguieron y se verifican en
    /// un forward de hasta `k + 1` posiciones; si no apareció, es un token
    /// común.
    ///
    /// Con [`crate::sampler::Muestreador::voraz`] la respuesta es la del
    /// voraz, token por token. Con temperatura, cada propuesto se acepta con
    /// [`crate::sampler::Muestreador::elegir_con_borrador`] y la respuesta
    /// sale con la misma distribución que con [`Self::generar`] y el mismo
    /// muestreador (DECISIONES §52), aunque no los mismos tokens: el azar se
    /// usa en otro orden.
    ///
    /// `k` se limita a [`MAX_BORRADOR`]: hasta ahí verificar da lo mismo bit
    /// a bit que generar de a uno.
    #[allow(clippy::too_many_arguments)]
    pub fn generar_con_ngramas(
        &self,
        prompt: &[u32],
        max: usize,
        k: usize,
        muestreador: &mut crate::sampler::Muestreador,
        cache: &mut Cache,
        al_token: impl FnMut(u32) -> bool,
    ) -> Resultado<(Vec<u32>, Especulacion)> {
        let t0 = std::time::Instant::now();
        let logits = self.forward(prompt, cache)?;
        let ms_prefill = t0.elapsed().as_secs_f64() * 1e3;
        let fines: Vec<u32> = self.fin().into_iter().collect();
        let (salida, mut e) = self.continuar_con_ngramas(
            prompt,
            &logits,
            max,
            k,
            muestreador,
            cache,
            &fines,
            al_token,
        )?;
        e.ms_prefill = ms_prefill;
        Ok((salida, e))
    }

    /// [`Self::generar_con_ngramas`] desde un prefill ya hecho: `previo` es lo
    /// que `cache` ya contiene y `logits`, los de su última posición. Para en
    /// cualquiera de `fines`, que no se devuelve. Es lo que usa el motor, que
    /// hace el prefill con la caché de la sesión y para en dos tokens.
    ///
    /// Al terminar, `cache` contiene a lo sumo `previo` más lo devuelto: si se
    /// corta a mitad de un borrador aceptado, lo que no se devolvió sale de la
    /// caché, y la sesión que se guarde con ella queda coherente.
    ///
    /// **Solo verifica mientras convenga** (DECISIONES §52). Verificar cuesta
    /// ~1,25 tokens, así que con un borrador que acierta menos del ~25% se
    /// pierde: en una explicación libre sin repeticiones, 7% más lento. Cada
    /// propuesta se compara con el token que de verdad salió —se haya
    /// verificado o no, así que medir no cuesta nada— y un promedio móvil
    /// (desde 0,5, con peso 0,2 para la última) decide: por debajo de
    /// [`UMBRAL_NGRAMAS`], la propuesta no se verifica y el token sale de a
    /// uno. Con muestreo la comparación tiene la misma esperanza que la
    /// aceptación: el propuesto sale con probabilidad `p` en los dos casos.
    #[allow(clippy::too_many_arguments)]
    pub fn continuar_con_ngramas(
        &self,
        previo: &[u32],
        logits: &[f32],
        max: usize,
        k: usize,
        muestreador: &mut crate::sampler::Muestreador,
        cache: &mut Cache,
        fines: &[u32],
        mut al_token: impl FnMut(u32) -> bool,
    ) -> Resultado<(Vec<u32>, Especulacion)> {
        use std::time::Instant;
        let k = k.clamp(1, MAX_BORRADOR);
        let mut e = Especulacion::default();
        let mut texto = previo.to_vec();
        let mut salida = Vec::with_capacity(max);
        let mut siguiente = muestreador.elegir(logits);
        let mut acierto = 0.5f32;
        'rondas: loop {
            if fines.contains(&siguiente) || salida.len() >= max {
                break;
            }
            salida.push(siguiente);
            texto.push(siguiente);
            if !al_token(siguiente) || salida.len() >= max {
                break;
            }
            let libre = self.cfg.contexto.saturating_sub(cache.largo() + 2);
            if libre == 0 {
                break;
            }
            let t0 = Instant::now();
            let d = proponer_ngrama(&texto, k.min(libre));
            e.ms_borrador += t0.elapsed().as_secs_f64() * 1e3;

            let t0 = Instant::now();
            if d.is_empty() || acierto < UMBRAL_NGRAMAS {
                siguiente = muestreador.elegir(&self.forward(&[siguiente], cache)?);
                if let Some(&p) = d.first() {
                    acierto = 0.8 * acierto + 0.2 * f32::from(u8::from(siguiente == p));
                    e.no_verificados += 1;
                }
                e.ms_solo += t0.elapsed().as_secs_f64() * 1e3;
                e.solos += 1;
                continue;
            }
            let base = cache.largo();
            let mut bloque = Vec::with_capacity(d.len() + 1);
            bloque.push(siguiente);
            bloque.extend_from_slice(&d);
            let l = self.forward_ultimos(&bloque, cache, d.len() + 1)?;
            let vocab = self.cfg.vocab;
            let fila = |i: usize| &l[i * vocab..(i + 1) * vocab];
            // Cada propuesto se acepta o no; el primero que no, se reemplaza
            // por lo que el muestreador eligió en su lugar. Si se aceptan
            // todos, el siguiente sale de la última posición.
            let mut j = 0;
            let mut despues = None;
            while j < d.len() {
                let (t, ok) = muestreador.elegir_con_borrador(fila(j), d[j]);
                if !ok {
                    despues = Some(t);
                    break;
                }
                j += 1;
            }
            let despues = match despues {
                Some(t) => t,
                None => muestreador.elegir(fila(j)),
            };
            cache.truncar(base + 1 + j);
            acierto = 0.8 * acierto + 0.2 * f32::from(u8::from(j > 0));
            e.rondas += 1;
            e.propuestos += d.len();
            e.aceptados += j;
            e.ms_verificar += t0.elapsed().as_secs_f64() * 1e3;
            for &t in &d[..j] {
                if fines.contains(&t) || salida.len() >= max {
                    break 'rondas;
                }
                salida.push(t);
                texto.push(t);
                if !al_token(t) {
                    break 'rondas;
                }
            }
            siguiente = despues;
        }
        // Si se cortó a mitad de un borrador aceptado, la caché tiene tokens
        // que no se devolvieron.
        cache.truncar(texto.len());
        Ok((salida, e))
    }
}

/// Por debajo de qué acierto estimado los n-gramas dejan de verificarse
/// ([`Modelo::continuar_con_ngramas`]): verificar 2 posiciones cuesta ~1,25
/// tokens, el empate está en ~25%, y el margen es para el ruido del promedio.
pub const UMBRAL_NGRAMAS: f32 = 0.35;

/// Cuántos tokens propone como mucho un borrador: verificar son hasta 4
/// filas, y hasta ahí **todos** los formatos van por el kernel fusionado y
/// dan lo mismo bit a bit que de a una (DECISIONES §50 y §51). Con 7, las
/// matrices Q5_K del Q3_K_M pasaban al camino con buffer desde 5 filas y 8
/// de 16 respuestas se desviaban del voraz.
pub const MAX_BORRADOR: usize = 3;

/// Los hasta `k` tokens que siguieron a la última aparición anterior del
/// final de `texto` (3 tokens, si no 2). Vacío si no apareció.
pub fn proponer_ngrama(texto: &[u32], k: usize) -> Vec<u32> {
    for n in [3, 2] {
        if texto.len() <= n {
            continue;
        }
        let fin = &texto[texto.len() - n..];
        // De atrás para adelante: lo más reciente se parece más a lo que sigue.
        for i in (0..texto.len() - n).rev() {
            if &texto[i..i + n] == fin {
                let desde = i + n;
                let hasta = (desde + k).min(texto.len());
                return texto[desde..hasta].to_vec();
            }
        }
    }
    Vec::new()
}

/// Lo que pasó en una corrida de [`Modelo::generar_especulativo`].
#[derive(Debug, Default, Clone, Copy)]
pub struct Especulacion {
    /// Rondas de borrador y verificación.
    pub rondas: usize,
    /// Tokens que propuso el borrador, y cuántos de ellos se aceptaron.
    pub propuestos: usize,
    pub aceptados: usize,
    /// Milisegundos: el prefill del modelo grande; el borrador, con su
    /// prefill; y la verificación, con elegir y recortar las cachés.
    pub ms_prefill: f64,
    pub ms_borrador: f64,
    pub ms_verificar: f64,
    /// Con n-gramas: los tokens que fueron sin borrador, porque el final del
    /// texto no había aparecido antes, y cuánto tardaron.
    pub solos: usize,
    pub ms_solo: f64,
    /// Con n-gramas: las propuestas que no se verificaron porque el acierto
    /// estimado estaba bajo el umbral.
    pub no_verificados: usize,
}

/// Dimensiones del caché por token, que es lo que decide cuánto contexto
/// entra en memoria.
pub fn bytes_de_cache_por_token(cfg: &Config) -> usize {
    // Claves y valores, cada uno en su formato por defecto: Q8_0 son 34
    // bytes por cada 32 valores, si la cabeza es múltiplo de 32; f16, 2 por
    // valor.
    let (f16, q8) = (cfg.dim_kv() * 2, cfg.dim_kv() / 32 * 34);
    let cabe = cfg.dim_cabeza().is_multiple_of(32);
    let (k, v) = match KV_POR_DEFECTO {
        FormatoKv::Q8 if cabe => (q8, q8),
        FormatoKv::ValoresQ8 if cabe => (f16, q8),
        _ => (f16, f16),
    };
    cfg.capas * (k + v)
}

/// El tipo de los pesos del modelo, para informar.
pub fn tipo_dominante(g: &Gguf) -> TipoGgml {
    let mut cuenta: std::collections::HashMap<TipoGgml, usize> = Default::default();
    for t in &g.tensores {
        *cuenta.entry(t.tipo).or_insert(0) += t.bytes();
    }
    cuenta
        .into_iter()
        .max_by_key(|(_, b)| *b)
        .map(|(t, _)| t)
        .unwrap_or(TipoGgml::F32)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// El prefijo es una copia: los primeros `n` tokens de cada capa, sin
    /// tocar el original, y lo mismo que truncar.
    /// Con las claves en f16 y los valores en Q8_0, truncar y copiar el
    /// prefijo recortan cada mitad con su ancho (DECISIONES §53). Recortar los
    /// valores con el ancho de las claves en Q8_0 —vacías— los borraba.
    #[test]
    fn truncar_respeta_el_formato_de_cada_mitad() {
        // 4 tokens: claves de 3 valores en f16, valores de 34 bytes en Q8_0.
        let mut c = Cache {
            k: vec![(0..12).collect(); 2],
            v: vec![Vec::new(); 2],
            kq: vec![Vec::new(); 2],
            vq: vec![(0..136).map(|i| i as u8).collect(); 2],
            q8_k: false,
            q8_v: true,
            ek: vec![Vec::new(); 2],
            dim_cabeza: 3,
            dim_kv: 3,
            largo: 4,
        };
        let p = c.prefijo(3);
        c.truncar(3);
        assert_eq!(c.k[0].len(), 9);
        assert_eq!(c.vq[1].len(), 102);
        assert_eq!((&c.k, &c.vq), (&p.k, &p.vq));
    }

    /// Un primer prefill de un token no fija la escala de las claves con su
    /// máximo (DECISIONES §61): la deja en 1. Con 16 tokens, sí.
    #[test]
    fn un_prefill_corto_no_equilibra_las_claves() {
        let nuevo = || Cache {
            k: vec![Vec::new()],
            v: vec![Vec::new()],
            kq: vec![Vec::new()],
            vq: vec![Vec::new()],
            q8_k: true,
            q8_v: true,
            ek: vec![Vec::new()],
            dim_cabeza: 32,
            dim_kv: 32,
            largo: 0,
        };
        let fila =
            |t: usize| -> Vec<f32> { (0..32).map(|j| ((t * 7 + j) % 11) as f32 - 5.0).collect() };
        let mut corto = nuevo();
        corto.agregar(0, &fila(0), &fila(0)).unwrap();
        assert_eq!(corto.escala_claves(0), Some(&[1.0f32; 32][..]));
        // Lo que llega después no la cambia.
        let resto: Vec<f32> = (1..20).flat_map(fila).collect();
        corto.agregar(0, &resto, &resto).unwrap();
        assert_eq!(corto.escala_claves(0), Some(&[1.0f32; 32][..]));

        let mut largo = nuevo();
        let todo: Vec<f32> = (0..16).flat_map(fila).collect();
        largo.agregar(0, &todo, &todo).unwrap();
        assert!(largo.escala_claves(0).unwrap().iter().any(|e| *e != 1.0));
    }

    #[test]
    fn el_ngrama_propone_lo_que_siguio_la_ultima_vez() {
        // "1 2 3 9 9 1 2 3 7 8 . 1 2 3": la última vez que apareció 1 2 3
        // siguió 7 8 .; con k = 2, 7 8.
        let t = [1, 2, 3, 9, 9, 1, 2, 3, 7, 8, 0, 1, 2, 3];
        assert_eq!(proponer_ngrama(&t, 2), [7, 8]);
        assert_eq!(proponer_ngrama(&t, 9), [7, 8, 0, 1, 2, 3]);
        // El final 4 2 3 no apareció antes; 2 3 sí, y siguió 9.
        assert_eq!(proponer_ngrama(&[2, 3, 9, 4, 2, 3], 1), [9]);
        assert!(proponer_ngrama(&[1, 2, 3, 4], 3).is_empty());
        assert!(proponer_ngrama(&[1], 3).is_empty());
    }

    #[test]
    fn el_prefijo_copia_los_primeros_tokens_de_cada_capa() {
        // Dos capas, 4 tokens de 3 valores cada uno.
        let mut c = Cache {
            k: vec![(0..12).collect(); 2],
            v: vec![(100..112).collect(); 2],
            kq: vec![Vec::new(); 2],
            vq: vec![Vec::new(); 2],
            q8_k: false,
            q8_v: false,
            ek: vec![Vec::new(); 2],
            dim_cabeza: 3,
            dim_kv: 3,
            largo: 4,
        };
        let p = c.prefijo(2);
        assert_eq!(p.largo(), 2);
        assert_eq!(p.k[1], [0, 1, 2, 3, 4, 5]);
        assert_eq!(p.v[0], [100, 101, 102, 103, 104, 105]);
        assert_eq!(c.largo(), 4, "el original no se toca");
        assert_eq!(c.prefijo(10).largo(), 4, "pedir de más no rompe");
        c.truncar(2);
        assert_eq!((c.k, c.v), (p.k, p.v));
    }
}
