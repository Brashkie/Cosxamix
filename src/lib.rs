//! Cosxamix — runtime de IA que sirve modelos de lenguaje por HTTP.
//!
//! El binario (`src/main.rs`) es una cáscara fina sobre esto. Está partido así
//! para que los tests y los bancos puedan medir los kernels sin levantar un
//! servidor: `benches/kernels.rs` compara backends llamando directamente a
//! `kernels::scalar::dot` y a los demás, y eso no se puede hacer contra un
//! binario.

/// Los registros del servidor, sin `tracing`.
#[macro_use]
pub mod logging;

pub mod engine;
pub mod kernels;
/// Si la máquina está libre antes de medir velocidades.
pub mod machine_load;

/// Lector de GGUF propio. No depende de candle: es el primer ladrillo del
/// motor de inferencia de la casa.
pub mod gguf;

/// Descuantizacion propia de los formatos de GGML, sobre bytes crudos y
/// escribiendo en un buffer que da quien llama.
pub mod quant;

/// Escribir k-quants: Q2_K, Q3_K, Q4_K y Q5_K.
pub mod quant_kquants;

/// Escribir GGUF, que es lo que hace que un modelo propio exista como archivo.
pub mod gguf_write;

/// La familia de modelos propia: define, inicializa y escribe.
pub mod daiss;

/// Tokenizador propio: BPE a nivel de bytes, con entrenamiento.
pub mod tokenizer;

/// Tokenizador unigram: una probabilidad por pieza y Viterbi para partir.
pub mod unigram;

/// El Viterbi del unigram sobre un trie, en Rust, C y Zig.
pub mod viterbi;

/// Leer un `tokenizer.json` de la forma de GPT-2 y Qwen, sin el crate `tokenizers`.
pub mod tokenizer_json;

/// Las clases Unicode de la expresion regular de GPT-2. Generado.
pub mod unicode_classes;

/// El forward de Qwen2 sobre la pila propia, sin candle.
pub mod forward;

/// Pesos como puntos de la red E8, y cuantizar mirando la Hessiana.
pub mod lattice;

/// Diccionarios de 8 dimensiones como lista de puntos, armados o aprendidos.
pub mod codebook;

/// El formato de los dos diccionarios de 12 bits: 3,125 bits por peso, sus
/// diccionarios dentro del archivo y su kernel.
pub mod v12;

/// Elegir el siguiente token: temperatura y top-p, sin candle.
pub mod sampler;

/// Las operaciones del motor propio. Empieza por la multiplicacion de
/// matrices cuantizadas, que es donde se va el 99% del tiempo.
pub mod ops;

/// Varios modelos a la vez, con un presupuesto de memoria.
pub mod engine_manager;

/// El motor propio detrás del trait `Motor`, para el servidor: `forward.rs`
/// y los kernels de `src/kernels/`. Desde la 0.11.0 es el único.
pub mod engine_own;

/// Crear imágenes en la CPU con SD-Turbo y TAESD, para `POST /api/image`: CLIP,
/// el UNet y el decodificador, propios.
pub mod image_gen;

#[cfg(feature = "training")]
pub mod training;
