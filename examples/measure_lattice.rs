//! Etapa 12 del ROADMAP: ¿la red E8 cuantiza mejor que los k-quants a 2 bits
//! por peso? Las cuentas están en `cosxamix::lattice`.
//!
//! Sobre matrices reales en F16 (sin cuantizar: medir sobre un modelo que ya
//! viene en Q3_K favorece a cualquier esquema parecido a Q3_K), se compara el
//! error relativo `‖W − Ŵ‖² / ‖W‖²` de Q2_K, Q3_K, Q4_K, E8 y E8 girado
//! (DECISIONES §40):
//!
//!     cargo run --release --example measure_lattice
//!     cargo run --release --example measure_lattice -- modelo-f16.gguf
//!
//! Y el modelo entero, que es lo que decide:
//!
//!     measure_lattice -- simular origen-f16.gguf destino.gguf (e8|e8h|e8hs|e8hm|e8hsm|e8r3hsm|e8r4hsm|v12hs|v12hsm|q2k|q3k|q4k)
//!     measure_lattice -- kl original.gguf otro.gguf [otro2.gguf ...] [--largo]
//!     measure_lattice -- conversar origen-f16.gguf modelos/corpus/chat.txt
//!     measure_lattice -- mezclar base.gguf otro.gguf destino.gguf ffn_up [attn_v ...]
//!     measure_lattice -- empaquetar origen-f16.gguf base.gguf destino.gguf
//!
//! `empaquetar` escribe el archivo de verdad en v12 (DECISIONES §66): las
//! matrices de las capas como `v12hsm` pero guardadas en 3,125 bits, y lo
//! demás copiado de `base` (el mismo modelo, p. ej. su Q3_K_M).
//!
//! `simular` escribe una copia en F16 donde cada matriz de las capas pasó por
//! el esquema y volvió: el motor la corre tal cual, sin kernel nuevo, y se
//! puede medir la inteligencia que le queda (batería de `compare_models
//! -- --e8`). Los embeddings quedan en F16 en todos, para comparar parejo.
//!
//! `e8h` es E8 girado **mirando la Hessiana** (DECISIONES §42): corre el
//! modelo original sobre un texto de calibración, suma `Xᵀ X` de la entrada
//! de cada matriz, y cuantiza compensando el error de cada grupo en los que
//! faltan. Por cada matriz imprime el error de la salida de la capa; con
//! `COSXAMIX_DIAGNOSTICO=1`, también el de E8 sin la Hessiana, para comparar
//! (cuesta casi lo mismo que cuantizar, DECISIONES §63). Al final, los
//! segundos de cada fase. `COSXAMIX_CALIBRACION` es cuántos trozos de 512 tokens usa
//! (8 por defecto). Con `COSXAMIX_CHAT=archivo`, la mitad de los trozos sale
//! de ese archivo: las conversaciones que escribe `conversar`, donde el mismo
//! modelo contesta preguntas variadas con la plantilla de chat (§44).
//!
//! `e8hs` es lo mismo **en secuencia**: cada capa se calibra con las
//! anteriores ya cuantizadas (`Modelo::sustituir`), así que compensa también
//! el error que le llega de ellas.
//!
//! Con una `m` al final (`e8hm`, `e8hsm`), el punto de E8 de cada grupo se
//! busca en la métrica de la Hessiana (`lattice::Metrica`).
//!
//! `e8r3hsm` y `e8r4hsm` son **E8 residual** (DECISIONES §46): un segundo
//! punto, con su propia escala, cuantiza lo que deja el primero. En la bola
//! de las 240 raíces son 3,125 bits por peso; en la grande, 4,125.
//!
//! `v12hsm` son **dos etapas de 12 bits** (DECISIONES §60): cada una, un
//! diccionario de 4.096 puntos aprendido con Lloyd (`codebook::par_12`), los
//! mismos 3,125 bits que `e8r3hsm` pero con un diccionario que entra en L1.
//! `v12hs`, lo mismo sin la métrica (el punto más cercano en la euclídea).
//!
//! `mezclar` copia `base` con las matrices cuyo nombre contiene alguno de los
//! trozos dados sacadas de `otro` (los dos con la misma forma): sirve para
//! ver qué tipo de matriz es el que le sube la KL a un esquema (§62).
//!
//! `kl` mide la divergencia KL media, token por token, de `otro` contra
//! `original` sobre dos textos en español: uno corto y común, y un tramo del
//! Quijote que la calibración no toca.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;

use cosxamix::forward::{Cache, Entrada, Modelo};
use cosxamix::gguf::{Gguf, InfoTensor, Pesos, TipoGgml, Valor};
use cosxamix::gguf_write::{Declaracion, Escritor};
use cosxamix::lattice::{self, Hessiana};
use cosxamix::quant::{cuantizar_bloques, descuantizar};
use cosxamix::tokenizer_json::TokenizadorJson;

/// Qué matrices de las capas entran: todas las de 2 dimensiones. Los
/// k-quants van por bloques de 256 sobre el tensor entero; E8 gira y escala
/// por tramos de cada fila (`lattice::bloque_para`).
fn entra(t: &InfoTensor) -> bool {
    t.nombre.starts_with("blk.")
        && t.dims.len() == 2
        && t.elementos().is_multiple_of(256)
        && t.dims[0].is_multiple_of(8)
}

/// La capa y la entrada de una matriz, por su nombre.
fn capa_y_entrada(nombre: &str) -> Option<(usize, Entrada)> {
    let mut partes = nombre.split('.');
    partes.next()?;
    let capa = partes.next()?.parse().ok()?;
    let e = match partes.next()? {
        "attn_q" | "attn_k" | "attn_v" => Entrada::Atencion,
        "attn_output" => Entrada::SalidaAtencion,
        "ffn_gate" | "ffn_up" => Entrada::Ffn,
        "ffn_down" => Entrada::Down,
        _ => return None,
    };
    Some((capa, e))
}

/// E8 girado sin Hessiana, fila por fila, en su sitio.
fn e8_girado(w: &mut [f32], k: usize) {
    let b = lattice::bloque_para(k);
    let s = lattice::signos(b);
    lattice::girar(w, b, &s);
    w.par_chunks_mut(b).for_each(lattice::bloque_e8);
    lattice::desgirar(w, b, &s);
}

/// El texto de calibración, en trozos de 512 tokens: el Quijote en varios
/// lugares, la documentación y código. Ninguno es el texto de la KL ni las
/// preguntas de la batería.
/// Lo que se le pregunta al modelo para que arme su propia calibración en
/// formato de chat (DECISIONES §44). Variado a propósito: cuentas, formato,
/// código, conocimiento, razonamiento y charla, en tres idiomas. Ninguna es
/// una pregunta de la batería de `compare_models`, ni se le parece de cerca.
const CONVERSACIONES: &[(&str, &str)] = &[
    ("Eres un asistente útil.", "Una receta tiene 250 g de harina para 4 personas. ¿Cuánta harina hace falta para 10? Explica la cuenta."),
    ("Eres un asistente útil.", "Si un litro de leche cuesta 1,20 y compro 7, ¿cuánto pago y cuánto me devuelven de un billete de 20?"),
    ("Eres un tutor de matemáticas.", "¿Qué es un número primo? Da los primos menores que 30."),
    ("Eres un tutor de matemáticas.", "Resuelve paso a paso: 3x + 7 = 31."),
    ("Eres un tutor de matemáticas.", "¿Cuál es el área de un círculo de radio 4? Usa pi = 3,14."),
    ("You are a helpful assistant.", "A car travels 180 km in 2 hours and 15 minutes. What is its average speed?"),
    ("You are a helpful assistant.", "What is 15% of 240? Show the steps."),
    ("Você é um assistente prestativo.", "Quanto é 48 dividido por 6, mais 9?"),
    ("Responde en formato JSON válido y nada más.", "Dame nombre, país y año de fundación de tres ciudades antiguas."),
    ("Responde con una lista numerada.", "Cinco consejos para dormir mejor."),
    ("Responde en una sola línea.", "¿Para qué sirve una brújula?"),
    ("Responde solo con sí o no.", "¿La Tierra gira alrededor del Sol?"),
    ("Answer in exactly two sentences.", "Why do leaves change color in autumn?"),
    ("Responde en mayúsculas.", "Dime tres frutas tropicales."),
    ("Eres un programador experto.", "Escribe una función en Python que diga si una palabra es palíndromo."),
    ("Eres un programador experto.", "Explica qué hace este código: for i in range(10): print(i * i)"),
    ("You are an expert programmer.", "Write a Rust function that returns the largest element of a slice of i32."),
    ("You are an expert programmer.", "What is the difference between a stack and a queue?"),
    ("Eres un programador experto.", "Escribe una consulta SQL que cuente los clientes por ciudad."),
    ("Eres un programador experto.", "¿Qué significa el error «undefined is not a function» en JavaScript?"),
    ("Eres un asistente útil.", "¿Quién escribió Cien años de soledad y de qué trata?"),
    ("Eres un asistente útil.", "¿Cuál es el río más largo de Sudamérica?"),
    ("Eres un asistente útil.", "Explica qué es la inflación para alguien de 12 años."),
    ("Eres un asistente útil.", "¿Qué diferencia hay entre un virus y una bacteria?"),
    ("You are a helpful assistant.", "Who painted the Mona Lisa, and roughly when?"),
    ("You are a helpful assistant.", "What causes the tides?"),
    ("Você é um assistente prestativo.", "Qual é a capital do Canadá e qual é a sua maior cidade?"),
    ("Você é um assistente prestativo.", "Explique em poucas palavras o que é a fotografia digital."),
    ("Eres un asistente que razona con cuidado.", "Ana es mayor que Luis y Luis es mayor que Marta. ¿Quién es la menor?"),
    ("Eres un asistente que razona con cuidado.", "Un caracol sube 3 metros de día y baja 2 de noche. ¿Cuántos días tarda en salir de un pozo de 10 metros?"),
    ("Eres un asistente que razona con cuidado.", "Si todos los gatos son animales y algunos animales vuelan, ¿se sigue que algunos gatos vuelan?"),
    ("You think carefully before answering.", "I have two coins that add up to 30 cents, and one of them is not a nickel. What are they?"),
    ("Eres un asistente que razona con cuidado.", "¿Qué es más largo, una semana o 160 horas?"),
    ("Eres un asistente amable.", "Hola, ¿cómo estás? Hoy tuve un día largo en el trabajo."),
    ("Eres un asistente amable.", "Recomiéndame una película para ver en familia y dime por qué."),
    ("Eres un asistente amable.", "Escribe un mensaje corto para felicitar a un amigo por su cumpleaños."),
    ("Eres un asistente amable.", "Estoy aprendiendo a tocar la guitarra, ¿por dónde empiezo?"),
    ("You are a friendly assistant.", "Give me an idea for a weekend trip near the mountains."),
    ("Você é um assistente amigável.", "Me dá uma ideia de jantar rápido e saudável?"),
    ("Eres un escritor.", "Escribe un poema de cuatro versos sobre el mar."),
    ("Eres un escritor.", "Resume en tres frases la historia de Caperucita Roja."),
    ("Eres un traductor.", "Traduce al inglés: «Mañana vamos a ir al mercado temprano.»"),
    ("You are a translator.", "Translate into Spanish: \"The library closes at eight on weekdays.\""),
    ("Eres el asistente de un grupo de WhatsApp.", "¿Qué comandos tiene el bot? Responde como si fueras el bot."),
    ("Eres el asistente de un grupo de WhatsApp.", "Alguien mandó spam en el grupo, ¿qué hago?"),
    ("Eres un asistente útil.", "Convierte 3 horas y 45 minutos a minutos."),
    ("Eres un asistente útil.", "Ordena de menor a mayor: 0,5; 1/3; 0,45; 2/5."),
    ("Eres un asistente útil.", "Dame un ejemplo de oración con sujeto, verbo y complemento, y señala cada parte."),
];

/// `conversar`: el modelo contesta cada pregunta de `CONVERSACIONES` con la
/// plantilla de chat, y las conversaciones enteras (plantilla incluida) van a
/// `destino`. Es la calibración de `COSXAMIX_CHAT`. Con temperatura 0,7 y
/// semilla fija: variado y reproducible.
fn conversar(origen: &Path, destino: &Path) -> Result<(), String> {
    let tok = TokenizadorJson::para_modelo(origen, Path::new("modelos/tokenizer.json"))?;
    let m = Modelo::abrir(origen)?;
    let mut todo = String::new();
    let inicio = std::time::Instant::now();
    let mut tokens = 0;
    for (i, (sistema, usuario)) in CONVERSACIONES.iter().enumerate() {
        let prompt = format!(
            "<|im_start|>system\n{sistema}<|im_end|>\n<|im_start|>user\n{usuario}<|im_end|>\n<|im_start|>assistant\n"
        );
        let ids = tok.codificar(&prompt);
        let mut cache = Cache::nuevo(&m.cfg);
        let mut muestreador = cosxamix::sampler::Muestreador::nuevo(i as u64 + 1, 0.7, 0.9);
        let salida = m.generar(&ids, 200, &mut muestreador, &mut cache, |_| true)?;
        tokens += salida.len();
        let respuesta = tok.decodificar(&salida, true);
        todo.push_str(&format!("{prompt}{}<|im_end|>\n", respuesta.trim()));
        println!(
            "  {:>2}/{} {} tokens, {:.0} s",
            i + 1,
            CONVERSACIONES.len(),
            salida.len(),
            inicio.elapsed().as_secs_f64()
        );
    }
    std::fs::write(destino, &todo).map_err(|e| e.to_string())?;
    println!(
        "  {} conversaciones, {} tokens generados, {} con la plantilla, en {}",
        CONVERSACIONES.len(),
        tokens,
        tok.codificar(&todo).len(),
        destino.display()
    );
    Ok(())
}

fn calibracion(tok: &TokenizadorJson, trozos: usize) -> Result<Vec<Vec<u32>>, String> {
    let leer = |r: &str| std::fs::read_to_string(r).map_err(|e| format!("{r}: {e}"));
    // Con `COSXAMIX_CHAT` (lo que escribe `conversar`), la mitad de los
    // trozos sale de ahí, repartidos a lo largo del archivo.
    let mut salida = Vec::new();
    if let Ok(ruta) = std::env::var("COSXAMIX_CHAT") {
        let chat = tok.codificar(&leer(&ruta)?);
        let todos = chat.as_chunks::<512>().0;
        let n = (trozos / 2).min(todos.len());
        for i in 0..n {
            salida.push(todos[i * todos.len() / n].to_vec());
        }
    }
    let trozos = trozos - salida.len();
    let quijote = leer("modelos/corpus/quijote.txt")?;
    let mut fuentes = Vec::new();
    // Sin la cabecera ni la licencia de Gutenberg. Cada tramo de 4000
    // caracteres da unos 2 trozos: con más trozos pedidos, más tramos.
    let (desde, hasta) = (40_000, quijote.len() - 60_000);
    let tramos = (trozos / 2).max(6);
    for i in 0..tramos {
        let mut a = desde + (hasta - desde) * i / tramos;
        while !quijote.is_char_boundary(a) {
            a += 1;
        }
        let mut b = a + 4_000;
        while !quijote.is_char_boundary(b) {
            b += 1;
        }
        fuentes.push(quijote[a..b].to_string());
    }
    // El README y el código salen de una copia congelada en el corpus: la
    // primera vez se copia lo que hay en el repo y después queda fija, porque
    // con cada edición la calibración cambiaba y el mismo esquema daba otra
    // KL (0,2098 contra 0,2305 en el 0,5B; DECISIONES §62).
    for (ruta, copia, largo) in [
        (
            "README.es.md",
            "modelos/corpus/calibration-readme.txt",
            8_000,
        ),
        (
            "src/forward.rs",
            "modelos/corpus/calibration-code.txt",
            5_000,
        ),
    ] {
        let t = match std::fs::read_to_string(copia) {
            Ok(t) => t,
            Err(_) => {
                let t = leer(ruta)?;
                let mut b = largo.min(t.len());
                while !t.is_char_boundary(b) {
                    b += 1;
                }
                std::fs::write(copia, &t[..b]).map_err(|e| format!("{copia}: {e}"))?;
                t[..b].to_string()
            }
        };
        fuentes.push(t);
    }
    let mut texto = Vec::new();
    // Se reparten: un trozo de cada fuente por vuelta, hasta juntar los pedidos.
    let ids: Vec<Vec<u32>> = fuentes.iter().map(|f| tok.codificar(f)).collect();
    let mut vuelta = 0;
    while texto.len() < trozos {
        let mut agrego = false;
        for f in &ids {
            if let Some(t) = f.as_chunks::<512>().0.get(vuelta) {
                texto.push(t.to_vec());
                agrego = true;
                if texto.len() == trozos {
                    break;
                }
            }
        }
        if !agrego {
            break;
        }
        vuelta += 1;
    }
    salida.extend(texto);
    Ok(salida)
}

/// La cuantización con la Hessiana, de a una capa: los estados de la
/// calibración (el residuo de cada trozo antes de la capa que toca) se pasan
/// capa por capa con `Modelo::pasar_capa`, así que cada capa cuesta una
/// pasada y en memoria hay una sola capa cuantizada a la vez.
struct Calibrador {
    modelo: Modelo,
    estados: Vec<Vec<f32>>,
    secuencial: bool,
    metrica: bool,
    /// La bola de la segunda etapa, en E8 residual.
    residuo: Option<f32>,
    /// Dos etapas de diccionarios de 12 bits, en lugar de E8.
    doce: bool,
    /// La capa preparada, y los bytes en F16 de sus matrices.
    capa: Option<usize>,
    listos: HashMap<String, Vec<u8>>,
    /// Con `empaquetar`, también los bytes en v12 de sus matrices (§66).
    empaquetar: bool,
    empaquetados: HashMap<String, Vec<u8>>,
    sumas: (f64, f64, usize),
    /// Lo que valía [`lattice::RECORTES`] después de la matriz anterior.
    recortes: usize,
    /// Segundos por fase: juntar las Hessianas, factorizarlas, cuantizar,
    /// el diagnóstico (E8 sin la Hessiana y los dos errores de la salida) y
    /// pasar los estados por la capa.
    tiempos: [f64; 5],
}

const FASES: [&str; 5] = [
    "juntar las Hessianas",
    "factorizarlas",
    "cuantizar",
    "diagnóstico",
    "pasar la capa",
];

impl Calibrador {
    fn nuevo(
        modelo: Modelo,
        trozos: &[Vec<u32>],
        secuencial: bool,
        metrica: bool,
        residuo: Option<f32>,
        doce: bool,
    ) -> Result<Self, String> {
        let estados = trozos
            .iter()
            .map(|t| modelo.embeber(t))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            modelo,
            estados,
            secuencial,
            metrica,
            residuo,
            doce,
            capa: None,
            listos: HashMap::new(),
            empaquetar: false,
            empaquetados: HashMap::new(),
            sumas: (0.0, 0.0, 0),
            recortes: 0,
            tiempos: [0.0; 5],
        })
    }

    /// Las Hessianas de la capa `i`, ya factorizadas (en el espacio girado).
    fn hessianas(&mut self, i: usize) -> Result<HashMap<Entrada, (usize, Vec<f32>)>, String> {
        let t0 = Instant::now();
        let mut h: HashMap<Entrada, Hessiana> = HashMap::new();
        for x in &self.estados {
            let mut x = x.clone();
            let t = x.len() / self.modelo.cfg.dim;
            let mut cache = Cache::nuevo(&self.modelo.cfg);
            let mut ver = |_: usize, e: Entrada, v: &[f32]| -> bool {
                let k = v.len() / t;
                let b = lattice::bloque_para(k);
                let mut girada = v.to_vec();
                lattice::girar(&mut girada, b, &lattice::signos(b));
                h.entry(e)
                    .or_insert_with(|| Hessiana::nueva(k))
                    .sumar(&girada);
                e != Entrada::Down
            };
            self.modelo
                .pasar_capa(i, &mut x, &mut cache, Some(&mut ver))?;
        }
        // `COSXAMIX_LAMBDA` cambia el amortiguado, para comparar.
        let lambda = std::env::var("COSXAMIX_LAMBDA")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(lattice::AMORTIGUADO);
        self.tiempos[0] += t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let f = h
            .into_iter()
            .map(|(e, h)| Ok((e, (h.k, h.factor(lambda)?))))
            .collect();
        self.tiempos[1] += t1.elapsed().as_secs_f64();
        f
    }

    /// Cuantiza las matrices de la capa `i` y pasa los estados por ella: con
    /// las matrices cuantizadas si es secuencial, con las originales si no.
    fn preparar(&mut self, i: usize, g: &Gguf, mapa: &Pesos) -> Result<(), String> {
        let factores = self.hessianas(i)?;
        self.listos.clear();
        self.empaquetados.clear();
        for info in g.tensores.iter().filter(|t| entra(t)) {
            let Some((capa, entrada)) = capa_y_entrada(&info.nombre) else {
                continue;
            };
            if capa != i {
                continue;
            }
            let (k, n) = (info.dims[0] as usize, info.dims[1] as usize);
            let mut girada = vec![0f32; info.elementos()];
            descuantizar(info.tipo, mapa.de(info)?, &mut girada)?;
            let (kh, m) = &factores[&entrada];
            assert_eq!(*kh, k);
            let b = lattice::bloque_para(k);
            let s = lattice::signos(b);
            lattice::girar(&mut girada, b, &s);
            let t2 = Instant::now();
            let mut con = girada.clone();
            if self.doce {
                let (d1, d2) = cosxamix::codebook::par_12();
                let etapas = [lattice::Etapa::Dic(d1), lattice::Etapa::Dic(d2)];
                if self.empaquetar {
                    if b != cosxamix::v12::PESOS_BLOQUE {
                        return Err(format!(
                            "{}: filas de {k}, v12 pide múltiplos de 256",
                            info.nombre
                        ));
                    }
                    let mut codigos = vec![0u16; n * k / 8 * 2];
                    let mut escalas = vec![0f32; n * k / b * 2];
                    lattice::cuantizar_con_hessiana_y_codigos(
                        &mut con,
                        n,
                        k,
                        m,
                        b,
                        self.metrica,
                        &etapas,
                        &mut codigos,
                        &mut escalas,
                    );
                    self.empaquetados.insert(
                        info.nombre.clone(),
                        cosxamix::v12::empaquetar(&codigos, &escalas, n, k)?,
                    );
                } else {
                    lattice::cuantizar_con_hessiana(&mut con, n, k, m, b, self.metrica, &etapas);
                }
            } else {
                lattice::e8_con_hessiana(&mut con, n, k, m, b, self.metrica, self.residuo);
            }
            self.tiempos[2] += t2.elapsed().as_secs_f64();
            let t3 = Instant::now();
            let recortes = lattice::RECORTES.load(std::sync::atomic::Ordering::Relaxed);
            let energia = lattice::energia_en_salida(&girada, k, m);
            let ec = lattice::error_contra(&girada, &con, k, m, energia);
            // E8 sin la Hessiana, para comparar, solo si se pide: era la
            // mitad del diagnóstico, que era casi tanto como cuantizar.
            let es = if diagnostico() {
                let mut sin = girada.clone();
                sin.par_chunks_mut(b).for_each(lattice::bloque_e8);
                lattice::error_contra(&girada, &sin, k, m, energia)
            } else {
                f64::NAN
            };
            self.tiempos[3] += t3.elapsed().as_secs_f64();
            self.sumas.0 += es;
            self.sumas.1 += ec;
            self.sumas.2 += 1;
            if es.is_nan() {
                println!("  {:<26} error de la salida: {ec:.5}", info.nombre);
            } else {
                println!(
                    "  {:<26} error de la salida: {es:.5} sin la Hessiana, {ec:.5} con ({:.0}%)",
                    info.nombre,
                    (ec / es - 1.0) * 100.0
                );
            }
            if recortes > self.recortes {
                println!("    {} compensaciones recortadas", recortes - self.recortes);
                self.recortes = recortes;
            }
            lattice::desgirar(&mut con, b, &s);
            self.listos.insert(info.nombre.clone(), a_f16(&con));
        }
        drop(factores);
        if self.secuencial {
            for (nombre, bytes) in &self.listos {
                if g.tensor(nombre).map(|t| t.tipo) != Some(TipoGgml::F16) {
                    return Err("la versión secuencial pide el origen en F16".into());
                }
                self.modelo.sustituir(nombre, bytes.clone())?;
            }
        }
        let t4 = Instant::now();
        for x in &mut self.estados {
            let mut cache = Cache::nuevo(&self.modelo.cfg);
            self.modelo.pasar_capa(i, x, &mut cache, None)?;
        }
        self.tiempos[4] += t4.elapsed().as_secs_f64();
        self.modelo.quitar_sustitutos();
        self.capa = Some(i);
        Ok(())
    }
}

/// Con `COSXAMIX_DIAGNOSTICO=1`, cada matriz también se cuantiza con E8 sin
/// la Hessiana, para comparar el error de la salida.
fn diagnostico() -> bool {
    std::env::var("COSXAMIX_DIAGNOSTICO").is_ok_and(|v| v == "1")
}

fn a_f16(v: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(v.len() * 2);
    for x in v {
        bytes.extend_from_slice(&cosxamix::quant::f32_a_f16(*x).to_le_bytes());
    }
    bytes
}

/// `simular`: el modelo con cada matriz de las capas por el esquema y de
/// vuelta, en F16.
fn simular(origen: &Path, destino: &Path, esquema: &str) -> Result<(), String> {
    const ESQUEMAS: [&str; 12] = [
        "e8", "e8h", "e8hs", "e8hm", "e8hsm", "e8r3hsm", "e8r4hsm", "v12hs", "v12hsm", "q2k",
        "q3k", "q4k",
    ];
    if !ESQUEMAS.contains(&esquema) {
        return Err(format!("esquema {esquema}: {}", ESQUEMAS.join(", ")));
    }
    // e8r3 y e8r4: E8 residual, con la segunda etapa en la bola de las raíces
    // (3,125 bits por peso) o en la grande (4,125).
    let residuo = match &esquema[..esquema.len().min(4)] {
        "e8r3" => Some(lattice::BOLA_RAICES),
        "e8r4" => Some(lattice::BOLA),
        _ => None,
    };
    let secuencial = esquema.contains("hs");
    let metrica = esquema.ends_with('m');
    let doce = esquema.starts_with("v12");
    let hessiana = esquema.starts_with("e8h") || residuo.is_some() || doce;
    let g = Gguf::abrir(origen)?;
    let mapa = Pesos::abrir(&g, origen)?;

    // Para e8h: el modelo original y la calibración.
    let mut calibrador = if hessiana {
        let tok = TokenizadorJson::para_modelo(origen, Path::new("modelos/tokenizer.json"))?;
        let n = std::env::var("COSXAMIX_CALIBRACION")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8);
        let trozos = calibracion(&tok, n)?;
        println!(
            "  calibración: {} trozos de 512 tokens ({} tokens)",
            trozos.len(),
            trozos.len() * 512
        );
        Some(Calibrador::nuevo(
            Modelo::abrir(origen)?,
            &trozos,
            secuencial,
            metrica,
            residuo,
            doce,
        )?)
    } else {
        None
    };

    let mut e = Escritor::nuevo();
    let mut claves: Vec<&String> = g.metadatos.keys().collect();
    claves.sort();
    for clave in claves {
        if clave != "general.alignment" {
            e.meta(clave.clone(), g.metadatos[clave].clone());
        }
    }
    e.meta("cosxamix.simulado", Valor::Texto(esquema.to_string()));
    // Las capas en orden numérico y no el del archivo (0, 1, 10, 11...): en
    // `e8hs` cada capa se calibra con todas las anteriores ya cuantizadas.
    let mut orden: Vec<&InfoTensor> = g.tensores.iter().collect();
    orden.sort_by_key(|t| capa_y_entrada(&t.nombre).map(|(c, _)| c));
    for t in orden {
        let tipo = if entra(t) { TipoGgml::F16 } else { t.tipo };
        e.tensor(Declaracion::nueva(t.nombre.clone(), &t.dims, tipo));
    }
    let mut hechos = 0;
    let inicio = std::time::Instant::now();
    e.escribir(destino, |d, w| {
        let info = g.tensor(&d.nombre).ok_or("se perdió un tensor")?;
        let datos = mapa.de(info)?;
        if !entra(info) {
            return w.write_all(datos).map_err(|x| x.to_string());
        }
        let k = info.dims[0] as usize;
        let mut valores = vec![0f32; info.elementos()];
        descuantizar(info.tipo, datos, &mut valores)?;
        let vuelta: Vec<f32> = match esquema {
            "e8" => {
                let mut v = valores;
                e8_girado(&mut v, k);
                v
            }
            _ if hessiana => {
                let c = calibrador.as_mut().unwrap();
                let (capa, _) =
                    capa_y_entrada(&info.nombre).ok_or("matriz que no se sabe de dónde lee")?;
                if c.capa != Some(capa) {
                    c.preparar(capa, &g, &mapa)?;
                }
                let bytes = c.listos.remove(&info.nombre).ok_or("matriz sin preparar")?;
                hechos += 1;
                return w.write_all(&bytes).map_err(|x| x.to_string());
            }
            _ => {
                let tipo = match esquema {
                    "q2k" => TipoGgml::Q2K,
                    "q3k" => TipoGgml::Q3K,
                    _ => TipoGgml::Q4K,
                };
                let mut bytes = Vec::new();
                cuantizar_bloques(tipo, &valores, &mut bytes)?;
                let mut v = vec![0f32; valores.len()];
                descuantizar(tipo, &bytes, &mut v)?;
                v
            }
        };
        hechos += 1;
        w.write_all(&a_f16(&vuelta)).map_err(|x| x.to_string())
    })?;
    if let Some((sin, con, cuantas)) = calibrador.as_ref().map(|c| c.sumas) {
        if sin.is_nan() {
            println!(
                "  media del error de la salida: {:.5}",
                con / cuantas as f64
            );
        } else {
            println!(
                "  media del error de la salida: {:.5} sin la Hessiana, {:.5} con",
                sin / cuantas as f64,
                con / cuantas as f64
            );
        }
        println!(
            "  compensaciones recortadas por el tope: {}",
            lattice::RECORTES.load(std::sync::atomic::Ordering::Relaxed)
        );
    }
    if let Some(c) = calibrador.as_ref() {
        print!("  segundos por fase:");
        for (f, t) in FASES.iter().zip(c.tiempos) {
            print!(" {f} {t:.0};");
        }
        println!();
    }
    println!(
        "  {hechos} matrices por {esquema} en {:.0} s, en {}",
        inicio.elapsed().as_secs_f64(),
        destino.display()
    );
    Ok(())
}

/// `empaquetar`: el archivo de verdad en v12 (DECISIONES §66). Las matrices
/// de las capas salen de `origen` (F16) cuantizadas como `v12hsm` —con la
/// Hessiana, en secuencia y en su métrica—, pero guardadas en v12, giradas, y
/// no vueltas a F16; todo lo demás (embeddings, normas, metadatos) se copia
/// tal cual de `base`, que tiene que ser el mismo modelo (el Q3_K_M oficial,
/// para comparar parejo con él). Los dos diccionarios van como tensores.
fn empaquetar(origen: &Path, base: &Path, destino: &Path) -> Result<(), String> {
    let g = Gguf::abrir(origen)?;
    let mapa = Pesos::abrir(&g, origen)?;
    let gb = Gguf::abrir(base)?;
    let mb = Pesos::abrir(&gb, base)?;
    let tok = TokenizadorJson::para_modelo(origen, Path::new("modelos/tokenizer.json"))?;
    let n = std::env::var("COSXAMIX_CALIBRACION")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let trozos = calibracion(&tok, n)?;
    println!(
        "  calibración: {} trozos de 512 tokens ({} tokens)",
        trozos.len(),
        trozos.len() * 512
    );
    let mut c = Calibrador::nuevo(Modelo::abrir(origen)?, &trozos, true, true, None, true)?;
    c.empaquetar = true;
    let dic = cosxamix::v12::Diccionarios::del_par(cosxamix::codebook::par_12());

    let mut e = Escritor::nuevo();
    let mut claves: Vec<&String> = gb.metadatos.keys().collect();
    claves.sort();
    for clave in claves {
        if clave != "general.alignment" {
            e.meta(clave.clone(), gb.metadatos[clave].clone());
        }
    }
    e.meta("cosxamix.cuantizado", Valor::Texto("v12hsm".into()));
    // `COSXAMIX_SOLO_CAPAS=N` empaqueta solo las N primeras capas y copia las
    // demás de la base: para probar la cadena entera en minutos.
    let limite = std::env::var("COSXAMIX_SOLO_CAPAS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(usize::MAX);
    let mut orden: Vec<&InfoTensor> = gb.tensores.iter().collect();
    orden.sort_by_key(|t| capa_y_entrada(&t.nombre).map(|(c, _)| c));
    for t in &orden {
        let propia = g
            .tensor(&t.nombre)
            .ok_or_else(|| format!("{}: no está en el origen", t.nombre))?;
        if propia.dims != t.dims {
            return Err(format!(
                "{}: el origen y la base tienen otra forma",
                t.nombre
            ));
        }
        let tipo = if entra(t) && capa_y_entrada(&t.nombre).is_some_and(|(c, _)| c < limite) {
            TipoGgml::V12
        } else {
            t.tipo
        };
        e.tensor(Declaracion::nueva(t.nombre.clone(), &t.dims, tipo));
    }
    for nombre in cosxamix::v12::NOMBRES {
        e.tensor(Declaracion::nueva(
            nombre,
            &[8, cosxamix::v12::PUNTOS as u64],
            TipoGgml::F32,
        ));
    }
    let inicio = Instant::now();
    let mut hechas = 0;
    let total = e.escribir(destino, |d, w| {
        if let Some(i) = cosxamix::v12::NOMBRES.iter().position(|x| *x == d.nombre) {
            return w.write_all(&dic.bytes_f32(i)).map_err(|x| x.to_string());
        }
        if d.tipo != TipoGgml::V12 {
            let info = gb.tensor(&d.nombre).ok_or("se perdió un tensor")?;
            return w.write_all(mb.de(info)?).map_err(|x| x.to_string());
        }
        let (capa, _) = capa_y_entrada(&d.nombre).ok_or("matriz sin capa")?;
        if c.capa != Some(capa) {
            c.preparar(capa, &g, &mapa)?;
        }
        let bytes = c
            .empaquetados
            .remove(&d.nombre)
            .ok_or("matriz sin empaquetar")?;
        hechas += 1;
        w.write_all(&bytes).map_err(|x| x.to_string())
    })?;
    println!(
        "  media del error de la salida: {:.5}",
        c.sumas.1 / c.sumas.2 as f64
    );
    println!(
        "  {hechas} matrices en v12 en {:.0} s; {} en {} MB",
        inicio.elapsed().as_secs_f64(),
        destino.display(),
        total / 1_048_576
    );
    Ok(())
}

/// `mezclar`: `base` con las matrices que contienen alguno de `trozos`
/// sacadas de `otro`.
fn mezclar(base: &Path, otro: &Path, destino: &Path, trozos: &[String]) -> Result<(), String> {
    let gb = Gguf::abrir(base)?;
    let mb = Pesos::abrir(&gb, base)?;
    let go = Gguf::abrir(otro)?;
    let mo = Pesos::abrir(&go, otro)?;
    let mut e = Escritor::nuevo();
    let mut claves: Vec<&String> = gb.metadatos.keys().collect();
    claves.sort();
    for clave in claves {
        if clave != "general.alignment" {
            e.meta(clave.clone(), gb.metadatos[clave].clone());
        }
    }
    for t in &gb.tensores {
        e.tensor(Declaracion::nueva(t.nombre.clone(), &t.dims, t.tipo));
    }
    let mut cambiadas = 0;
    e.escribir(destino, |d, w| {
        let info = gb.tensor(&d.nombre).ok_or("se perdió un tensor")?;
        let datos = if trozos.iter().any(|t| d.nombre.contains(t.as_str())) {
            let io = go.tensor(&d.nombre).ok_or("el otro no tiene ese tensor")?;
            if io.tipo != info.tipo || io.dims != info.dims {
                return Err(format!("{}: forma o tipo distintos", d.nombre));
            }
            cambiadas += 1;
            mo.de(io)?
        } else {
            mb.de(info)?
        };
        w.write_all(datos).map_err(|x| x.to_string())
    })?;
    println!("  {cambiadas} matrices de {}", otro.display());
    Ok(())
}

/// El texto de la KL: español común, como el que lee el bot.
const TEXTO_KL: &str = "La fotosíntesis es el proceso por el cual las plantas \
    transforman la luz del sol en energía química. En las hojas, la clorofila \
    capta la luz y, con el agua que suben las raíces y el dióxido de carbono \
    del aire, la planta fabrica glucosa y libera oxígeno. Sin este proceso no \
    habría alimento para casi ningún ser vivo, porque las plantas están en la \
    base de casi todas las cadenas alimentarias. Para hacer un sticker de un \
    video en WhatsApp, primero se recorta el video a pocos segundos, después se \
    lo convierte a un formato animado y por último se lo envía como sticker.";

/// `kl`: la divergencia KL media de `otro` contra `original`, token por token.
///
/// Con `--largo` (DECISIONES §65) mide en los seis huecos que deja la
/// calibración en el Quijote y no en uno solo: unos 2700 tokens en vez de 450,
/// porque con 602 la KL tenía un ruido de ±0,03 (§62) y no separaba formatos.
/// Al final da, para cada par de modelos, la diferencia de KL sobre los mismos
/// tokens con su margen: comparar sobre los mismos tokens quita el ruido que
/// comparten, que es casi todo.
fn kl(original: &Path, otros: &[String]) -> Result<(), String> {
    let largo = otros.iter().any(|a| a == "--largo");
    let otros: Vec<&String> = otros.iter().filter(|a| *a != "--largo").collect();
    let tok = TokenizadorJson::para_modelo(original, Path::new("modelos/tokenizer.json"))?;
    let mut textos = vec![(
        "fotosíntesis y stickers".to_string(),
        tok.codificar(TEXTO_KL),
    )];
    if largo {
        for i in 0..TRAMOS_CALIBRACION {
            textos.push((
                format!("Quijote, hueco {} de {TRAMOS_CALIBRACION}", i + 1),
                tok.codificar(&texto_entre(2 * i + 1, 2 * TRAMOS_CALIBRACION)?),
            ));
        }
    } else {
        textos.push((
            "Quijote fuera de la calibración".to_string(),
            tok.codificar(&texto_aparte()?),
        ));
    }
    // De a un modelo por vez: con el original y el otro abiertos a la par, un
    // 3B en F16 son 13,6 GB que no entran en 16 GB de RAM, y cada token
    // vuelve a leer los dos del disco. El original va una sola vez y sus
    // log-probabilidades quedan en memoria (unos 360 MB en el 3B).
    let referencia: Vec<Vec<Vec<f32>>> = {
        let a = Modelo::abrir(original)?;
        textos
            .iter()
            .map(|(_, ids)| log_probabilidades(&a, ids))
            .collect::<Result<_, _>>()?
    };
    // La KL de cada token, por modelo, en el mismo orden para todos.
    let mut por_token: Vec<(String, Vec<f64>)> = Vec::new();
    for otro in otros {
        let b = Modelo::abrir(Path::new(otro.as_str()))?;
        let nombre_b = Path::new(otro.as_str())
            .file_name()
            .unwrap()
            .to_string_lossy()
            .to_string();
        println!("  {nombre_b}:");
        let mut todos = Vec::new();
        for ((nombre, ids), la) in textos.iter().zip(&referencia) {
            let lb = log_probabilidades(&b, ids)?;
            todos.extend(kl_de(la, &lb, nombre));
        }
        let (media, margen) = media_y_margen(&todos);
        println!(
            "    todo: KL media {media:.4} ± {margen:.4} en {} tokens",
            todos.len()
        );
        por_token.push((nombre_b, todos));
    }
    if por_token.len() > 1 {
        println!(
            "\n  diferencias sobre los mismos tokens (fila menos columna, ± 2 errores estándar):"
        );
        for (i, (na, a)) in por_token.iter().enumerate() {
            for (nb, b) in &por_token[i + 1..] {
                let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
                let (media, margen) = media_y_margen(&d);
                let veredicto = if media.abs() > margen {
                    "distinta"
                } else {
                    "dentro del ruido"
                };
                println!("    {na} − {nb}: {media:+.4} ± {margen:.4} ({veredicto})");
            }
        }
    }
    Ok(())
}

/// Media y dos errores estándar. Los tokens vecinos se parecen (un pasaje
/// difícil lo es para varios tokens seguidos), así que el error sale de las
/// medias de bloques de 64 y no de los tokens sueltos, que lo subestimarían.
fn media_y_margen(v: &[f64]) -> (f64, f64) {
    let media = v.iter().sum::<f64>() / v.len() as f64;
    let bloques: Vec<f64> = v
        .as_chunks::<64>()
        .0
        .iter()
        .map(|b| b.iter().sum::<f64>() / 64.0)
        .collect();
    if bloques.len() < 2 {
        return (media, f64::NAN);
    }
    let m = bloques.iter().sum::<f64>() / bloques.len() as f64;
    let var = bloques.iter().map(|b| (b - m).powi(2)).sum::<f64>() / (bloques.len() - 1) as f64;
    (media, 2.0 * (var / bloques.len() as f64).sqrt())
}

/// Cuántos tramos del Quijote toma la calibración por defecto (8 trozos con
/// `COSXAMIX_CHAT`, así que `(trozos / 2).max(6)` da 6): ver `calibracion`.
const TRAMOS_CALIBRACION: usize = 6;

/// Un tramo del Quijote que la calibración no toca: entre sus tramos, que
/// empiezan en `desde + (hasta − desde)·i/tramos` y miden 4000 caracteres.
fn texto_aparte() -> Result<String, String> {
    texto_entre(1, 12)
}

/// 1500 caracteres del Quijote desde `desde + (hasta − desde)·k/n`. Con
/// `k/n = (2i+1)/12` cae en el medio del hueco i entre dos tramos de la
/// calibración, a unos 170 000 caracteres de cada uno.
fn texto_entre(k: usize, n: usize) -> Result<String, String> {
    let q = std::fs::read_to_string("modelos/corpus/quijote.txt").map_err(|e| e.to_string())?;
    let (desde, hasta) = (40_000, q.len() - 60_000);
    let mut a = desde + (hasta - desde) * k / n;
    while !q.is_char_boundary(a) {
        a += 1;
    }
    let mut b = a + 1_500;
    while !q.is_char_boundary(b) {
        b += 1;
    }
    Ok(q[a..b].to_string())
}

/// La KL media de `b` contra `a` token por token sobre `ids`, y cuántos son.
/// El log-softmax de los logits tras cada token, de a uno con la caché.
fn log_probabilidades(m: &Modelo, ids: &[u32]) -> Result<Vec<Vec<f32>>, String> {
    let mut cache = Cache::nuevo(&m.cfg);
    ids.iter()
        .map(|id| {
            let l = m.forward(&[*id], &mut cache)?;
            let mx = l.iter().fold(f32::MIN, |x, y| x.max(*y)) as f64;
            let z = l.iter().map(|v| (*v as f64 - mx).exp()).sum::<f64>().ln() + mx;
            Ok(l.iter().map(|v| (*v as f64 - z) as f32).collect())
        })
        .collect()
}

fn kl_de(la: &[Vec<f32>], lb: &[Vec<f32>], nombre: &str) -> Vec<f64> {
    let mut iguales = 0usize;
    let arg = |l: &[f32]| (0..l.len()).max_by(|i, j| l[*i].total_cmp(&l[*j])).unwrap();
    let mut cada = Vec::with_capacity(la.len());
    for (p, q) in la.iter().zip(lb) {
        cada.push(
            p.iter()
                .zip(q)
                .map(|(p, q)| (*p as f64).exp() * (*p as f64 - *q as f64))
                .sum::<f64>(),
        );
        iguales += usize::from(arg(p) == arg(q));
    }
    let kl = cada.iter().sum::<f64>() / la.len() as f64;
    println!(
        "    {nombre}: KL media {kl:.4} en {} tokens; el siguiente token más probable coincide en el {:.0}%",
        la.len(),
        iguales as f64 * 100.0 / la.len() as f64
    );
    cada
}

/// Error relativo de un k-quant: cuantizar, descuantizar y comparar.
fn error_kquant(tipo: TipoGgml, w: &[f32]) -> f64 {
    let mut bytes = Vec::new();
    cuantizar_bloques(tipo, w, &mut bytes).expect("cuantizar");
    let mut vuelta = vec![0f32; w.len()];
    descuantizar(tipo, &bytes, &mut vuelta).expect("descuantizar");
    error_relativo(w, &vuelta)
}

fn error_relativo(w: &[f32], q: &[f32]) -> f64 {
    let err: f64 = w.iter().zip(q).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
    err / w.iter().map(|v| (*v as f64).powi(2)).sum::<f64>()
}

/// E8 sobre bloques de 256 del tensor entero, con o sin giro. Gira el
/// bloque y mide en el espacio girado, que da lo mismo: el giro es ortogonal.
fn error_e8(w: &[f32], rotar: bool) -> f64 {
    let mut q = w.to_vec();
    if rotar {
        let s = lattice::signos(256);
        lattice::girar(&mut q, 256, &s);
        let girada = q.clone();
        q.par_chunks_mut(256).for_each(lattice::bloque_e8);
        return error_relativo(&girada, &q);
    }
    q.par_chunks_mut(256).for_each(lattice::bloque_e8);
    error_relativo(w, &q)
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("simular") if a.len() == 4 => {
            return simular(Path::new(&a[1]), Path::new(&a[2]), &a[3]);
        }
        Some("kl") if a.len() >= 3 => return kl(Path::new(&a[1]), &a[2..]),
        Some("empaquetar") if a.len() == 4 => {
            return empaquetar(Path::new(&a[1]), Path::new(&a[2]), Path::new(&a[3]));
        }
        Some("mezclar") if a.len() >= 5 => {
            return mezclar(
                Path::new(&a[1]),
                Path::new(&a[2]),
                Path::new(&a[3]),
                &a[4..],
            );
        }
        Some("conversar") if a.len() == 3 => {
            return conversar(Path::new(&a[1]), Path::new(&a[2]));
        }
        _ => {}
    }
    cosxamix::machine_load::antes_de_medir();
    let ruta = a
        .first()
        .cloned()
        .unwrap_or_else(|| "modelos/qwen2.5-0.5b-instruct-fp16.gguf".into());
    let ruta = Path::new(&ruta);
    let g = Gguf::abrir(ruta)?;
    let pesos = Pesos::abrir(&g, ruta)?;

    let capas = g.meta_entero("qwen2.block_count").unwrap_or(24) as usize;
    let nombres: Vec<String> = [0, capas / 2, capas - 1]
        .iter()
        .flat_map(|i| {
            ["attn_q", "attn_output", "ffn_gate", "ffn_down"].map(|t| format!("blk.{i}.{t}.weight"))
        })
        .collect();

    println!();
    println!(
        "  error relativo ‖W − Ŵ‖² / ‖W‖², en {}",
        ruta.file_name().unwrap().to_string_lossy()
    );
    println!();
    println!(
        "  {:<26}{:>10}{:>10}{:>10}{:>10}{:>12}",
        "matriz", "Q4_K", "Q3_K", "Q2_K", "E8", "E8 girado"
    );
    println!(
        "  {:<26}{:>10}{:>10}{:>10}{:>10}{:>12}",
        "bits por peso", "4,5", "3,44", "2,63", "2,06", "2,06"
    );
    let mut sumas = [0f64; 5];
    for nombre in &nombres {
        let Some(info) = g.tensor(nombre) else {
            continue;
        };
        let mut w = vec![0f32; info.elementos()];
        descuantizar(info.tipo, pesos.de(info)?, &mut w)?;
        let e = [
            error_kquant(TipoGgml::Q4K, &w),
            error_kquant(TipoGgml::Q3K, &w),
            error_kquant(TipoGgml::Q2K, &w),
            error_e8(&w, false),
            error_e8(&w, true),
        ];
        for (s, v) in sumas.iter_mut().zip(e) {
            *s += v;
        }
        println!(
            "  {:<26}{:>10.5}{:>10.5}{:>10.5}{:>10.5}{:>12.5}",
            nombre, e[0], e[1], e[2], e[3], e[4]
        );
    }
    let n = nombres.len() as f64;
    println!(
        "  {:<26}{:>10.5}{:>10.5}{:>10.5}{:>10.5}{:>12.5}",
        "media",
        sumas[0] / n,
        sumas[1] / n,
        sumas[2] / n,
        sumas[3] / n,
        sumas[4] / n
    );
    Ok(())
}
