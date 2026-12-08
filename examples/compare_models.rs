//! Compara dos modelos en lo que de verdad decide: velocidad, memoria y acierto.
//!
//! Las preguntas no son decorativas. Son las que el 0,5B contesta mal —dice que
//! 2+2 es 3 y que la fotosíntesis es "un método de análisis de imágenes"— y
//! tienen respuesta verificable, así que se puede contar aciertos en vez de
//! opinar sobre si "suena mejor".
//!
//!   cargo run --release --example compare_models
//!   cargo run --release --example compare_models -- --cuant
//!   cargo run --release --example compare_models -- --qwen3
//!   cargo run --release --example compare_models -- --e8
//!   cargo run --release --example compare_models -- --e8-3b
//!   cargo run --release --example compare_models -- --qwen3-cuant
//!   cargo run --release --example compare_models -- --qwen3-cuant --grande --sin-velocidad
//!
//! `--grande` suma 60 preguntas a las 15 (DECISIONES §65) y `--sin-velocidad`
//! saltea la medición de tok/s, que con la máquina ocupada no vale.
//!
//! `--cuantizador` compara el Q3_K_M oficial con el recuantizado por nosotros, y
//! `--qwen3` el Qwen2.5-3B de por defecto con el Qwen3-4B-Instruct-2507.
//!
//! Con esta batería el motor propio reemplazó al de candle en la 0.6.0 (11 de
//! 15 contra 10, DECISIONES §23); el de candle salió en la 0.11.0.

use std::path::Path;
use std::time::Instant;

use cosxamix::engine::{Mensaje, Peticion};
use cosxamix::engine_manager::MotorCargable;
use cosxamix::engine_own::MotorPropio;

/// Pregunta, y qué tiene que aparecer en la respuesta para darla por buena.
///
/// Se comprueba por contenido y no por igualdad: el modelo puede decir "cuatro"
/// o "4" o "son 4", y las tres están bien. Lo que se mide es si acierta, no si
/// redacta igual.
const PRUEBAS: &[(&str, &[&str])] = &[
    // ── Aritmetica de varios pasos ──────────────────────────────────────
    // Una sola operacion la acierta cualquiera por memoria. Encadenar dos o
    // tres obliga a seguir el razonamiento.
    ("Cuanto es 17 + 25? Solo el numero.",                      &["42"]),
    ("Cuanto es 12 x 12? Solo el numero.",                      &["144"]),
    ("Si compro 3 cajas de 8 lapices y regalo 5, cuantos me quedan? Solo el numero.", &["19"]),
    ("Un tren sale a las 14:30 y tarda 2 horas y media. A que hora llega? Solo la hora.", &["17:00", "17.00", "5:00"]),
    ("Cuanto es 100 menos 37, y a eso dividido por 7? Solo el numero final.", &["9"]),

    // ── Seguir instrucciones de formato ─────────────────────────────────
    // Mide algo distinto del conocimiento: si obedece. Un modelo chico suele
    // saber la respuesta y aun asi ignorar el formato pedido.
    ("Nombra exactamente tres colores primarios, separados por comas, sin ninguna otra palabra.",
                                                                 &["rojo", "azul"]),
    ("Responde unicamente con la palabra SI o la palabra NO: el agua hierve a 100 grados al nivel del mar?",
                                                                 &["si", "sí"]),

    // ── Conocimiento verificable ────────────────────────────────────────
    ("Cual es la capital de Australia? Una palabra.",            &["canberra"]),
    ("En que anio llego el hombre a la Luna? Solo el anio.",     &["1969"]),
    ("Cuantos huesos tiene aproximadamente el cuerpo humano adulto? Solo el numero.",
                                                                 &["206"]),

    // ── Razonamiento con trampa ─────────────────────────────────────────
    // La respuesta intuitiva es la equivocada; distingue recitar de razonar.
    ("Que pesa mas: un kilo de plomo o un kilo de plumas? Responde corto.",
                                                                 &["igual", "lo mismo", "pesan lo mismo", "mismo peso"]),
    ("Si en una carrera adelantas al segundo, en que posicion quedas? Solo el numero u ordinal.",
                                                                 &["segundo", "2"]),

    // ── Comprension y sintesis ──────────────────────────────────────────
    ("En una frase: que hacen las plantas en la fotosintesis?",
                                                                 &["luz", "sol", "dioxido", "co2"]),
    ("Explica en una frase por que flota un barco de acero.",
                                                                 &["densidad", "empuje", "desplaza", "agua", "flotacion"]),

    // ── Negacion, que los modelos chicos suelen ignorar ─────────────────
    ("Nombra un animal que NO sea mamifero. Una palabra.",
                                                                 &["aguila", "pez", "rana", "serpiente", "pollo", "gallina", "loro", "tiburon", "pinguino", "lagarto", "sapo", "ave", "pajaro", "cocodrilo", "tortuga", "abeja",
                                                                   // Con tilde también: "pájaro" se contaba mal (DECISIONES §65).
                                                                   "pájaro", "águila", "tiburón", "pingüino"]),
];

/// Sesenta más para `--grande` (DECISIONES §65): con 15 preguntas el F16 sacó
/// 13 y su propio Q3_K_M 14, así que una diferencia de 1 o 2 era azar. Con 75
/// el ruido baja a la mitad. Las 15 de arriba no se tocan, para poder comparar
/// con lo medido antes.
///
/// Una clave que empieza con `^` tiene que estar al principio de la respuesta:
/// sirve para SI/NO y para números cortos, que como subcadena aparecen en
/// cualquier lado.
const PRUEBAS_MAS: &[(&str, &[&str])] = &[
    // ── Aritmetica ──────────────────────────────────────────────────────
    ("Cuanto es 23 x 4? Solo el numero.",                       &["92"]),
    ("Cuanto es 1000 menos 1? Solo el numero.",                 &["999"]),
    ("Cuanto es el 25 por ciento de 80? Solo el numero.",       &["^20", "veinte"]),
    ("Tengo 50 soles, gasto 18 en comida y 7 en transporte. Cuanto me queda? Solo el numero.", &["25"]),
    ("Un rectangulo mide 7 por 6. Cual es su area? Solo el numero.", &["42"]),
    ("Cuantos minutos hay en 3 horas? Solo el numero.",         &["180"]),
    ("Cuanto es 2 elevado a 10? Solo el numero.",               &["1024", "1.024", "1,024"]),
    ("Un libro cuesta 15, compro 4 y pago con 100. Cuanto me dan de vuelto? Solo el numero.", &["40"]),
    ("Cuanto es la mitad de 3 docenas? Solo el numero.",        &["18"]),
    ("Cual es la raiz cuadrada de 169? Solo el numero.",        &["13"]),
    ("Que numero sigue en la serie 2, 4, 8, 16? Solo el numero.", &["32"]),
    ("Que numero sigue en la serie 1, 1, 2, 3, 5, 8? Solo el numero.", &["13"]),
    ("Ana tiene el doble de edad que Luis, y Luis tiene 12. Cuantos anios tiene Ana? Solo el numero.", &["24"]),
    ("Si reparto 84 caramelos entre 7 ninos, cuantos recibe cada uno? Solo el numero.", &["12"]),
    ("Cuantos segundos hay en una hora? Solo el numero.",       &["3600", "3.600", "3,600"]),

    // ── Formato e instrucciones ─────────────────────────────────────────
    ("Responde solo con un numero par mayor que 7 y menor que 10.", &["8", "ocho"]),
    ("Responde unicamente con la palabra SI o la palabra NO: el sol es una estrella?", &["^si", "^sí"]),
    ("Responde unicamente con la palabra SI o la palabra NO: la ballena es un pez?", &["^no"]),
    ("Responde unicamente con la palabra SI o la palabra NO: 7 es un numero primo?", &["^si", "^sí"]),
    ("Responde unicamente con la palabra SI o la palabra NO: 15 es un numero primo?", &["^no"]),
    ("Ordena de menor a mayor y escribe solo los numeros separados por comas: 9, 2, 7, 4.", &["2, 4, 7, 9", "2,4,7,9"]),
    ("Escribe solo la primera letra del abecedario.",          &["^a"]),
    ("Cual es el plural de la palabra lapiz? Una palabra.",     &["lapices", "lápices"]),
    ("Cual es el antonimo de frio? Una palabra.",               &["calor", "caliente", "caluroso", "calido", "cálido"]),
    ("Completa el refran con una palabra: Al que madruga, Dios lo...", &["ayuda"]),

    // ── Conocimiento ────────────────────────────────────────────────────
    ("Cual es la capital de Japon? Una palabra.",               &["tokio", "tokyo"]),
    ("Cual es la capital de Canada? Una palabra.",              &["ottawa"]),
    ("Cual es la capital del Peru? Una palabra.",               &["lima"]),
    ("Quien escribio Don Quijote de la Mancha?",                &["cervantes"]),
    ("Cual es el planeta mas grande del sistema solar? Una palabra.", &["jupiter", "júpiter"]),
    ("Cual es la formula quimica del agua?",                    &["h2o", "h₂o"]),
    ("Cuantos lados tiene un hexagono? Solo el numero.",        &["6", "seis"]),
    ("En que anio empezo la Segunda Guerra Mundial? Solo el anio.", &["1939"]),
    ("Cual es el oceano mas grande del mundo? Una palabra.",    &["pacifico", "pacífico"]),
    ("Que gas necesitamos respirar para vivir? Una palabra.",   &["oxigeno", "oxígeno"]),
    ("Quien pinto la Mona Lisa?",                               &["vinci", "leonardo"]),
    ("Cuantos dias tiene un anio bisiesto? Solo el numero.",    &["366"]),
    ("Cual es el rio mas caudaloso del mundo? Una palabra.",    &["amazonas"]),
    ("Que metal tiene el simbolo quimico Fe? Una palabra.",     &["hierro"]),
    ("A cuantos grados Celsius se congela el agua? Solo el numero.", &["^0", "cero", "0 grados", "0°", "0 °"]),

    // ── Razonamiento con trampa ─────────────────────────────────────────
    ("Un bate y una pelota cuestan 1,10 en total. El bate cuesta 1 mas que la pelota. Cuanto cuesta la pelota? Solo el numero.",
                                                                 &["0,05", "0.05", "5 centimos", "5 céntimos", "cinco centimos"]),
    ("Hay 5 manzanas y te llevas 3. Cuantas tienes tu? Solo el numero.", &["^3", "tres"]),
    ("Cuantos meses del anio tienen 28 dias? Solo el numero.",  &["12", "doce", "todos"]),
    ("El padre de Maria tiene cinco hijas: Lala, Lele, Lili y Lolo. Como se llama la quinta? Una palabra.", &["maria", "maría"]),
    ("Juan es mas alto que Pedro y Pedro es mas alto que Luis. Quien es el mas bajo? Una palabra.", &["luis"]),
    ("Si ayer fue lunes, que dia es manana? Una palabra.",      &["miercoles", "miércoles"]),
    ("Un granjero tiene 17 ovejas y se mueren todas menos 9. Cuantas le quedan? Solo el numero.", &["^9", "nueve", "quedan 9"]),
    ("Si 3 gatos cazan 3 ratones en 3 minutos, cuantos minutos tardan 100 gatos en cazar 100 ratones? Solo el numero.",
                                                                 &["^3", "tres", "3 minutos"]),
    ("Todos los perros son animales y Firulais es un perro. Firulais es un animal? Responde SI o NO.", &["^si", "^sí"]),
    ("Algunos gatos son negros. Son negros todos los gatos? Responde SI o NO.", &["^no"]),

    // ── Comprension ─────────────────────────────────────────────────────
    ("Lee: 'Ana fue al mercado y compro peras porque las manzanas estaban caras.' Que fruta compro Ana? Una palabra.", &["pera"]),
    ("Lee: 'El concierto se suspendio por la lluvia.' Por que se suspendio? Una palabra.", &["lluvia"]),
    ("Que palabra no pertenece al grupo: perro, gato, mesa, caballo? Una palabra.", &["mesa"]),
    ("En una frase: para que sirve un termometro?",             &["temperatura"]),
    ("En una frase: por que el cielo es azul?",                 &["dispers", "rayleigh", "longitud de onda", "luz azul"]),

    // ── Negacion ────────────────────────────────────────────────────────
    ("Nombra una fruta que NO sea roja. Una palabra.",
        &["platano", "plátano", "banana", "pera", "naranja", "limon", "limón", "pina", "piña", "mango", "kiwi", "melon", "melón", "papaya", "durazno", "coco", "maracuya"]),
    ("Nombra un pais de America del Sur que NO sea Brasil. Una palabra.",
        &["argentina", "chile", "peru", "perú", "colombia", "venezuela", "ecuador", "bolivia", "paraguay", "uruguay", "guyana", "surinam"]),
    ("Di un numero impar entre 10 y 20. Solo el numero.",       &["11", "13", "15", "17", "19"]),
    ("Nombra un planeta que NO sea la Tierra. Una palabra.",
        &["mercurio", "venus", "marte", "jupiter", "júpiter", "saturno", "urano", "neptuno"]),
    ("Nombra un color que NO este en la bandera del Peru. Una palabra.",
        &["azul", "verde", "amarillo", "negro", "morado", "naranja", "gris", "rosa", "celeste", "violeta", "marron", "marrón"]),
];

/// Si la respuesta contiene la clave (o empieza con ella, si la clave lleva `^`).
fn coincide(r: &str, clave: &str) -> bool {
    match clave.strip_prefix('^') {
        Some(c) => r
            .trim_start_matches(|x: char| !x.is_alphanumeric())
            .starts_with(c),
        None => r.contains(clave),
    }
}
fn medir(nombre: &str, gguf: &str, tok: &str) {
    medir_con(nombre, gguf, tok);
}

fn medir_con(nombre: &str, gguf: &str, tok: &str) {
    let g = Path::new(gguf);
    if !g.exists() {
        println!("\n  {nombre}: no esta {gguf}, lo salteo");
        return;
    }

    let construido: Result<Box<dyn MotorCargable>, _> =
        MotorPropio::nuevo(nombre, g, Path::new(tok)).map(|m| Box::new(m) as _);
    let m = match construido {
        Ok(m) => m,
        Err(e) => {
            println!("\n  {nombre}: no se pudo construir ({e})");
            return;
        }
    };

    let t = Instant::now();
    if let Err(e) = m.precalentar() {
        println!("\n  {nombre}: no se pudo cargar ({e})");
        return;
    }
    let carga = t.elapsed().as_millis();

    let disco = std::fs::metadata(g).map(|x| x.len() / 1048576).unwrap_or(0);
    println!("\n  ══ {nombre} ══  {disco} MB en disco · carga {carga} ms");

    let pedir = |texto: &str, max: u32| Peticion {
        modelo: nombre.into(),
        mensajes: vec![
            Mensaje {
                rol: "system".into(),
                contenido: "Eres un asistente preciso. Responde corto y en espanol.".into(),
            },
            Mensaje {
                rol: "user".into(),
                contenido: texto.into(),
            },
        ],
        temperatura: 0.0,
        max_tokens: max,
        sesion: String::new(),
    };

    // ── Velocidad: se aísla el decode restando dos corridas ────────────────
    // `--sin-velocidad` la saltea: con la máquina ocupada no vale, y son seis
    // generaciones que gastan CPU para nada.
    if !std::env::args().any(|a| a == "--sin-velocidad") {
        let _ = m.generar(&pedir("Hola.", 8));
        let corto = {
            let t = Instant::now();
            let r = m
                .generar(&pedir("Explica la gravedad.", 16))
                .expect("corto");
            (t.elapsed().as_millis() as f64, r.tokens_generados as f64)
        };
        let largo = {
            let t = Instant::now();
            let r = m
                .generar(&pedir("Explica la gravedad.", 96))
                .expect("largo");
            (t.elapsed().as_millis() as f64, r.tokens_generados as f64)
        };
        let decode = (largo.1 - corto.1) / ((largo.0 - corto.0) / 1000.0);
        let prefill = corto.0 - corto.1 / decode * 1000.0;

        // Dos repeticiones mas: una sola corrida dio 21,6 tok/s y otra 32,3 para
        // el MISMO modelo, asi que un valor suelto no sirve para comparar nada.
        let mut tasas = vec![decode];
        for _ in 0..2 {
            let a = {
                let t = Instant::now();
                let r = m.generar(&pedir("Explica la gravedad.", 16)).expect("a");
                (t.elapsed().as_millis() as f64, r.tokens_generados as f64)
            };
            let b = {
                let t = Instant::now();
                let r = m.generar(&pedir("Explica la gravedad.", 96)).expect("b");
                (t.elapsed().as_millis() as f64, r.tokens_generados as f64)
            };
            tasas.push((b.1 - a.1) / ((b.0 - a.0) / 1000.0));
        }
        tasas.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let mediana = tasas[tasas.len() / 2];

        println!(
            "  decode {mediana:.1} tok/s (de 3: {:.1} / {:.1} / {:.1}) · prefill {prefill:.0} ms",
            tasas[0], tasas[1], tasas[2],
        );
        let decode = mediana;
        println!(
            "  una respuesta de 40 tokens: ~{:.1} s",
            prefill / 1000.0 + 40.0 / decode
        );
    }

    // ── Acierto ────────────────────────────────────────────────────────────
    let mut bien = 0;
    let mut bien_15 = 0;
    let grande = std::env::args().any(|a| a == "--grande");
    let pruebas: Vec<_> = if grande {
        PRUEBAS.iter().chain(PRUEBAS_MAS).collect()
    } else {
        PRUEBAS.iter().collect()
    };
    println!();
    for (i, (pregunta, claves)) in pruebas.iter().enumerate() {
        let r = match m.generar(&pedir(pregunta, 40)) {
            Ok(r) => r.texto.to_lowercase(),
            Err(e) => {
                println!("    ERROR  {e}");
                continue;
            }
        };
        let ok = claves.iter().any(|c| coincide(&r, c));
        if ok {
            bien += 1;
            if i < PRUEBAS.len() {
                bien_15 += 1;
            }
        }
        let corta: String = r.replace('\n', " ").chars().take(70).collect();
        println!("    {}  {corta}", if ok { "OK" } else { "--" });
    }

    if grande {
        println!(
            "\n  aciertos: {bien}/{} (las 15 de siempre: {bien_15}/{})",
            pruebas.len(),
            PRUEBAS.len()
        );
    } else {
        println!("\n  aciertos: {bien}/{}", pruebas.len());
    }
}

fn main() {
    cosxamix::machine_load::antes_de_medir();
    // Por defecto compara los tres tamaños; con `--cuant` compara las
    // cuantizaciones del 3B, que es otra pregunta: ahí el modelo es el mismo y
    // lo único que cambia es cuántos bytes pesa cada peso.
    let cuant = std::env::args().any(|a| a == "--cuant");

    // El mismo modelo, los mismos formatos por tensor: el Q3_K_M oficial contra
    // el que sale de nuestro cuantizador (`examples/requantize.rs`).
    if std::env::args().any(|a| a == "--cuantizador") {
        for (nombre, gguf) in [
            (
                "3b-q3_k_m oficial",
                "modelos/qwen2.5-3b-instruct-q3_k_m.gguf",
            ),
            (
                "3b-q3_k_m nuestro",
                "modelos/qwen2.5-3b-q3_k_m-cosxamix.gguf",
            ),
        ] {
            medir_con(nombre, gguf, "modelos/tokenizer-3b.json");
        }
        return;
    }

    // Lo mismo en el 3B en F16 (`merge_gguf` une las dos partes oficiales):
    // ahí la batería distingue (DECISIONES §43 y §44).
    if std::env::args().any(|a| a == "--e8-3b") {
        for (nombre, gguf) in [
            ("3b f16", "modelos/qwen2.5-3b-instruct-fp16.gguf"),
            ("3b q3k (3,44 bits)", "modelos/sim2-3b-q3k.gguf"),
            ("3b q2k (2,63 bits)", "modelos/sim2-3b-q2k.gguf"),
            (
                "3b e8 + Hessiana, secuencial y en su métrica (2,06 bits)",
                "modelos/sim2-3b-e8hsm.gguf",
            ),
            (
                "3b e8 lo mismo, calibrado con chat (2,06 bits)",
                "modelos/sim2-3b-e8hsm-chat.gguf",
            ),
            ("3b q4k (4,5 bits)", "modelos/sim2-3b-q4k.gguf"),
            (
                "3b e8 residual en las raíces, con chat (3,125 bits)",
                "modelos/sim2-3b-e8r3.gguf",
            ),
            (
                "3b e8 residual doble, con chat (4,125 bits)",
                "modelos/sim2-3b-e8r4.gguf",
            ),
        ] {
            // `--solo=a,b`: solo los que llevan alguno de esos textos en el
            // archivo (la batería va a temperatura 0: lo ya medido no cambia).
            let solo = std::env::args().find_map(|a| a.strip_prefix("--solo=").map(String::from));
            if solo.is_some_and(|t| !t.split(',').any(|x| gguf.contains(x))) {
                continue;
            }
            medir_con(nombre, gguf, "modelos/tokenizer-3b.json");
        }
        return;
    }

    // Pesos como fórmulas (ROADMAP 12): el 0,5B en F16 contra sus copias con
    // todas las matrices de las capas por Q3_K, Q2_K, E8 girado y E8 con la
    // Hessiana, y de vuelta (`measure_lattice simular`). Mide la inteligencia
    // que deja cada esquema, sin kernel. E8 en el 0,5B escala de a 128 en las
    // filas de 896 (2,125 bits) y de a 256 en `ffn_down` (2,06).
    if std::env::args().any(|a| a == "--e8") {
        for (nombre, gguf) in [
            ("0.5b f16", "modelos/qwen2.5-0.5b-instruct-fp16.gguf"),
            ("0.5b q3k (3,44 bits)", "modelos/sim2-0.5b-q3k.gguf"),
            ("0.5b q2k (2,63 bits)", "modelos/sim2-0.5b-q2k.gguf"),
            ("0.5b e8 girado (~2,1 bits)", "modelos/sim2-0.5b-e8.gguf"),
            (
                "0.5b e8 + Hessiana (~2,1 bits)",
                "modelos/sim2-0.5b-e8h.gguf",
            ),
            (
                "0.5b e8 + Hessiana, secuencial y en su métrica (~2,1 bits)",
                "modelos/sim2-0.5b-e8hsm.gguf",
            ),
        ] {
            medir_con(nombre, gguf, "modelos/tokenizer.json");
        }
        return;
    }

    // La generación siguiente contra la de por defecto, en el mismo formato:
    // lo que se gana en acierto y lo que se paga en velocidad y memoria.
    if std::env::args().any(|a| a == "--qwen3") {
        for (nombre, gguf) in [
            ("qwen2.5-3b", "modelos/qwen2.5-3b-instruct-q3_k_m.gguf"),
            ("qwen3-4b", "modelos/qwen3-4b-instruct-2507-q3_k_m.gguf"),
        ] {
            let solo = std::env::args().find_map(|a| a.strip_prefix("--solo=").map(String::from));
            if solo.is_some_and(|t| !t.split(',').any(|x| gguf.contains(x))) {
                continue;
            }
            medir_con(nombre, gguf, "modelos/tokenizer-3b.json");
        }
        return;
    }

    // Más inteligencia con los mismos MB (DECISIONES §65): Qwen3-4B en los
    // formatos propios de 3,125 bits pesaría lo mismo que el 3B en Q3_K_M que
    // usa WinsiBot, y en Q3_K_M saca 14/15 contra 11/15.
    if std::env::args().any(|a| a == "--qwen3-cuant") {
        for (nombre, gguf) in [
            (
                "qwen2.5-3b q3_k_m (el de hoy)",
                "modelos/qwen2.5-3b-instruct-q3_k_m.gguf",
            ),
            ("qwen3-4b f16", "modelos/qwen3-4b-instruct-2507-f16.gguf"),
            (
                "qwen3-4b q3_k_m oficial",
                "modelos/qwen3-4b-instruct-2507-q3_k_m.gguf",
            ),
            (
                "qwen3-4b e8 residual en las raíces (3,125 bits)",
                "modelos/sim2-4b-e8r3hsm.gguf",
            ),
            (
                "qwen3-4b dos diccionarios de 12 bits (3,125 bits)",
                "modelos/sim2-4b-v12hsm.gguf",
            ),
            (
                "qwen3-4b v12 empaquetado (el formato del motor)",
                "modelos/qwen3-4b-instruct-2507-v12.gguf",
            ),
        ] {
            let solo = std::env::args().find_map(|a| a.strip_prefix("--solo=").map(String::from));
            if solo.is_some_and(|t| !t.split(',').any(|x| gguf.contains(x))) {
                continue;
            }
            medir_con(nombre, gguf, "modelos/tokenizer-3b.json");
        }
        return;
    }

    if cuant {
        // Los formatos IQ (IQ3_M, IQ2_XXS) no se leen todavía: el lector y los
        // kernels propios llegan hasta los k-quants clásicos. Q3K y Q2K son lo
        // más cercano disponible — misma idea de bajar bytes por peso, algo
        // peor en calidad por bit.
        for q in ["q2_k", "q3_k_m", "q4_k_m"] {
            medir(
                &format!("3b-{q}"),
                &format!("modelos/qwen2.5-3b-instruct-{q}.gguf"),
                "modelos/tokenizer-3b.json",
            );
        }
        return;
    }

    medir(
        "qwen2.5-0.5b",
        "modelos/qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "modelos/tokenizer.json",
    );
    medir(
        "qwen2.5-1.5b",
        "modelos/qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "modelos/tokenizer-1.5b.json",
    );
    medir(
        "qwen2.5-3b",
        "modelos/qwen2.5-3b-instruct-q4_k_m.gguf",
        "modelos/tokenizer-3b.json",
    );
}
