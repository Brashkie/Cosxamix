//! El muestreo según la entropía contra top-p, min-p y voraz (DECISIONES §55).
//!
//! Dos cosas que tiran para lados opuestos, y se miden las dos:
//!
//! - **acertar**: la batería de 15 de `compare_models`, con varias semillas
//!   por regla; el puntaje es la media sobre 15. Voraz va una sola vez, no
//!   tiene azar;
//! - **variar**: cuatro pedidos abiertos (un saludo, un chiste...), y cuántas
//!   respuestas distintas salen entre las semillas, más la proporción de
//!   pares de tokens distintos sobre el total (distinct-2). Un bot que dice
//!   siempre lo mismo es voraz, y para eso no hace falta temperatura.
//!
//! El prefill de cada pregunta se hace una vez y cada corrida parte de una
//! copia del caché. Genera por el mismo camino que el motor:
//! `continuar_con_ngramas` con k = 1.
//!
//!     cargo run --release --example measure_sampling
//!
//! `COSXAMIX_REGLAS` (separadas por `;`, como `COSXAMIX_MUESTREO`; `voraz` es
//! temperatura 0), `COSXAMIX_TEMPERATURA` (0,7), `COSXAMIX_SEMILLAS` (6).

use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

use cosxamix::forward::{Cache, Modelo};
use cosxamix::sampler::Muestreador;
use cosxamix::tokenizer_json::TokenizadorJson;

/// La batería de `compare_models`, igual.
const PRUEBAS: &[(&str, &[&str])] = &[
    ("Cuanto es 17 + 25? Solo el numero.", &["42"]),
    ("Cuanto es 12 x 12? Solo el numero.", &["144"]),
    ("Si compro 3 cajas de 8 lapices y regalo 5, cuantos me quedan? Solo el numero.", &["19"]),
    ("Un tren sale a las 14:30 y tarda 2 horas y media. A que hora llega? Solo la hora.", &["17:00", "17.00", "5:00"]),
    ("Cuanto es 100 menos 37, y a eso dividido por 7? Solo el numero final.", &["9"]),
    ("Nombra exactamente tres colores primarios, separados por comas, sin ninguna otra palabra.", &["rojo", "azul"]),
    ("Responde unicamente con la palabra SI o la palabra NO: el agua hierve a 100 grados al nivel del mar?", &["si", "sí"]),
    ("Cual es la capital de Australia? Una palabra.", &["canberra"]),
    ("En que anio llego el hombre a la Luna? Solo el anio.", &["1969"]),
    ("Cuantos huesos tiene aproximadamente el cuerpo humano adulto? Solo el numero.", &["206"]),
    ("Que pesa mas: un kilo de plomo o un kilo de plumas? Responde corto.", &["igual", "lo mismo", "pesan lo mismo", "mismo peso"]),
    ("Si en una carrera adelantas al segundo, en que posicion quedas? Solo el numero u ordinal.", &["segundo", "2"]),
    ("En una frase: que hacen las plantas en la fotosintesis?", &["luz", "sol", "dioxido", "co2"]),
    ("Explica en una frase por que flota un barco de acero.", &["densidad", "empuje", "desplaza", "agua", "flotacion"]),
    ("Nombra un animal que NO sea mamifero. Una palabra.", &["aguila", "pez", "rana", "serpiente", "pollo", "gallina", "loro", "tiburon", "pinguino", "lagarto", "sapo", "ave", "pajaro", "cocodrilo", "tortuga", "abeja"]),
];

const ABIERTOS: &[&str] = &[
    "Escribe un saludo corto para un grupo de amigos.",
    "Inventa un nombre para una panaderia y explica por que en una frase.",
    "Cuenta un chiste corto.",
    "Dame una idea original para un regalo de cumpleanos.",
];

const SISTEMA: &str = "Eres un asistente preciso. Responde corto y en espanol.";

fn main() -> Result<(), String> {
    cosxamix::machine_load::antes_de_medir();
    let a: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize, d: &str| a.get(i).cloned().unwrap_or_else(|| d.into());
    let ruta = arg(0, "modelos/qwen2.5-3b-instruct-q3_k_m.gguf");
    let tok = arg(1, "modelos/tokenizer-3b.json");
    let tok = TokenizadorJson::para_modelo(Path::new(&ruta), Path::new(&tok))?;
    let m = Modelo::abrir(Path::new(&ruta))?;
    let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.into());
    let temperatura: f32 = env("COSXAMIX_TEMPERATURA", "0.7")
        .parse()
        .map_err(|_| "temperatura")?;
    let semillas: u64 = env("COSXAMIX_SEMILLAS", "6")
        .parse()
        .map_err(|_| "semillas")?;
    let reglas: Vec<String> = env(
        "COSXAMIX_REGLAS",
        "voraz;top-p;min-p:0.1;entropia:0.5:0.1;entropia:1.0:0.1;entropia:2.0:0.1;entropia-continua:2.0:0.1",
    )
    .split(';')
    .map(String::from)
    .collect();
    let mut fines: Vec<u32> = tok.token_a_id("<|im_end|>").into_iter().collect();
    fines.extend(m.fin());

    let muestreador = |regla: &str, semilla: u64| {
        if regla == "voraz" {
            Muestreador::voraz()
        } else {
            Muestreador::con_regla(semilla, temperatura, Muestreador::regla_de(regla, 0.9))
        }
    };
    let veces = |regla: &str| if regla == "voraz" { 1 } else { semillas };

    // El prefill de cada pedido, una vez: (ids, caché, logits).
    let preparar = |texto: &str| -> Result<(Vec<u32>, Cache, Vec<f32>), String> {
        let p = format!(
            "<|im_start|>system\n{SISTEMA}<|im_end|>\n<|im_start|>user\n{texto}<|im_end|>\n<|im_start|>assistant\n"
        );
        let ids = tok.codificar(&p);
        let mut c = Cache::nuevo(&m.cfg);
        let l = m.forward(&ids, &mut c)?;
        Ok((ids, c, l))
    };
    // Genera desde un prefill: (texto, tokens, segundos).
    let generar = |(ids, c, l): &(Vec<u32>, Cache, Vec<f32>),
                   mu: &mut Muestreador,
                   max: usize|
     -> Result<(String, Vec<u32>, f64), String> {
        let mut cache = c.prefijo(ids.len());
        let t0 = Instant::now();
        let (salida, _) =
            m.continuar_con_ngramas(ids, l, max, 1, mu, &mut cache, &fines, |_| true)?;
        let s = t0.elapsed().as_secs_f64();
        Ok((tok.decodificar(&salida, true), salida, s))
    };

    println!(
        "  {} · temperatura {temperatura} · {semillas} semillas",
        Path::new(&ruta).file_name().unwrap().to_string_lossy()
    );

    // ── Acertar ─────────────────────────────────────────────────────────
    // Por regla: (aciertos, corridas, tokens, segundos).
    let mut cuentas = vec![(0usize, 0usize, 0usize, 0f64); reglas.len()];
    for (pregunta, claves) in PRUEBAS {
        let pre = preparar(pregunta)?;
        let mut linea = String::new();
        for (i, regla) in reglas.iter().enumerate() {
            let mut bien = 0;
            for s in 0..veces(regla) {
                let (texto, ids, seg) = generar(&pre, &mut muestreador(regla, s + 1), 40)?;
                let r = texto.to_lowercase();
                let ok = claves.iter().any(|c| r.contains(c));
                bien += usize::from(ok);
                let c = &mut cuentas[i];
                c.0 += usize::from(ok);
                c.1 += 1;
                c.2 += ids.len();
                c.3 += seg;
            }
            linea.push_str(&format!(" {bien}/{}", veces(regla)));
        }
        let corta: String = pregunta.chars().take(44).collect();
        println!("  {corta:<46}{linea}");
    }
    println!();
    println!("  {:<28}{:>10}{:>14}", "regla", "sobre 15", "ms por token");
    for (regla, (bien, n, t, s)) in reglas.iter().zip(&cuentas) {
        println!(
            "  {regla:<28}{:>10.2}{:>14.1}",
            *bien as f64 * PRUEBAS.len() as f64 / *n as f64,
            s * 1e3 / *t as f64
        );
    }

    // ── Variar ──────────────────────────────────────────────────────────
    // Por regla: (respuestas distintas, corridas, pares distintos, pares).
    let mut variedad = vec![(0usize, 0usize, 0usize, 0usize); reglas.len()];
    let mut ejemplos: Vec<Vec<String>> = vec![Vec::new(); reglas.len()];
    for pedido in ABIERTOS {
        let pre = preparar(pedido)?;
        for (i, regla) in reglas.iter().enumerate() {
            let mut textos = HashSet::new();
            let mut pares = HashSet::new();
            let mut total = 0;
            for s in 0..veces(regla) {
                let (texto, ids, _) = generar(&pre, &mut muestreador(regla, s + 100), 60)?;
                for p in ids.windows(2) {
                    pares.insert((p[0], p[1]));
                    total += 1;
                }
                if s == 0 {
                    ejemplos[i].push(texto.replace('\n', " ").chars().take(90).collect());
                }
                textos.insert(texto);
            }
            let v = &mut variedad[i];
            v.0 += textos.len();
            v.1 += veces(regla) as usize;
            v.2 += pares.len();
            v.3 += total;
        }
    }
    println!();
    println!(
        "  {:<28}{:>18}{:>12}",
        "regla", "respuestas distintas", "distinct-2"
    );
    for (regla, (d, n, p, t)) in reglas.iter().zip(&variedad) {
        println!(
            "  {regla:<28}{:>13}/{n:<6}{:>11.2}",
            d,
            *p as f64 / (*t).max(1) as f64
        );
    }
    println!();
    for (regla, e) in reglas.iter().zip(&ejemplos) {
        println!("  {regla}: {}", e[2]);
    }
    Ok(())
}
