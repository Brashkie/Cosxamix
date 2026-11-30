//! La especulativa de punta a punta (DECISIONES §50).
//!
//! Para cada prompt, en voraz: el 3B solo ([`Modelo::generar`]) y con el 0,5B
//! de borrador ([`Modelo::generar_especulativo`]) con k = 1, 2 y 3,
//! alternados prompt por prompt para que la máquina pese igual en todos.
//! Comprueba que la salida sea la misma token por token —la especulativa no
//! puede cambiar la respuesta— y suma tiempo y tokens. El tiempo incluye el
//! prefill de los dos modelos, que es lo que paga quien la use.
//!
//! Los prompts no son los de `measure_lattice conversar`, con los que se
//! midió la aceptación en §48 y §49. Los cuatro últimos piden reescribir un
//! texto dado, que es donde los n-gramas encuentran.
//!
//! Con `COSXAMIX_BORRADOR=ngramas`, el borrador son los n-gramas del mismo
//! texto ([`Modelo::generar_con_ngramas`], DECISIONES §51), con k = 1, 2 y 3,
//! y el modelo chico no se carga. Con `COSXAMIX_TEMPERATURA=0.7`, con
//! temperatura y top-p 0,9 como el motor (DECISIONES §52): las respuestas ya
//! no coinciden token a token —solo en distribución— y no se comparan.
//!
//!     cargo run --release --example measure_speculative
//!     cargo run --release --example measure_speculative -- grande.gguf chico.gguf tokenizer.json

use std::path::Path;
use std::time::Instant;

use cosxamix::forward::{Cache, Modelo};
use cosxamix::sampler::Muestreador;
use cosxamix::tokenizer_json::TokenizadorJson;

const PROMPTS: &[&str] = &[
    "¿Por qué el cielo es azul? Explícalo en un párrafo.",
    "Escribe una función en Python que diga si un número es primo.",
    "Dame tres consejos para dormir mejor.",
    "¿Cuál es la diferencia entre un virus y una bacteria?",
    "Resume la historia de la imprenta en cinco líneas.",
    "Si tengo 3 manzanas y compro el doble de las que tengo, ¿cuántas tengo?",
    "Explain what a hash table is and when to use one.",
    "Write a short polite email asking to reschedule a meeting.",
    "What are the main causes of inflation?",
    "List the planets of the solar system in order.",
    "Explique em poucas palavras o que é fotossíntese.",
    "Quais são os benefícios de aprender um segundo idioma?",
    "Corrige la ortografía de este texto y devuélvelo entero: «Ayer fuimos al mercado y conpramos tomates, sebollas y un poco de queso. Despues caminamos asta el parque y nos sentamos a descansar devajo de un arbol.»",
    "Convierte esta función de JavaScript a Python: function suma(lista) { let total = 0; for (const x of lista) { total += x; } return total; } function promedio(lista) { return suma(lista) / lista.length; }",
    "Rewrite this paragraph in a more formal tone, keeping all the information: Hey team, the meeting is moved to Friday at 3pm because Mark can't make it on Thursday. Please bring your reports and the budget numbers for the next quarter.",
    "Pon en una lista numerada los pasos de esta receta: se hierve el agua, se agrega la sal, se echan los fideos, se cocinan diez minutos, se escurren y se sirven con salsa de tomate.",
];

const MAX: usize = 128;

fn main() -> Result<(), String> {
    cosxamix::machine_load::antes_de_medir();
    let a: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize, d: &str| a.get(i).cloned().unwrap_or_else(|| d.into());
    let grande = arg(0, "modelos/qwen2.5-3b-instruct-q3_k_m.gguf");
    let chico = arg(1, "modelos/qwen2.5-0.5b-instruct-q4_k_m.gguf");
    let tok = arg(2, "modelos/tokenizer-3b.json");
    let tok = TokenizadorJson::para_modelo(Path::new(&grande), Path::new(&tok))?;
    let g = Modelo::abrir(Path::new(&grande))?;
    let ngramas = std::env::var("COSXAMIX_BORRADOR").is_ok_and(|v| v == "ngramas");
    let c = if ngramas {
        None
    } else {
        Some(Modelo::abrir(Path::new(&chico))?)
    };

    let ks: &[usize] = &[1, 2, 3];
    let temperatura: f32 = std::env::var("COSXAMIX_TEMPERATURA")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);
    let muestreador = |n: usize| Muestreador::nuevo(n as u64 + 1, temperatura, 0.9);
    // (segundos, tokens) del 3B solo y de cada k; (aceptados, propuestos).
    let mut solo = (0f64, 0usize);
    let mut espec = vec![(0f64, 0usize); ks.len()];
    let mut acept = vec![(0usize, 0usize); ks.len()];
    let mut distintas = 0;
    // (prefill, borrador, verificar en ms; rondas) por k.
    let mut partes = vec![(0f64, 0f64, 0f64, 0usize); ks.len()];
    // (tokens sin borrador, ms) por k, con n-gramas.
    let mut solos = vec![(0usize, 0f64); ks.len()];

    // Un calentamiento: el primer forward paga mapear los pesos.
    {
        let ids = tok.codificar("<|im_start|>user\nhola<|im_end|>\n<|im_start|>assistant\n");
        g.generar(
            &ids,
            4,
            &mut Muestreador::voraz(),
            &mut Cache::nuevo(&g.cfg),
            |_| true,
        )?;
        if let Some(c) = &c {
            c.generar(
                &ids,
                4,
                &mut Muestreador::voraz(),
                &mut Cache::nuevo(&c.cfg),
                |_| true,
            )?;
        }
    }

    for (n, p) in PROMPTS.iter().enumerate() {
        let prompt = format!(
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n"
        );
        let ids = tok.codificar(&prompt);

        let t0 = Instant::now();
        let base = g.generar(
            &ids,
            MAX,
            &mut muestreador(n),
            &mut Cache::nuevo(&g.cfg),
            |_| true,
        )?;
        solo.0 += t0.elapsed().as_secs_f64();
        solo.1 += base.len();

        let mut linea = format!(
            "  {:>2}. {:>3} tokens, solo {:5.2} s",
            n + 1,
            base.len(),
            t0.elapsed().as_secs_f64()
        );
        for (i, k) in ks.iter().enumerate() {
            let t0 = Instant::now();
            let (salida, e) = match &c {
                Some(c) => g.generar_especulativo(
                    c,
                    &ids,
                    MAX,
                    *k,
                    &mut Cache::nuevo(&g.cfg),
                    &mut Cache::nuevo(&c.cfg),
                    |_| true,
                )?,
                None => g.generar_con_ngramas(
                    &ids,
                    MAX,
                    *k,
                    &mut muestreador(n),
                    &mut Cache::nuevo(&g.cfg),
                    |_| true,
                )?,
            };
            solos[i].0 += e.solos;
            solos[i].1 += e.ms_solo;
            let s = t0.elapsed().as_secs_f64();
            espec[i].0 += s;
            espec[i].1 += salida.len();
            let (ac, pr) = (e.aceptados, e.propuestos);
            acept[i].0 += ac;
            acept[i].1 += pr;
            partes[i].0 += e.ms_prefill;
            partes[i].1 += e.ms_borrador;
            partes[i].2 += e.ms_verificar;
            partes[i].3 += e.rondas;
            let igual = temperatura > 0.0 || salida == base;
            if !igual {
                distintas += 1;
                let comun = salida.iter().zip(&base).take_while(|(a, b)| a == b).count();
                println!(
                    "     k = {k}: DISTINTA desde el token {comun} ({} contra {} tokens)",
                    salida.len(),
                    base.len()
                );
            }
            linea += &format!(
                ", k={k} {s:5.2} s ({:.0}%)",
                ac as f64 * 100.0 / pr.max(1) as f64
            );
        }
        println!("{linea}");
    }

    let tps = |(s, t): (f64, usize)| t as f64 / s;
    let modo = if temperatura > 0.0 {
        format!("temperatura {temperatura} y top-p 0,9")
    } else {
        String::from("voraz")
    };
    println!("\n  {} prompts, hasta {MAX} tokens, {modo}:", PROMPTS.len());
    println!("  3B solo:        {:5.2} tok/s", tps(solo));
    for (i, k) in ks.iter().enumerate() {
        println!(
            "  con borrador k={k}: {:5.2} tok/s  {:.2}x  (acepta el {:.1}% de lo propuesto)",
            tps(espec[i]),
            tps(espec[i]) / tps(solo),
            acept[i].0 as f64 * 100.0 / acept[i].1.max(1) as f64
        );
    }
    for (i, k) in ks.iter().enumerate() {
        let (p, b, v, r) = partes[i];
        let r = r.max(1) as f64;
        println!(
            "  k={k}: por ronda {:.1} ms de borrador y {:.1} de verificar; prefill {:.0} ms en total; {:.0} ms fuera de eso",
            b / r,
            v / r,
            p,
            espec[i].0 * 1e3 - p - b - v - solos[i].1
        );
        if ngramas {
            println!(
                "       {} rondas con borrador y {} tokens sin él ({:.1} ms cada uno)",
                partes[i].3,
                solos[i].0,
                solos[i].1 / solos[i].0.max(1) as f64
            );
        }
    }
    println!("  salidas distintas de la del 3B solo: {distintas}");
    Ok(())
}
