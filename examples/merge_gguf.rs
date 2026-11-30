//! Une un GGUF partido con gguf-split (`-00001-of-0000N.gguf`) en un solo
//! archivo, que es lo que abre el lector propio.
//!
//!     cargo run --release --example merge_gguf -- destino.gguf parte1.gguf parte2.gguf ...
//!
//! Cada parte es un GGUF completo con una porción de los tensores; los
//! metadatos van en la primera. Se copian los de la primera sin las claves
//! `split.*`, y los tensores de todas, en orden y sin tocar sus bytes.

use std::path::Path;

use cosxamix::gguf::{Gguf, Pesos};
use cosxamix::gguf_write::{Declaracion, Escritor};

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let Some((destino, partes)) = a.split_first().filter(|(_, p)| !p.is_empty()) else {
        return Err("uso: merge_gguf destino.gguf parte1.gguf parte2.gguf ...".into());
    };
    let abiertas: Vec<(Gguf, Pesos)> = partes
        .iter()
        .map(|p| {
            let g = Gguf::abrir(Path::new(p))?;
            let m = Pesos::abrir(&g, Path::new(p))?;
            Ok((g, m))
        })
        .collect::<Result<_, String>>()?;

    let mut e = Escritor::nuevo();
    let primera = &abiertas[0].0;
    let mut claves: Vec<&String> = primera.metadatos.keys().collect();
    claves.sort();
    for clave in claves {
        if !clave.starts_with("split.") && clave != "general.alignment" {
            e.meta(clave.clone(), primera.metadatos[clave].clone());
        }
    }
    // De qué parte sale cada tensor, en el orden en que se declaran.
    let mut origen = std::collections::HashMap::new();
    for (i, (g, _)) in abiertas.iter().enumerate() {
        for t in &g.tensores {
            if origen.insert(t.nombre.clone(), i).is_some() {
                return Err(format!("{} está en más de una parte", t.nombre));
            }
            e.tensor(Declaracion::nueva(t.nombre.clone(), &t.dims, t.tipo));
        }
    }
    let bytes = e.escribir(Path::new(destino), |d, w| {
        let (g, m) = &abiertas[origen[&d.nombre]];
        let info = g.tensor(&d.nombre).ok_or("se perdió un tensor")?;
        w.write_all(m.de(info)?).map_err(|x| x.to_string())
    })?;
    println!(
        "  {} tensores de {} partes, {:.2} GB, en {destino}",
        origen.len(),
        partes.len(),
        bytes as f64 / 1e9
    );
    Ok(())
}
