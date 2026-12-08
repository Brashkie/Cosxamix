// SPDX-License-Identifier: GPL-3.0-or-later
//! Los registros del servidor, sin `tracing` ni `tracing-subscriber`.
//!
//! Cosxamix registra desde un solo crate, en pocas líneas por pedido: no
//! hacen falta spans, suscriptores ni filtros por módulo. Una línea es
//!
//! ```text
//! 2026-12-07T15:04:05.123Z  INFO modelo caliente ms=1088
//! ```
//!
//! y va entera a la salida estándar con una sola escritura, así que dos hilos
//! no mezclan sus líneas. El nivel sale de `RUST_LOG` (ver
//! [`nivel_de_entorno`]); lo que queda debajo no se formatea.

use std::fmt;
use std::io::Write;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
#[repr(u8)]
pub enum Nivel {
    Error = 1,
    Warn = 2,
    Info = 3,
    Debug = 4,
    Trace = 5,
}

impl Nivel {
    fn etiqueta(self) -> &'static str {
        match self {
            Nivel::Error => "ERROR",
            Nivel::Warn => " WARN",
            Nivel::Info => " INFO",
            Nivel::Debug => "DEBUG",
            Nivel::Trace => "TRACE",
        }
    }
}

static MAXIMO: AtomicU8 = AtomicU8::new(Nivel::Info as u8);

/// Fija el nivel más detallado que se escribe.
pub fn iniciar(nivel: Nivel) {
    MAXIMO.store(nivel as u8, Ordering::Relaxed);
}

/// Si un registro de este nivel se escribe.
#[inline]
pub fn activo(nivel: Nivel) -> bool {
    nivel as u8 <= MAXIMO.load(Ordering::Relaxed)
}

/// El nivel de `RUST_LOG`: `error`, `warn`, `info` (el de siempre), `debug` o
/// `trace`. Con la forma de `env-filter` (`cosxamix=debug,axum=warn`) se toma
/// el más detallado que aparezca.
pub fn nivel_de_entorno() -> Nivel {
    std::env::var("RUST_LOG").map_or(Nivel::Info, |v| nivel_de(&v))
}

fn nivel_de(v: &str) -> Nivel {
    v.split([',', '='])
        .filter_map(|p| match p.trim().to_ascii_lowercase().as_str() {
            "error" => Some(Nivel::Error),
            "warn" => Some(Nivel::Warn),
            "info" => Some(Nivel::Info),
            "debug" => Some(Nivel::Debug),
            "trace" => Some(Nivel::Trace),
            _ => None,
        })
        .max()
        .unwrap_or(Nivel::Info)
}

/// Año, mes, día, hora, minuto, segundo y milisegundo en UTC de `ms` desde
/// 1970 (el algoritmo de días civiles de Howard Hinnant).
fn fecha(ms: u64) -> (i64, u32, u32, u32, u32, u32, u32) {
    let dias = (ms / 86_400_000) as i64;
    let resto = ms % 86_400_000;
    let z = dias + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let a = yoe + era * 400 + i64::from(m <= 2);
    (
        a,
        m,
        d,
        (resto / 3_600_000) as u32,
        (resto / 60_000 % 60) as u32,
        (resto / 1000 % 60) as u32,
        (resto % 1000) as u32,
    )
}

/// Escribe una línea. Se llama desde las macros, que ya miraron el nivel.
pub fn registrar(nivel: Nivel, args: fmt::Arguments<'_>) {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64);
    let (a, m, d, h, mi, s, mil) = fecha(ms);
    let linea = format!(
        "{a:04}-{m:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{mil:03}Z {} {args}\n",
        nivel.etiqueta()
    );
    let _ = std::io::stdout().lock().write_all(linea.as_bytes());
}

/// Un registro de nivel `info`, con la sintaxis de `format!`.
#[macro_export]
macro_rules! info {
    ($($t:tt)*) => {
        if $crate::logging::activo($crate::logging::Nivel::Info) {
            $crate::logging::registrar($crate::logging::Nivel::Info, format_args!($($t)*))
        }
    };
}

/// Un registro de nivel `warn`, con la sintaxis de `format!`.
#[macro_export]
macro_rules! aviso {
    ($($t:tt)*) => {
        if $crate::logging::activo($crate::logging::Nivel::Warn) {
            $crate::logging::registrar($crate::logging::Nivel::Warn, format_args!($($t)*))
        }
    };
}

/// Un registro de nivel `debug`, con la sintaxis de `format!`.
#[macro_export]
macro_rules! detalle {
    ($($t:tt)*) => {
        if $crate::logging::activo($crate::logging::Nivel::Debug) {
            $crate::logging::registrar($crate::logging::Nivel::Debug, format_args!($($t)*))
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn las_fechas_conocidas() {
        assert_eq!(fecha(0), (1970, 1, 1, 0, 0, 0, 0));
        // 2000-02-29T12:34:56.789Z, un 29 de febrero de año bisiesto por 400.
        assert_eq!(fecha(951_827_696_789), (2000, 2, 29, 12, 34, 56, 789));
        // 2026-12-31T23:59:59.999Z.
        assert_eq!(fecha(1_798_761_599_999), (2026, 12, 31, 23, 59, 59, 999));
    }

    #[test]
    fn el_nivel_de_rust_log() {
        assert_eq!(nivel_de("warn"), Nivel::Warn);
        assert_eq!(nivel_de("cosxamix=debug,axum=warn"), Nivel::Debug);
        assert_eq!(nivel_de("cualquier cosa"), Nivel::Info);
    }
}
