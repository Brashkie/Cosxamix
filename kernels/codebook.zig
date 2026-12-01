// SPDX-License-Identifier: GPL-3.0-or-later
//
//! La búsqueda en un diccionario de 8 dimensiones, en Zig (DECISIONES §63).
//! El contrato y la especificación ejecutable están en
//! src/kernels/codebook.rs: `s = −medio[p]` y después
//! `s = fma(y[l], c[l·n + p], s)` para `l` de 0 a 7; gana el mayor `s`, el de
//! menor índice si empatan.
//!
//! De a 64 puntos con `@Vector(8, f32)`: 8 acumuladores con las coordenadas
//! por fuera, `@mulAdd` explícito y el máximo de cada carril en dos cadenas.
//! Rust usa solo la copia de x86-64-v3; en baseline `@mulAdd` no tiene
//! instrucción y sería una llamada por carril.

const V = @Vector(8, f32);
const I = @Vector(8, u32);

pub fn cosxamix_dic_mejores_zig(
    c: [*]const f32,
    medio: [*]const f32,
    n: usize,
    y: [*]const f32,
    m: usize,
    salida: [*]u32,
) callconv(.c) void {
    const ocho: I = @splat(8);
    const menos_inf: V = @splat(-std_inf);
    var q: usize = 0;
    while (q < m) : (q += 1) {
        var mejor = [2]V{ menos_inf, menos_inf };
        var indice = [2]I{ @splat(0), @splat(0) };
        var p8: I = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
        var p: usize = 0;
        while (p < n) : (p += 64) {
            var s: [8]V = undefined;
            inline for (0..8) |v| {
                const mv: V = medio[p + 8 * v ..][0..8].*;
                s[v] = -mv;
            }
            inline for (0..8) |l| {
                const yl: V = @splat(y[8 * q + l]);
                const fila = c + l * n + p;
                inline for (0..8) |v| {
                    const cv: V = fila[8 * v ..][0..8].*;
                    s[v] = @mulAdd(V, yl, cv, s[v]);
                }
            }
            inline for (0..8) |v| {
                const k = v & 1;
                const gana = s[v] > mejor[k];
                mejor[k] = @select(f32, gana, s[v], mejor[k]);
                indice[k] = @select(u32, gana, p8, indice[k]);
                p8 += ocho;
            }
        }
        var rv: f32 = mejor[0][0];
        var ri: u32 = indice[0][0];
        inline for (0..2) |k| {
            inline for (0..8) |j| {
                const v = mejor[k][j];
                const i = indice[k][j];
                if (v > rv or (v == rv and i < ri)) {
                    rv = v;
                    ri = i;
                }
            }
        }
        salida[q] = ri;
    }
}

const std_inf = @as(f32, @bitCast(@as(u32, 0x7f800000)));
