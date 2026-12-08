// SPDX-License-Identifier: GPL-3.0-or-later
//
//! El producto de una fila de pesos en v12 con una entrada en i8, en Zig
//! (DECISIONES §66). El contrato y la especificación ejecutable están en
//! src/v12.rs (`fila_referencia`): por bloque, los dos productos enteros
//! exactos `d1` y `d2`; `c = (s · paso) · xe` en f32; `total += d · c` en
//! f64 (productos exactos), y al final `total` a f32.
//!
//! Con `@Vector(8, i32)` por grupo de 8: los enteros se pueden sumar en
//! cualquier orden sin cambiar nada, así que el compilador vectoriza libre.
//! El f16 se decodifica a mano, para no depender de compiler-rt.

const V = @Vector(8, i32);
const B = @Vector(8, i8);

fn f16_a_f32(h: u16) f32 {
    const signo: u32 = @as(u32, h & 0x8000) << 16;
    const exp: u32 = (h >> 10) & 0x1F;
    const man: u32 = h & 0x3FF;
    if (exp == 0) {
        // Cero o subnormal: man · 2^-24, exacto.
        const v: f32 = @as(f32, @floatFromInt(man)) * (1.0 / 16777216.0);
        return if (signo != 0) -v else v;
    }
    const bits: u32 = if (exp == 31)
        signo | 0x7F800000 | (man << 13)
    else
        signo | ((exp + 112) << 23) | (man << 13);
    return @bitCast(bits);
}

fn punto(t: [*]const i8, i: usize) V {
    const p: B = t[8 * i ..][0..8].*;
    return @intCast(p);
}

pub fn cosxamix_v12_fila_zig(
    t1: [*]const i8,
    t2: [*]const i8,
    pasos: [*]const f32,
    fila: [*]const u8,
    bloques: usize,
    xq: [*]const i8,
    xe: [*]const f32,
) callconv(.c) f32 {
    var total: f64 = 0;
    var b: usize = 0;
    while (b < bloques) : (b += 1) {
        const bl = fila + 100 * b;
        var a1: V = @splat(0);
        var a2: V = @splat(0);
        var g: usize = 0;
        while (g < 32) : (g += 1) {
            const v: u32 = @as(u32, bl[3 * g]) | @as(u32, bl[3 * g + 1]) << 8 | @as(u32, bl[3 * g + 2]) << 16;
            const xb: B = xq[256 * b + 8 * g ..][0..8].*;
            const x: V = @intCast(xb);
            a1 += x * punto(t1, v & 0xFFF);
            a2 += x * punto(t2, v >> 12);
        }
        const d1: i32 = @reduce(.Add, a1);
        const d2: i32 = @reduce(.Add, a2);
        const s1 = f16_a_f32(@as(u16, bl[96]) | @as(u16, bl[97]) << 8);
        const s2 = f16_a_f32(@as(u16, bl[98]) | @as(u16, bl[99]) << 8);
        const c1: f32 = s1 * pasos[0] * xe[b];
        const c2: f32 = s2 * pasos[1] * xe[b];
        total += @as(f64, @floatFromInt(d1)) * @as(f64, c1);
        total += @as(f64, @floatFromInt(d2)) * @as(f64, c2);
    }
    return @floatCast(total);
}

/// La misma cuenta con 4 entradas a la vez (el prefill): los puntos de cada
/// grupo se buscan una vez y sirven para las 4. La entrada `r` empieza en
/// `xq + r · 256 · bloques` y sus escalas en `xe + r · bloques`.
pub fn cosxamix_v12_filas4_zig(
    t1: [*]const i8,
    t2: [*]const i8,
    pasos: [*]const f32,
    fila: [*]const u8,
    bloques: usize,
    xq: [*]const i8,
    xe: [*]const f32,
    salida: [*]f32,
) callconv(.c) void {
    const largo = 256 * bloques;
    var total = [4]f64{ 0, 0, 0, 0 };
    var b: usize = 0;
    while (b < bloques) : (b += 1) {
        const bl = fila + 100 * b;
        var a1 = [4]V{ @splat(0), @splat(0), @splat(0), @splat(0) };
        var a2 = [4]V{ @splat(0), @splat(0), @splat(0), @splat(0) };
        var g: usize = 0;
        while (g < 32) : (g += 1) {
            const v: u32 = @as(u32, bl[3 * g]) | @as(u32, bl[3 * g + 1]) << 8 | @as(u32, bl[3 * g + 2]) << 16;
            const q1 = punto(t1, v & 0xFFF);
            const q2 = punto(t2, v >> 12);
            inline for (0..4) |r| {
                const xb: B = xq[r * largo + 256 * b + 8 * g ..][0..8].*;
                const x: V = @intCast(xb);
                a1[r] += x * q1;
                a2[r] += x * q2;
            }
        }
        const s1 = f16_a_f32(@as(u16, bl[96]) | @as(u16, bl[97]) << 8);
        const s2 = f16_a_f32(@as(u16, bl[98]) | @as(u16, bl[99]) << 8);
        inline for (0..4) |r| {
            const d1: i32 = @reduce(.Add, a1[r]);
            const d2: i32 = @reduce(.Add, a2[r]);
            const e = xe[r * bloques + b];
            const c1: f32 = s1 * pasos[0] * e;
            const c2: f32 = s2 * pasos[1] * e;
            total[r] += @as(f64, @floatFromInt(d1)) * @as(f64, c1);
            total[r] += @as(f64, @floatFromInt(d2)) * @as(f64, c2);
        }
    }
    inline for (0..4) |r| salida[r] = @floatCast(total[r]);
}
