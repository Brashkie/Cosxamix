//! Los kernels fusionados de Q5_0 y Q8_0 en Zig, con `@Vector`: AVX2 en
//! x86-64-v3, SSE2 en baseline y NEON en ARM64.
//!
//! Segunda versión (DECISIONES §56). La primera reducía cada bloque a un
//! escalar con `@reduce` y multiplicaba a 16 bits sin sumar de a pares: iba a
//! un tercio de los intrínsecos. Esta suma los productos de a pares en i32
//! —el patrón que LLVM reconoce como `vpmaddwd`, y en NEON como `smlal`—,
//! deja ocho sumas por bloque y acumula en un vector de ocho f32, como los
//! demás. En Q5_0 el quinto bit se reparte como en Rust: cada byte toma el
//! byte de `qh` que le toca y se compara con su máscara; el valor se arma ya
//! con su signo (`u − 16`) y no hace falta la suma de la entrada.
//!
//! Las especificaciones ejecutables son `scalar::dot_q5_0_i8` y
//! `scalar::dot_q8_0_i8` en `src/kernels/scalar.rs`.

const V32b = @Vector(32, u8);
const V32s = @Vector(32, i8);
const V32w = @Vector(32, i16);
const V16d = @Vector(16, i32);
const V8d = @Vector(8, i32);
const V8f = @Vector(8, f32);

inline fn leer_f16(p: [*]const u8) f32 {
    const bits = @as(u16, p[0]) | (@as(u16, p[1]) << 8);
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

fn indices(comptime n: usize, comptime desde: i32, comptime paso: i32) [n]i32 {
    var v: [n]i32 = undefined;
    for (0..n) |i| v[i] = desde + paso * @as(i32, @intCast(i));
    return v;
}

/// Los 32 productos de un bloque, sumados de a cuatro: ocho sumas en i32.
const builtin = @import("builtin");
const std = @import("std");

/// Con AVX2 se llama a las instrucciones de LLVM por su nombre: escrito con
/// `@Vector`, LLVM achicaba la multiplicación a 16 bits (`vpmullw`) y armaba
/// las sumas de a pares con mezclas, a un cuarto de velocidad. Se decide al
/// compilar: la copia baseline y la de ARM no las ven.
const con_avx2 = builtin.cpu.arch == .x86_64 and
    std.Target.x86.featureSetHas(builtin.cpu.features, .avx2);

extern fn @"llvm.x86.avx2.pmadd.ub.sw"(V32b, V32s) @Vector(16, i16);
extern fn @"llvm.x86.avx2.pmadd.wd"(@Vector(16, i16), @Vector(16, i16)) V8d;
extern fn @"llvm.x86.avx2.psign.b"(V32s, V32s) V32s;

inline fn ocho_sumas(w: V32s, x: V32s) V8d {
    if (con_avx2) {
        // |w| por x con el signo de w, como `dot_q8_0_i8_avx2`: la entrada
        // en [-127, 127].
        const abs_w: V32b = @bitCast(@"llvm.x86.avx2.psign.b"(w, w));
        const x_con_signo = @"llvm.x86.avx2.psign.b"(x, w);
        const unos: @Vector(16, i16) = @splat(1);
        return @"llvm.x86.avx2.pmadd.wd"(@"llvm.x86.avx2.pmadd.ub.sw"(abs_w, x_con_signo), unos);
    }
    const a: V32w = w;
    const b: V32w = x;
    // Pares e impares extendidos a 32 bits, multiplicados y sumados: es la
    // forma en que LLVM reconoce `vpmaddwd`. Multiplicar a 16 bits y después
    // sumar de a pares no lo reconocía y lo armaba con mezclas.
    const par = @as(V16d, @shuffle(i16, a, undefined, indices(16, 0, 2))) *
        @as(V16d, @shuffle(i16, b, undefined, indices(16, 0, 2))) +
        @as(V16d, @shuffle(i16, a, undefined, indices(16, 1, 2))) *
        @as(V16d, @shuffle(i16, b, undefined, indices(16, 1, 2)));
    // De 16 a 8: la mitad baja más la alta. Todo el bloque lleva la misma
    // escala, así que no importa qué sumas se juntan.
    return @shuffle(i32, par, undefined, indices(8, 0, 1)) +
        @shuffle(i32, par, undefined, indices(8, 8, 1));
}

inline fn reducir(v: V8f) f32 {
    return @reduce(.Add, v);
}

/// El byte `i` toma el byte `i / 8` de `qh`.
const reparto: [32]i32 = blk: {
    var v: [32]i32 = undefined;
    for (0..32) |i| v[i] = @intCast(i / 8);
    break :blk v;
};

/// Y se compara con el bit `i % 8`.
const mascaras: V32b = blk: {
    var v: [32]u8 = undefined;
    for (0..32) |i| v[i] = @as(u8, 1) << @intCast(i % 8);
    break :blk v;
};

pub fn cosxamix_q5_0_zig(
    bloques: [*]const u8,
    xq: [*]const i8,
    xe: [*]const f32,
    xs: [*]const f32,
    n_bloques: usize,
) callconv(.C) f32 {
    _ = xs;
    const nibble: @Vector(16, u8) = @splat(0x0F);
    const cuatro: @Vector(16, u3) = @splat(4);
    const cero: V32b = @splat(0);
    const dieciseis: V32b = @splat(16);
    var acc: V8f = @splat(0.0);
    var bl: usize = 0;
    while (bl < n_bloques) : (bl += 1) {
        const b = bloques + bl * 22;
        const qs: @Vector(16, u8) = (b + 6)[0..16].*;
        const nib: V32b = @shuffle(u8, qs & nibble, (qs >> cuatro) & nibble, indices(16, 0, 1) ++ indices(16, -1, -1));
        const qh: @Vector(4, u8) = (b + 2)[0..4].*;
        const h: V32b = @shuffle(u8, qh, undefined, reparto);
        const alto: V32b = @select(u8, (h & mascaras) != cero, dieciseis, cero);
        // u − 16 entra en i8: de −16 a 15.
        const u: V32s = @bitCast((nib | alto) -% dieciseis);
        const x: V32s = (xq + bl * 32)[0..32].*;
        const e: V8f = @splat(leer_f16(b) * xe[bl]);
        acc += @as(V8f, @floatFromInt(ocho_sumas(u, x))) * e;
    }
    return reducir(acc);
}

pub fn cosxamix_q8_0_zig(
    bloques: [*]const u8,
    xq: [*]const i8,
    xe: [*]const f32,
    xs: [*]const f32,
    n_bloques: usize,
) callconv(.C) f32 {
    _ = xs;
    var acc: V8f = @splat(0.0);
    var bl: usize = 0;
    while (bl < n_bloques) : (bl += 1) {
        const b = bloques + bl * 34;
        const w: V32s = @bitCast((b + 2)[0..32].*);
        const x: V32s = (xq + bl * 32)[0..32].*;
        const e: V8f = @splat(leer_f16(b) * xe[bl]);
        acc += @as(V8f, @floatFromInt(ocho_sumas(w, x))) * e;
    }
    return reducir(acc);
}

test "ocho_sumas da la suma de los productos, con y sin AVX2" {
    var w: [32]i8 = undefined;
    var x: [32]i8 = undefined;
    var semilla: u32 = 12345;
    var ronda: usize = 0;
    while (ronda < 200) : (ronda += 1) {
        var esperado: i32 = 0;
        for (0..32) |i| {
            semilla = semilla *% 1103515245 +% 12345;
            w[i] = @bitCast(@as(u8, @truncate(semilla >> 16)));
            semilla = semilla *% 1103515245 +% 12345;
            const v: i32 = @as(i32, @intCast((semilla >> 16) % 255)) - 127;
            x[i] = @intCast(v);
            esperado += @as(i32, w[i]) * @as(i32, x[i]);
        }
        const s = ocho_sumas(w, x);
        try std.testing.expectEqual(esperado, @reduce(.Add, s));
    }
}
