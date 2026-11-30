//! El Viterbi del tokenizador unigram sobre un trie, en Zig (DECISIONES §57).
//!
//! La especificación ejecutable es `segmentar_rust` en `src/viterbi.rs`: las
//! mismas sumas en f64, el mismo `>` estricto y los finales en el mismo
//! orden, para dar los mismos tokens. Los hijos de un nodo se buscan con
//! `std.mem.indexOfScalar`, que Zig vectoriza cuando hay muchos.

const std = @import("std");

const NADA: u32 = 0xFFFF_FFFF;

pub const Trie = extern struct {
    raiz: [*]const u32,
    pieza: [*]const u32,
    desde: [*]const u32,
    hbyte: [*]const u8,
    hnodo: [*]const u32,
    logp: [*]const f32,
};

pub fn cosxamix_viterbi_zig(
    t: *const Trie,
    p: [*]const u8,
    n: usize,
    mejor: [*]f64,
    atras_i: [*]u32,
    atras_id: [*]u32,
    salida: [*]u32,
) callconv(.C) usize {
    const menos_inf = -std.math.inf(f64);
    mejor[0] = 0.0;
    @memset(mejor[1 .. n + 1], menos_inf);

    var i: usize = 0;
    while (i < n) : (i += 1) {
        const base = mejor[i];
        if (base == menos_inf) continue;
        var nodo = t.raiz[p[i]];
        var f = i + 1;
        while (true) {
            const id = t.pieza[nodo];
            if (id != NADA) {
                const s = base + @as(f64, t.logp[id]);
                if (s > mejor[f]) {
                    mejor[f] = s;
                    atras_i[f] = @intCast(i);
                    atras_id[f] = id;
                }
            }
            if (f == n) break;
            const a = t.desde[nodo];
            const b = t.desde[nodo + 1];
            const k = std.mem.indexOfScalar(u8, t.hbyte[a..b], p[f]) orelse break;
            nodo = t.hnodo[a + k];
            f += 1;
        }
    }

    var k: usize = 0;
    var f = n;
    while (f > 0) : (f = atras_i[f]) {
        salida[k] = atras_id[f];
        k += 1;
    }
    std.mem.reverse(u32, salida[0..k]);
    return k;
}
