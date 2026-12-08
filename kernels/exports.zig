//! Los símbolos que ve Rust, con un sufijo.
//!
//! En x86-64 los kernels se compilan dos veces: `lib.zig` en baseline (SSE2,
//! corre en cualquier PC de 64 bits) sin sufijo, y `lib_v3.zig` para
//! x86-64-v3 (AVX2 + FMA) con `_v3`. Rust elige al arrancar según la CPU
//! (`src/kernels/zig.rs`). Es el mismo código fuente: lo que cambia son las
//! instrucciones que el compilador puede usar. En SSE2 un `@Vector(8, f32)`
//! son dos registros de 4.
//!
//! Antes había una sola copia, para x86-64-v3: en una PC sin AVX2 —un Celeron,
//! un Pentium, un Atom, justo el hardware débil al que apunta Cosxamix— el
//! binario con la feature `zig` moría con "instrucción ilegal" en el primer
//! kernel.
//!
//! En ARM hay una sola copia (baseline): NEON es parte de la base de ARMv8-A.

const dot = @import("dot.zig");
const classify = @import("classify.zig");
const q2k = @import("q2k.zig");
const q5k = @import("q5k.zig");
const blocks32 = @import("blocks32.zig");
const viterbi = @import("viterbi.zig");
const entropy = @import("entropy.zig");
const codebook = @import("codebook.zig");
const v12 = @import("v12.zig");

pub fn exportar(comptime sufijo: []const u8) void {
    @export(&dot.cosxamix_dot_f32, .{ .name = "cosxamix_dot_f32" ++ sufijo });
    @export(&dot.cosxamix_rmsnorm_f32, .{ .name = "cosxamix_rmsnorm_f32" ++ sufijo });
    @export(&q2k.cosxamix_q2k_zig, .{ .name = "cosxamix_q2k_zig" ++ sufijo });
    @export(&q5k.cosxamix_q5k_zig, .{ .name = "cosxamix_q5k_zig" ++ sufijo });
    @export(&blocks32.cosxamix_q5_0_zig, .{ .name = "cosxamix_q5_0_zig" ++ sufijo });
    @export(&blocks32.cosxamix_q8_0_zig, .{ .name = "cosxamix_q8_0_zig" ++ sufijo });
    @export(&viterbi.cosxamix_viterbi_zig, .{ .name = "cosxamix_viterbi_zig" ++ sufijo });
    @export(&entropy.cosxamix_entropia_zig, .{ .name = "cosxamix_entropia_zig" ++ sufijo });
    @export(&codebook.cosxamix_dic_mejores_zig, .{ .name = "cosxamix_dic_mejores_zig" ++ sufijo });
    @export(&v12.cosxamix_v12_fila_zig, .{ .name = "cosxamix_v12_fila_zig" ++ sufijo });
    @export(&v12.cosxamix_v12_filas4_zig, .{ .name = "cosxamix_v12_filas4_zig" ++ sufijo });
    @export(&classify.cosxamix_clasificar, .{ .name = "cosxamix_clasificar" ++ sufijo });
    @export(&dot.cosxamix_noop, .{ .name = "cosxamix_noop" ++ sufijo });
    @export(&dot.cosxamix_silu_f32, .{ .name = "cosxamix_silu_f32" ++ sufijo });
    @export(&dot.cosxamix_dot_i8_escalado_f32, .{ .name = "cosxamix_dot_i8_escalado_f32" ++ sufijo });
    @export(&dot.cosxamix_dot_q4k_i8_f32, .{ .name = "cosxamix_dot_q4k_i8_f32" ++ sufijo });
}
