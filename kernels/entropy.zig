//! Las sumas de la entropía de softmax(logits), en Zig (DECISIONES §58).
//!
//! La misma exponencial propia en f32 que `kernels/entropy.c` —2^t con el
//! redondeo del número mágico y un polinomio de grado 6—, con `@Vector(8,
//! f32)`: AVX2 en x86-64-v3, dos SSE en baseline, NEON en ARM64. Da el
//! máximo, S = Σ e^d y D = Σ d·e^d; el logaritmo lo hace Rust.

const V = @Vector(8, f32);
const Vi = @Vector(8, i32);

inline fn exp_propia(d: V) V {
    const x = @max(d, @as(V, @splat(-87.0)));
    const t = x * @as(V, @splat(1.44269504));
    const magico: V = @splat(12582912.0);
    const r = (t + magico) - magico;
    const f = t - r;
    var p: V = @splat(1.5403530e-4);
    p = p * f + @as(V, @splat(1.3333558e-3));
    p = p * f + @as(V, @splat(9.6181291e-3));
    p = p * f + @as(V, @splat(5.5504109e-2));
    p = p * f + @as(V, @splat(2.4022651e-1));
    p = p * f + @as(V, @splat(6.9314718e-1));
    p = p * f + @as(V, @splat(1.0));
    const ri: Vi = @intFromFloat(r);
    const bits: Vi = (ri + @as(Vi, @splat(127))) << @splat(23);
    return p * @as(V, @bitCast(bits));
}

pub fn cosxamix_entropia_zig(l: [*]const f32, n: usize, salida: [*]f32) callconv(.C) void {
    var m: V = @splat(-3.0e38);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) m = @max(m, @as(V, l[i..][0..8].*));
    var max = @reduce(.Max, m);
    var j = i;
    while (j < n) : (j += 1) max = @max(max, l[j]);

    const vmax: V = @splat(max);
    var s: V = @splat(0.0);
    var sd: V = @splat(0.0);
    i = 0;
    while (i + 8 <= n) : (i += 8) {
        const d = @as(V, l[i..][0..8].*) - vmax;
        const e = exp_propia(d);
        s += e;
        sd += d * e;
    }
    var total_s = @reduce(.Add, s);
    var total_d = @reduce(.Add, sd);
    while (i < n) : (i += 1) {
        var d: V = @splat(0.0);
        d[0] = l[i] - max;
        const e = exp_propia(d)[0];
        total_s += e;
        total_d += d[0] * e;
    }
    salida[0] = max;
    salida[1] = total_s;
    salida[2] = total_d;
}
