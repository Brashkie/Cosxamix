// SPDX-License-Identifier: GPL-3.0-or-later
//
// Las sumas de la entropia de softmax(logits), en C (DECISIONES §58).
//
// H = ln S - D / S, con S = sum e^d, D = sum d e^d y d = l - max. Este kernel
// da max, S y D; el logaritmo lo hace Rust una vez. Es el recorrido que hace
// la compuerta por entropia del muestreador sobre los 151.936 logits de un
// Qwen, una vez por token.
//
// La exponencial es propia y en f32, la misma en todas las copias: 2^t con
// t = d * log2(e), redondeado con el numero magico 1,5 * 2^23 (sin libm: los
// kernels no enlazan la biblioteca de C), y 2^f con f en [-0,5, 0,5] por un
// polinomio de grado 6, error relativo ~1e-7. d se recorta a -87.
//
// Bucles comunes de a 8 carriles, que clang vectoriza; en x86-64 con AVX2.
// La referencia es `sampler::entropia`, en f64 con la `exp` de la biblioteca.

#include <stddef.h>

#if defined(__x86_64__)
#define VEC __attribute__((target("avx2,fma")))
#else
#define VEC
#endif

#define CARRILES 8

VEC static inline float exp_propia(float d) {
    float x = d < -87.0f ? -87.0f : d;
    float t = x * 1.44269504f;
    float r = (t + 12582912.0f) - 12582912.0f;
    float f = t - r;
    float p = 1.5403530e-4f;
    p = p * f + 1.3333558e-3f;
    p = p * f + 9.6181291e-3f;
    p = p * f + 5.5504109e-2f;
    p = p * f + 2.4022651e-1f;
    p = p * f + 6.9314718e-1f;
    p = p * f + 1.0f;
    union {
        int i;
        float f;
    } e;
    e.i = ((int)r + 127) << 23;
    return p * e.f;
}

VEC void cosxamix_entropia_c(const float *l, size_t n, float *salida) {
    float m[CARRILES];
    for (int k = 0; k < CARRILES; k++) m[k] = -3.0e38f;
    size_t i = 0;
    for (; i + CARRILES <= n; i += CARRILES)
        for (int k = 0; k < CARRILES; k++) m[k] = l[i + k] > m[k] ? l[i + k] : m[k];
    float max = -3.0e38f;
    for (int k = 0; k < CARRILES; k++) max = m[k] > max ? m[k] : max;
    for (; i < n; i++) max = l[i] > max ? l[i] : max;

    float s[CARRILES] = {0}, sd[CARRILES] = {0};
    i = 0;
    for (; i + CARRILES <= n; i += CARRILES)
        for (int k = 0; k < CARRILES; k++) {
            float d = l[i + k] - max;
            float e = exp_propia(d);
            s[k] += e;
            sd[k] += d * e;
        }
    float S = 0.0f, D = 0.0f;
    for (int k = 0; k < CARRILES; k++) {
        S += s[k];
        D += sd[k];
    }
    for (; i < n; i++) {
        float d = l[i] - max;
        float e = exp_propia(d);
        S += e;
        D += d * e;
    }
    salida[0] = max;
    salida[1] = S;
    salida[2] = D;
}
