// SPDX-License-Identifier: GPL-3.0-or-later
//
// El producto de una fila de pesos en v12 con una entrada en i8, en C con
// intrinsecos AVX2 (DECISIONES §66). El contrato y la especificacion
// ejecutable estan en src/v12.rs (`fila_referencia`):
//
//   por bloque de 256 pesos (100 bytes: 32 grupos de 3 bytes con
//   i1 | i2 << 12, y las escalas s1 y s2 en f16),
//     d1 = suma de xq * t1[i1], d2 = suma de xq * t2[i2]   (enteros exactos)
//     c1 = (s1 * pasos[0]) * xe[b], c2 = (s2 * pasos[1]) * xe[b]   (en f32)
//     total += (double)d1 * c1; total += (double)d2 * c2           (en f64)
//   y al final (float)total.
//
// Los productos en f64 son exactos (23 por 24 bits), asi que una FMA no
// cambia nada; igual se compila con -ffp-contract=off, como todo el C.

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

// f16 a f32 sin F16C: normales, subnormales, cero, infinito y NaN.
static float f16_a_f32(uint16_t h) {
    const uint32_t signo = (uint32_t)(h & 0x8000) << 16;
    const uint32_t exp = (h >> 10) & 0x1F;
    const uint32_t man = h & 0x3FF;
    union {
        uint32_t u;
        float f;
    } r;
    if (exp == 0) {
        // Cero o subnormal: man * 2^-24, exacto en f32.
        float v = (float)man * (1.0f / 16777216.0f);
        return signo ? -v : v;
    }
    if (exp == 31)
        r.u = signo | 0x7F800000u | (man << 13);
    else
        r.u = signo | ((exp + 112) << 23) | (man << 13);
    return r.f;
}

static int32_t suma_i32(__m256i v) __attribute__((target("avx2")));
static int32_t suma_i32(__m256i v) {
    __m128i a = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0xB1));
    return _mm_cvtsi128_si32(a);
}

static inline uint32_t leer_u32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

__attribute__((target("avx2")))
float cosxamix_v12_fila_c(const int8_t *t1, const int8_t *t2, const float *pasos,
                          const uint8_t *fila, size_t bloques, const int8_t *xq,
                          const float *xe) {
    const __m256i unos = _mm256_set1_epi16(1);
    const int64_t *p1 = (const int64_t *)t1;
    const int64_t *p2 = (const int64_t *)t2;
    double total = 0.0;
    for (size_t b = 0; b < bloques; b++) {
        const uint8_t *bl = fila + 100 * b;
        __m256i a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            uint32_t v[4];
            for (int g = 0; g < 4; g++)
                v[g] = leer_u32(bl + 12 * c + 3 * g);
            const __m256i x = _mm256_loadu_si256((const __m256i *)(xq + 256 * b + 32 * c));
            const __m256i ax = _mm256_sign_epi8(x, x);
            const __m256i q1 = _mm256_set_epi64x(p1[v[3] & 0xFFF], p1[v[2] & 0xFFF],
                                                 p1[v[1] & 0xFFF], p1[v[0] & 0xFFF]);
            const __m256i q2 = _mm256_set_epi64x(p2[v[3] >> 12 & 0xFFF], p2[v[2] >> 12 & 0xFFF],
                                                 p2[v[1] >> 12 & 0xFFF], p2[v[0] >> 12 & 0xFFF]);
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(q1, x)), unos));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(q2, x)), unos));
        }
        const int32_t d1 = suma_i32(a1), d2 = suma_i32(a2);
        const float s1 = f16_a_f32((uint16_t)(bl[96] | bl[97] << 8));
        const float s2 = f16_a_f32((uint16_t)(bl[98] | bl[99] << 8));
        const float c1 = s1 * pasos[0] * xe[b];
        const float c2 = s2 * pasos[1] * xe[b];
        total += (double)d1 * (double)c1;
        total += (double)d2 * (double)c2;
    }
    return (float)total;
}

// La misma cuenta con 4 entradas a la vez (el prefill): los puntos de cada
// tramo se buscan una vez y sirven para las 4. La entrada r empieza en
// xq + r * 256 * bloques y sus escalas en xe + r * bloques; cada una da lo
// mismo, bit a bit, que cosxamix_v12_fila_c.
__attribute__((target("avx2")))
void cosxamix_v12_filas4_c(const int8_t *t1, const int8_t *t2, const float *pasos,
                           const uint8_t *fila, size_t bloques, const int8_t *xq,
                           const float *xe, float *salida) {
    const __m256i unos = _mm256_set1_epi16(1);
    const int64_t *p1 = (const int64_t *)t1;
    const int64_t *p2 = (const int64_t *)t2;
    const size_t largo = 256 * bloques;
    double total[4] = {0.0, 0.0, 0.0, 0.0};
    for (size_t b = 0; b < bloques; b++) {
        const uint8_t *bl = fila + 100 * b;
        __m256i a1[4], a2[4];
        for (int r = 0; r < 4; r++)
            a1[r] = a2[r] = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            uint32_t v[4];
            for (int g = 0; g < 4; g++)
                v[g] = leer_u32(bl + 12 * c + 3 * g);
            const __m256i q1 = _mm256_set_epi64x(p1[v[3] & 0xFFF], p1[v[2] & 0xFFF],
                                                 p1[v[1] & 0xFFF], p1[v[0] & 0xFFF]);
            const __m256i q2 = _mm256_set_epi64x(p2[v[3] >> 12 & 0xFFF], p2[v[2] >> 12 & 0xFFF],
                                                 p2[v[1] >> 12 & 0xFFF], p2[v[0] >> 12 & 0xFFF]);
            for (int r = 0; r < 4; r++) {
                const __m256i x =
                    _mm256_loadu_si256((const __m256i *)(xq + r * largo + 256 * b + 32 * c));
                const __m256i ax = _mm256_sign_epi8(x, x);
                a1[r] = _mm256_add_epi32(a1[r], _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(q1, x)), unos));
                a2[r] = _mm256_add_epi32(a2[r], _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(q2, x)), unos));
            }
        }
        const float s1 = f16_a_f32((uint16_t)(bl[96] | bl[97] << 8));
        const float s2 = f16_a_f32((uint16_t)(bl[98] | bl[99] << 8));
        for (int r = 0; r < 4; r++) {
            const int32_t d1 = suma_i32(a1[r]), d2 = suma_i32(a2[r]);
            const float e = xe[r * bloques + b];
            const float c1 = s1 * pasos[0] * e;
            const float c2 = s2 * pasos[1] * e;
            total[r] += (double)d1 * (double)c1;
            total[r] += (double)d2 * (double)c2;
        }
    }
    for (int r = 0; r < 4; r++)
        salida[r] = (float)total[r];
}
