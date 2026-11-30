// SPDX-License-Identifier: GPL-3.0-or-later
//
// Los kernels fusionados de Q5_0 y Q8_0 en C, con intrínsecos de AVX2.
//
// El algoritmo es el de `dot_q5_0_i8_avx2` y `dot_q8_0_i8_avx2` en
// `src/kernels/x86.rs`, traducido: el quinto bit de Q5_0 se reparte con
// `vpshufb` y una máscara, y el desplazamiento de 16 se corrige al final con
// la suma de la entrada (`xs`). Q8_0 multiplica `|w|` por la entrada con el
// signo de `w`. Las especificaciones ejecutables son `scalar::dot_q5_0_i8` y
// `scalar::dot_q8_0_i8`.

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

#define AVX2 __attribute__((target("avx2,fma,f16c")))

AVX2 static inline float reducir(__m256 v) {
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 0x55));
    return _mm_cvtss_f32(s1);
}

AVX2 static inline float f16_a_f32(const uint8_t *p) {
    uint16_t h;
    __builtin_memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}

AVX2 float cosxamix_q5_0_c(const uint8_t *bloques, const int8_t *xq, const float *xe,
                           const float *xs, size_t n_bloques) {
    const __m256i unos = _mm256_set1_epi16(1);
    const __m128i nibble = _mm_set1_epi8(0x0F);
    const __m256i dieciseis = _mm256_set1_epi8(16);
    // El byte `i` toma el byte `i / 8` de `qh`.
    const __m256i reparto = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                             2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bits = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    __m256 acc = _mm256_setzero_ps();
    float corr = 0.0f;
    for (size_t b = 0; b < n_bloques; b++) {
        const uint8_t *p = bloques + b * 22;
        const float e = f16_a_f32(p) * xe[b];
        uint32_t qh;
        __builtin_memcpy(&qh, p + 2, 4);
        const __m128i qs = _mm_loadu_si128((const __m128i *)(p + 6));
        const __m256i v = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(qs, 4), nibble),
                                           _mm_and_si128(qs, nibble));
        __m256i h = _mm256_shuffle_epi8(_mm256_set1_epi32((int)qh), reparto);
        h = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(h, bits), bits), dieciseis);
        const __m256i u = _mm256_or_si256(v, h);
        const __m256i x = _mm256_loadu_si256((const __m256i *)(xq + b * 32));
        const __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(u, x), unos);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(e), acc);
        corr += e * xs[b];
    }
    return reducir(acc) - 16.0f * corr;
}

AVX2 float cosxamix_q8_0_c(const uint8_t *bloques, const int8_t *xq, const float *xe,
                           const float *xs, size_t n_bloques) {
    (void)xs;
    const __m256i unos = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (size_t b = 0; b < n_bloques; b++) {
        const uint8_t *p = bloques + b * 34;
        const float e = f16_a_f32(p) * xe[b];
        const __m256i w = _mm256_loadu_si256((const __m256i *)(p + 2));
        const __m256i x = _mm256_loadu_si256((const __m256i *)(xq + b * 32));
        const __m256i s = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w)), unos);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(e), acc);
    }
    return reducir(acc);
}
