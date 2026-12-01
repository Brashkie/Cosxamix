// SPDX-License-Identifier: GPL-3.0-or-later
//
// La busqueda en un diccionario de 8 dimensiones, en C con intrinsecos AVX2
// (DECISIONES §63). El contrato y la especificacion ejecutable estan en
// src/kernels/codebook.rs: s = -medio[p] y despues s = fma(y[l], c[l*n+p], s)
// para l de 0 a 7; gana el mayor s, el de menor indice si empatan.
//
// De a 64 puntos: 8 acumuladores independientes con las coordenadas por
// fuera, y el maximo de cada carril en dos cadenas (vectores pares e impares).

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

__attribute__((target("avx2,fma")))
void cosxamix_dic_mejores_c(const float *c, const float *medio, size_t n,
                            const float *y, size_t m, uint32_t *salida) {
    const __m256i ocho = _mm256_set1_epi32(8);
    const __m256 cero = _mm256_setzero_ps();
    for (size_t q = 0; q < m; q++) {
        const float *yq = y + 8 * q;
        __m256 mejor[2] = {_mm256_set1_ps(-__builtin_inff()), _mm256_set1_ps(-__builtin_inff())};
        __m256i indice[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()};
        __m256i p8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        for (size_t p = 0; p < n; p += 64) {
            __m256 s[8];
            for (int v = 0; v < 8; v++)
                s[v] = _mm256_sub_ps(cero, _mm256_loadu_ps(medio + p + 8 * v));
            for (int l = 0; l < 8; l++) {
                const __m256 yl = _mm256_set1_ps(yq[l]);
                const float *fila = c + (size_t)l * n + p;
                for (int v = 0; v < 8; v++)
                    s[v] = _mm256_fmadd_ps(yl, _mm256_loadu_ps(fila + 8 * v), s[v]);
            }
            for (int v = 0; v < 8; v++) {
                const int k = v & 1;
                const __m256 gana = _mm256_cmp_ps(s[v], mejor[k], _CMP_GT_OQ);
                mejor[k] = _mm256_blendv_ps(mejor[k], s[v], gana);
                indice[k] = _mm256_castps_si256(_mm256_blendv_ps(
                    _mm256_castsi256_ps(indice[k]), _mm256_castsi256_ps(p8), gana));
                p8 = _mm256_add_epi32(p8, ocho);
            }
        }
        float v[16];
        uint32_t i[16];
        _mm256_storeu_ps(v, mejor[0]);
        _mm256_storeu_ps(v + 8, mejor[1]);
        _mm256_storeu_si256((__m256i *)i, indice[0]);
        _mm256_storeu_si256((__m256i *)(i + 8), indice[1]);
        float rv = v[0];
        uint32_t ri = i[0];
        for (int k = 1; k < 16; k++) {
            if (v[k] > rv || (v[k] == rv && i[k] < ri)) {
                rv = v[k];
                ri = i[k];
            }
        }
        salida[q] = ri;
    }
}
