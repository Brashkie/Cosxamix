// SPDX-License-Identifier: GPL-3.0-or-later
//
// El Viterbi del tokenizador unigram sobre un trie, en C (DECISIONES §57).
//
// Portable, sin intrinsecos: el trabajo es seguir punteros por el trie, no
// aritmetica en vectores. La especificacion ejecutable es `segmentar_rust` en
// `src/viterbi.rs`, y las dos tienen que dar los mismos tokens: las mismas
// sumas en double, el mismo `>` estricto y los finales en el mismo orden.
//
// Sin libc: `-INFINITY` sale de `__builtin_inf`.

#include <stddef.h>
#include <stdint.h>

#define NADA 0xFFFFFFFFu

typedef struct {
    const uint32_t *raiz;   // 256: el nodo de cada byte suelto
    const uint32_t *pieza;  // por nodo: la pieza que termina ahi, o NADA
    const uint32_t *desde;  // por nodo + 1: sus hijos en hbyte/hnodo
    const uint8_t *hbyte;
    const uint32_t *hnodo;
    const float *logp;
} Trie;

size_t cosxamix_viterbi_c(const Trie *t, const uint8_t *p, size_t n, double *mejor,
                          uint32_t *atras_i, uint32_t *atras_id, uint32_t *salida) {
    const double menos_inf = -__builtin_inf();
    mejor[0] = 0.0;
    for (size_t f = 1; f <= n; f++) mejor[f] = menos_inf;

    for (size_t i = 0; i < n; i++) {
        const double base = mejor[i];
        if (base == menos_inf) continue;
        uint32_t nodo = t->raiz[p[i]];
        size_t f = i + 1;
        for (;;) {
            const uint32_t id = t->pieza[nodo];
            if (id != NADA) {
                const double s = base + (double)t->logp[id];
                if (s > mejor[f]) {
                    mejor[f] = s;
                    atras_i[f] = (uint32_t)i;
                    atras_id[f] = id;
                }
            }
            if (f == n) break;
            const uint32_t a = t->desde[nodo], b = t->desde[nodo + 1];
            const uint8_t c = p[f];
            uint32_t k = a;
            while (k < b && t->hbyte[k] != c) k++;
            if (k == b) break;
            nodo = t->hnodo[k];
            f++;
        }
    }

    size_t k = 0;
    for (size_t f = n; f > 0; f = atras_i[f]) salida[k++] = atras_id[f];
    for (size_t a = 0, b = k; a + 1 < b; a++, b--) {
        const uint32_t x = salida[a];
        salida[a] = salida[b - 1];
        salida[b - 1] = x;
    }
    return k;
}
