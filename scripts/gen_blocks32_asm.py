# SPDX-License-Identifier: GPL-3.0-or-later
"""Genera kernels/blocks32_avx2_{win64,sysv}.s: Q5_0 y Q8_0 en ensamblador.

El cuerpo es el mismo en las dos convenciones; cambian los registros de los
argumentos y, en Windows, que xmm6 y xmm7 son del llamador.

    python scripts/gen_blocks32_asm.py
"""
import os

CABECERA = """// SPDX-License-Identifier: GPL-3.0-or-later
//
// Los kernels fusionados de Q5_0 y Q8_0 en AVX2 -- {nombre}.
//
//   float cosxamix_q5_0_asm(const uint8_t *bloques,  // 22 bytes por bloque
//                           const int8_t  *xq,       // 32 por bloque, en [-127, 127]
//                           const float   *xe,       // 1 por bloque
//                           const float   *xs,       // no se usa
//                           size_t         n_bloques);
//   float cosxamix_q8_0_asm(...)                     // 34 bytes por bloque
//
//   {args}
//
// Lo que se mide aca, distinto de los intrinsecos de Rust:
//
// - Q5_0: el quinto bit no se reparte con `vpshufb` y una mascara, sino con
//   `pdep` de BMI2, que deposita 8 bits de `qh` en el bit 4 de 8 bytes de una
//   vez (cuatro `pdep` por bloque). Y el valor se arma con su signo, `u - 16`,
//   y se multiplica con el truco de Q8_0 (`|u|` por la entrada con el signo de
//   `u`): sin la correccion con la suma de la entrada.
// - Q8_0: dos bloques por vuelta con dos acumuladores, para que las FMA de
//   un bloque no esperen a las del anterior.
//
// Pide AVX2, FMA, F16C y BMI2: el que llama lo comprueba. El truco de signos
// pide la entrada en [-127, 127], la misma precondicion que `dot_i8`.
// Las especificaciones ejecutables son `scalar::dot_q5_0_i8` y `dot_q8_0_i8`.
//
// En System V cada simbolo va tambien con guion bajo, que es como lo busca
// el enlazador de macOS.
//
// Generado por `scripts/gen_blocks32_asm.py`.

"""

REDUCIR = """    vextractf128 xmm0, {acc}, 1
    vaddps xmm0, xmm0, {accx}
    vmovhlps xmm1, xmm1, xmm0
    vaddps xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0x55
    vaddss xmm0, xmm0, xmm1
"""


def generar(win):
    if win:
        b, q, e, n = "rcx", "rdx", "r8", "r10"
        args = "bloques = rcx, xq = rdx, xe = r8, xs = r9, n_bloques = [rsp + 40]"
        nombre = "convencion de llamada de Windows x64"
    else:
        b, q, e, n = "rdi", "rsi", "rdx", "r8"
        args = "bloques = rdi, xq = rsi, xe = rdx, xs = rcx, n_bloques = r8"
        nombre = "convencion de llamada System V"
    s = CABECERA.format(nombre=nombre, args=args)

    def macos(linea):
        # En System V, el mismo simbolo con guion bajo para el enlazador de macOS.
        return "" if win else linea + "\n"

    # ── Q5_0 ──────────────────────────────────────────────────────────
    s += """
    .text
    .globl cosxamix_q5_0_asm
""" + macos("    .globl _cosxamix_q5_0_asm") + """    .p2align 4
cosxamix_q5_0_asm:
""" + macos("_cosxamix_q5_0_asm:")
    if win:
        s += """    mov r10, [rsp + 40]
    sub rsp, 40
    vmovups xmmword ptr [rsp + 0], xmm6
    vmovups xmmword ptr [rsp + 16], xmm7
"""
    s += f"""    push rbx
    // Constantes, armadas con inmediatos: sin seccion de datos.
    mov rbx, 0x1010101010101010      // donde caen los bits de `qh`
    mov eax, 0x00010001
    vmovd xmm6, eax
    vpbroadcastd ymm6, xmm6          // unos, de 16 bits
    mov eax, 0x10101010
    vmovd xmm7, eax
    vpbroadcastd ymm7, xmm7          // 16 en cada byte
    mov eax, 0x0F0F0F0F
    vmovd xmm5, eax
    vpbroadcastd xmm5, xmm5          // un nibble
    vxorps xmm4, xmm4, xmm4          // el acumulador

    test {n}, {n}
    jz 3f

    .p2align 4
1:
    // El quinto bit: 8 bits de `qh` al bit 4 de 8 bytes por `pdep`.
    mov eax, dword ptr [{b} + 2]
    pdep r11, rax, rbx
    vmovq xmm1, r11
    shr eax, 8
    pdep r11, rax, rbx
    vpinsrq xmm1, xmm1, r11, 1
    shr eax, 8
    pdep r11, rax, rbx
    vmovq xmm2, r11
    shr eax, 8
    pdep r11, rax, rbx
    vpinsrq xmm2, xmm2, r11, 1
    vinserti128 ymm1, ymm1, xmm2, 1

    // Los nibbles: los bajos son los valores 0-15, los altos 16-31.
    vmovdqu xmm0, xmmword ptr [{b} + 6]
    vpsrlw xmm2, xmm0, 4
    vpand xmm0, xmm0, xmm5
    vpand xmm2, xmm2, xmm5
    vinserti128 ymm0, ymm0, xmm2, 1
    vpor ymm0, ymm0, ymm1
    vpsubb ymm0, ymm0, ymm7          // u - 16, con signo

    // |u| por la entrada con el signo de u.
    vmovdqu ymm1, ymmword ptr [{q}]
    vpsignb ymm1, ymm1, ymm0
    vpsignb ymm0, ymm0, ymm0
    vpmaddubsw ymm0, ymm0, ymm1
    vpmaddwd ymm0, ymm0, ymm6
    vcvtdq2ps ymm0, ymm0

    // La escala del bloque por la de la entrada.
    movzx eax, word ptr [{b}]
    vmovd xmm1, eax
    vcvtph2ps xmm1, xmm1
    vmulss xmm1, xmm1, dword ptr [{e}]
    vbroadcastss ymm1, xmm1
    vfmadd231ps ymm4, ymm0, ymm1

    add {b}, 22
    add {q}, 32
    add {e}, 4
    dec {n}
    jnz 1b

3:
"""
    s += REDUCIR.format(acc="ymm4", accx="xmm4")
    s += "    pop rbx\n"
    if win:
        s += """    vmovups xmm6, xmmword ptr [rsp + 0]
    vmovups xmm7, xmmword ptr [rsp + 16]
    add rsp, 40
"""
    s += """    vzeroupper
    ret
"""

    # ── Q8_0 ──────────────────────────────────────────────────────────
    def bloque(off_b, off_q, off_e, acc):
        return f"""    movzx eax, word ptr [{b} + {off_b}]
    vmovd xmm0, eax
    vcvtph2ps xmm0, xmm0
    vmulss xmm0, xmm0, dword ptr [{e} + {off_e}]
    vbroadcastss ymm0, xmm0
    vmovdqu ymm1, ymmword ptr [{b} + {off_b + 2}]
    vmovdqu ymm2, ymmword ptr [{q} + {off_q}]
    vpsignb ymm2, ymm2, ymm1
    vpsignb ymm1, ymm1, ymm1
    vpmaddubsw ymm1, ymm1, ymm2
    vpmaddwd ymm1, ymm1, ymm5
    vcvtdq2ps ymm1, ymm1
    vfmadd231ps {acc}, ymm1, ymm0
"""

    s += """
    .globl cosxamix_q8_0_asm
""" + macos("    .globl _cosxamix_q8_0_asm") + """    .p2align 4
cosxamix_q8_0_asm:
""" + macos("_cosxamix_q8_0_asm:")
    if win:
        s += "    mov r10, [rsp + 40]\n"
    s += f"""    mov eax, 0x00010001
    vmovd xmm5, eax
    vpbroadcastd ymm5, xmm5          // unos, de 16 bits
    vxorps xmm3, xmm3, xmm3          // acumulador de los bloques pares
    vxorps xmm4, xmm4, xmm4          // y de los impares
    mov r11, {n}
    shr r11, 1                        // vueltas de a dos
    jz 2f

    .p2align 4
1:
"""
    s += bloque(0, 0, 0, "ymm3")
    s += bloque(34, 32, 4, "ymm4")
    s += f"""    add {b}, 68
    add {q}, 64
    add {e}, 8
    dec r11
    jnz 1b

2:
    test {n}, 1                       // el ultimo, si son impares
    jz 3f
"""
    s += bloque(0, 0, 0, "ymm3")
    s += """3:
    vaddps ymm4, ymm4, ymm3
"""
    s += REDUCIR.format(acc="ymm4", accx="xmm4")
    s += """    vzeroupper
    ret
"""
    return s


raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for win, sufijo in [(True, "win64"), (False, "sysv")]:
    ruta = os.path.join(raiz, "kernels", f"blocks32_avx2_{sufijo}.s")
    with open(ruta, "w", encoding="utf-8", newline="\n") as f:
        f.write(generar(win))
    print(ruta)
