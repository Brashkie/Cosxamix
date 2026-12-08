// SPDX-License-Identifier: GPL-3.0-or-later
//
// El producto de una fila de pesos en v12 con una entrada en i8, en AVX2 --
// convencion de Windows x64 (DECISIONES §66).
//
//   float cosxamix_v12_fila_asm(const int8_t *t1,       // 4096 puntos de 8
//                               const int8_t *t2,
//                               const float *pasos,     // 2
//                               const uint8_t *fila,    // bloques de 100 bytes
//                               size_t bloques,
//                               const int8_t *xq,       // 256 por bloque
//                               const float *xe);       // 1 por bloque
//
//   t1 = rcx, t2 = rdx, pasos = r8, fila = r9,
//   bloques = [rsp+40], xq = [rsp+48], xe = [rsp+56]
//
// El contrato y la especificacion ejecutable estan en src/v12.rs
// (`fila_referencia`). Pide AVX2 y F16C: el que llama lo comprueba.
//
// En el cuerpo: r8 = t1, r9 = t2, r10 = pasos, r11 = el bloque, rbx = los
// bloques que faltan, rsi = la entrada del bloque, rdi = su escala; ymm6 y
// ymm7 los enteros de las dos etapas, ymm4 unos en i16, xmm8 el total en f64.
// Por tramo de 32 pesos y etapa: los 4 puntos de 8 bytes en un registro, el
// signo de la entrada pasado a los puntos (vpsignb), vpmaddubsw sobre |x| y
// vpmaddwd a i32 enseguida (con puntos de hasta 127, ocho tramos en i16 se
// desbordarian).

    .text
    .globl cosxamix_v12_fila_asm
    .p2align 4
cosxamix_v12_fila_asm:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    mov rbx, qword ptr [rsp+96]
    mov rsi, qword ptr [rsp+104]
    mov rdi, qword ptr [rsp+112]
    mov r10, r8
    mov r11, r9
    mov r8, rcx
    mov r9, rdx
    sub rsp, 48
    vmovaps xmmword ptr [rsp], xmm6
    vmovaps xmmword ptr [rsp+16], xmm7
    vmovaps xmmword ptr [rsp+32], xmm8

    vxorpd xmm8, xmm8, xmm8
    mov eax, 1
    vmovd xmm4, eax
    vpbroadcastw ymm4, xmm4
    test rbx, rbx
    jz .Lv12_fin
.Lv12_bloque:
    vpxor ymm6, ymm6, ymm6
    vpxor ymm7, ymm7, ymm7
    mov r12, r11
    mov r15, rsi
    mov ecx, 8
.Lv12_tramo:
    vmovdqu ymm2, ymmword ptr [r15]
    vpsignb ymm3, ymm2, ymm2
    // Primera etapa: los 12 bits de abajo de cada grupo.
    mov eax, dword ptr [r12]
    and eax, 0xFFF
    vmovq xmm0, qword ptr [r8+rax*8]
    mov eax, dword ptr [r12+3]
    and eax, 0xFFF
    vpinsrq xmm0, xmm0, qword ptr [r8+rax*8], 1
    mov eax, dword ptr [r12+6]
    and eax, 0xFFF
    vmovq xmm1, qword ptr [r8+rax*8]
    mov eax, dword ptr [r12+9]
    and eax, 0xFFF
    vpinsrq xmm1, xmm1, qword ptr [r8+rax*8], 1
    vinserti128 ymm0, ymm0, xmm1, 1
    vpsignb ymm0, ymm0, ymm2
    vpmaddubsw ymm0, ymm3, ymm0
    vpmaddwd ymm0, ymm0, ymm4
    vpaddd ymm6, ymm6, ymm0
    // Segunda etapa: los 12 de arriba.
    mov eax, dword ptr [r12]
    shr eax, 12
    and eax, 0xFFF
    vmovq xmm0, qword ptr [r9+rax*8]
    mov eax, dword ptr [r12+3]
    shr eax, 12
    and eax, 0xFFF
    vpinsrq xmm0, xmm0, qword ptr [r9+rax*8], 1
    mov eax, dword ptr [r12+6]
    shr eax, 12
    and eax, 0xFFF
    vmovq xmm1, qword ptr [r9+rax*8]
    mov eax, dword ptr [r12+9]
    shr eax, 12
    and eax, 0xFFF
    vpinsrq xmm1, xmm1, qword ptr [r9+rax*8], 1
    vinserti128 ymm0, ymm0, xmm1, 1
    vpsignb ymm0, ymm0, ymm2
    vpmaddubsw ymm0, ymm3, ymm0
    vpmaddwd ymm0, ymm0, ymm4
    vpaddd ymm7, ymm7, ymm0
    add r12, 12
    add r15, 32
    dec ecx
    jnz .Lv12_tramo
    // d1 y d2: la suma de los 8 enteros de cada acumulador.
    vextracti128 xmm0, ymm6, 1
    vpaddd xmm0, xmm0, xmm6
    vpshufd xmm1, xmm0, 0x4E
    vpaddd xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0xB1
    vpaddd xmm0, xmm0, xmm1
    vmovd r13d, xmm0
    vextracti128 xmm0, ymm7, 1
    vpaddd xmm0, xmm0, xmm7
    vpshufd xmm1, xmm0, 0x4E
    vpaddd xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0xB1
    vpaddd xmm0, xmm0, xmm1
    vmovd r14d, xmm0
    // total += d1 * ((s1 * pasos[0]) * xe), el producto en f64 (exacto).
    movzx eax, word ptr [r11+96]
    vmovd xmm0, eax
    vcvtph2ps xmm0, xmm0
    vmulss xmm0, xmm0, dword ptr [r10]
    vmulss xmm0, xmm0, dword ptr [rdi]
    vcvtss2sd xmm0, xmm0, xmm0
    vcvtsi2sd xmm1, xmm1, r13d
    vmulsd xmm1, xmm1, xmm0
    vaddsd xmm8, xmm8, xmm1
    // total += d2 * ((s2 * pasos[1]) * xe).
    movzx eax, word ptr [r11+98]
    vmovd xmm0, eax
    vcvtph2ps xmm0, xmm0
    vmulss xmm0, xmm0, dword ptr [r10+4]
    vmulss xmm0, xmm0, dword ptr [rdi]
    vcvtss2sd xmm0, xmm0, xmm0
    vcvtsi2sd xmm1, xmm1, r14d
    vmulsd xmm1, xmm1, xmm0
    vaddsd xmm8, xmm8, xmm1
    add r11, 100
    add rsi, 256
    add rdi, 4
    dec rbx
    jnz .Lv12_bloque
.Lv12_fin:
    vcvtsd2ss xmm0, xmm8, xmm8
    vzeroupper

    vmovaps xmm6, xmmword ptr [rsp]
    vmovaps xmm7, xmmword ptr [rsp+16]
    vmovaps xmm8, xmmword ptr [rsp+32]
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

// La misma cuenta con 4 entradas a la vez (el prefill), convencion Windows x64:
//
//   void cosxamix_v12_filas4_asm(t1, t2, pasos, fila, bloques, xq, xe,
//                                float *salida);   // 4
//
// La entrada r empieza en xq + r * 256 * bloques y sus escalas en
// xe + r * bloques. Los puntos de cada tramo se buscan una vez y sirven
// para las 4. En el cuerpo, como en la de una entrada, mas: r13 = 256 *
// bloques, r14 = 4 * bloques, rbp = salida; ymm6-ymm9 los enteros de la
// primera etapa de cada entrada y ymm10-ymm13 los de la segunda; ymm15 los
// 4 totales en f64, que se suman carril por carril con la misma cuenta y el
// mismo orden que la de una entrada, asi que da lo mismo bit a bit.

    .globl cosxamix_v12_filas4_asm
    .p2align 4
cosxamix_v12_filas4_asm:
    push rbx
    push rbp
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    mov rbx, qword ptr [rsp+104]
    mov rsi, qword ptr [rsp+112]
    mov rdi, qword ptr [rsp+120]
    mov rbp, qword ptr [rsp+128]
    mov r10, r8
    mov r11, r9
    mov r8, rcx
    mov r9, rdx
    sub rsp, 168
    vmovaps xmmword ptr [rsp], xmm6
    vmovaps xmmword ptr [rsp+16], xmm7
    vmovaps xmmword ptr [rsp+32], xmm8
    vmovaps xmmword ptr [rsp+48], xmm9
    vmovaps xmmword ptr [rsp+64], xmm10
    vmovaps xmmword ptr [rsp+80], xmm11
    vmovaps xmmword ptr [rsp+96], xmm12
    vmovaps xmmword ptr [rsp+112], xmm13
    vmovaps xmmword ptr [rsp+128], xmm14
    vmovaps xmmword ptr [rsp+144], xmm15

    mov r13, rbx
    shl r13, 8
    lea r14, [rbx*4]
    vxorpd xmm15, xmm15, xmm15
    mov eax, 1
    vmovd xmm4, eax
    vpbroadcastw ymm4, xmm4
    test rbx, rbx
    jz .Lf4_fin
.Lf4_bloque:
    vpxor ymm6, ymm6, ymm6
    vpxor ymm7, ymm7, ymm7
    vpxor ymm8, ymm8, ymm8
    vpxor ymm9, ymm9, ymm9
    vpxor ymm10, ymm10, ymm10
    vpxor ymm11, ymm11, ymm11
    vpxor ymm12, ymm12, ymm12
    vpxor ymm13, ymm13, ymm13
    mov r12, r11
    mov r15, rsi
    mov ecx, 8
.Lf4_tramo:
    // Los 4 puntos de la primera etapa en ymm0 y los de la segunda en ymm1,
    // una sola vez para las 4 entradas.
    mov eax, dword ptr [r12+0]
    and eax, 0xFFF
    vmovq xmm0, qword ptr [r8+rax*8]
    mov eax, dword ptr [r12+3]
    and eax, 0xFFF
    vpinsrq xmm0, xmm0, qword ptr [r8+rax*8], 1
    mov eax, dword ptr [r12+6]
    and eax, 0xFFF
    vmovq xmm2, qword ptr [r8+rax*8]
    mov eax, dword ptr [r12+9]
    and eax, 0xFFF
    vpinsrq xmm2, xmm2, qword ptr [r8+rax*8], 1
    vinserti128 ymm0, ymm0, xmm2, 1
    mov eax, dword ptr [r12+0]
    shr eax, 12
    and eax, 0xFFF
    vmovq xmm1, qword ptr [r9+rax*8]
    mov eax, dword ptr [r12+3]
    shr eax, 12
    and eax, 0xFFF
    vpinsrq xmm1, xmm1, qword ptr [r9+rax*8], 1
    mov eax, dword ptr [r12+6]
    shr eax, 12
    and eax, 0xFFF
    vmovq xmm2, qword ptr [r9+rax*8]
    mov eax, dword ptr [r12+9]
    shr eax, 12
    and eax, 0xFFF
    vpinsrq xmm2, xmm2, qword ptr [r9+rax*8], 1
    vinserti128 ymm1, ymm1, xmm2, 1
    // Entrada 0.
    vmovdqu ymm2, ymmword ptr [r15]
    vpsignb ymm3, ymm2, ymm2
    vpsignb ymm5, ymm0, ymm2
    vpsignb ymm14, ymm1, ymm2
    vpmaddubsw ymm5, ymm3, ymm5
    vpmaddubsw ymm14, ymm3, ymm14
    vpmaddwd ymm5, ymm5, ymm4
    vpmaddwd ymm14, ymm14, ymm4
    vpaddd ymm6, ymm6, ymm5
    vpaddd ymm10, ymm10, ymm14
    // Entrada 1.
    vmovdqu ymm2, ymmword ptr [r15+r13]
    vpsignb ymm3, ymm2, ymm2
    vpsignb ymm5, ymm0, ymm2
    vpsignb ymm14, ymm1, ymm2
    vpmaddubsw ymm5, ymm3, ymm5
    vpmaddubsw ymm14, ymm3, ymm14
    vpmaddwd ymm5, ymm5, ymm4
    vpmaddwd ymm14, ymm14, ymm4
    vpaddd ymm7, ymm7, ymm5
    vpaddd ymm11, ymm11, ymm14
    // Entrada 2.
    vmovdqu ymm2, ymmword ptr [r15+r13*2]
    vpsignb ymm3, ymm2, ymm2
    vpsignb ymm5, ymm0, ymm2
    vpsignb ymm14, ymm1, ymm2
    vpmaddubsw ymm5, ymm3, ymm5
    vpmaddubsw ymm14, ymm3, ymm14
    vpmaddwd ymm5, ymm5, ymm4
    vpmaddwd ymm14, ymm14, ymm4
    vpaddd ymm8, ymm8, ymm5
    vpaddd ymm12, ymm12, ymm14
    // Entrada 3.
    lea rax, [r15+r13*2]
    vmovdqu ymm2, ymmword ptr [rax+r13]
    vpsignb ymm3, ymm2, ymm2
    vpsignb ymm5, ymm0, ymm2
    vpsignb ymm14, ymm1, ymm2
    vpmaddubsw ymm5, ymm3, ymm5
    vpmaddubsw ymm14, ymm3, ymm14
    vpmaddwd ymm5, ymm5, ymm4
    vpmaddwd ymm14, ymm14, ymm4
    vpaddd ymm9, ymm9, ymm5
    vpaddd ymm13, ymm13, ymm14
    add r12, 12
    add r15, 32
    dec ecx
    jnz .Lf4_tramo
    // d1 de las 4 entradas en xmm5 y d2 en xmm3 (sumas enteras: el orden
    // no cambia nada).
    vphaddd ymm5, ymm6, ymm7
    vphaddd ymm14, ymm8, ymm9
    vphaddd ymm5, ymm5, ymm14
    vextracti128 xmm14, ymm5, 1
    vpaddd xmm5, xmm5, xmm14
    vphaddd ymm3, ymm10, ymm11
    vphaddd ymm14, ymm12, ymm13
    vphaddd ymm3, ymm3, ymm14
    vextracti128 xmm14, ymm3, 1
    vpaddd xmm3, xmm3, xmm14
    // Las escalas de las 4 entradas en xmm2.
    vmovss xmm2, dword ptr [rdi]
    vinsertps xmm2, xmm2, dword ptr [rdi+r14], 0x10
    vinsertps xmm2, xmm2, dword ptr [rdi+r14*2], 0x20
    lea rax, [rdi+r14*2]
    vinsertps xmm2, xmm2, dword ptr [rax+r14], 0x30
    // total += d1 * ((s1 * pasos[0]) * xe), carril por carril, en f64.
    movzx eax, word ptr [r11+96]
    vmovd xmm0, eax
    vcvtph2ps xmm0, xmm0
    vmulss xmm0, xmm0, dword ptr [r10]
    vbroadcastss xmm0, xmm0
    vmulps xmm0, xmm0, xmm2
    vcvtps2pd ymm0, xmm0
    vcvtdq2pd ymm5, xmm5
    vmulpd ymm5, ymm5, ymm0
    vaddpd ymm15, ymm15, ymm5
    // total += d2 * ((s2 * pasos[1]) * xe).
    movzx eax, word ptr [r11+98]
    vmovd xmm0, eax
    vcvtph2ps xmm0, xmm0
    vmulss xmm0, xmm0, dword ptr [r10+4]
    vbroadcastss xmm0, xmm0
    vmulps xmm0, xmm0, xmm2
    vcvtps2pd ymm0, xmm0
    vcvtdq2pd ymm3, xmm3
    vmulpd ymm3, ymm3, ymm0
    vaddpd ymm15, ymm15, ymm3
    add r11, 100
    add rsi, 256
    add rdi, 4
    dec rbx
    jnz .Lf4_bloque
.Lf4_fin:
    vcvtpd2ps xmm0, ymm15
    vmovups xmmword ptr [rbp], xmm0
    vzeroupper

    vmovaps xmm6, xmmword ptr [rsp]
    vmovaps xmm7, xmmword ptr [rsp+16]
    vmovaps xmm8, xmmword ptr [rsp+32]
    vmovaps xmm9, xmmword ptr [rsp+48]
    vmovaps xmm10, xmmword ptr [rsp+64]
    vmovaps xmm11, xmmword ptr [rsp+80]
    vmovaps xmm12, xmmword ptr [rsp+96]
    vmovaps xmm13, xmmword ptr [rsp+112]
    vmovaps xmm14, xmmword ptr [rsp+128]
    vmovaps xmm15, xmmword ptr [rsp+144]
    add rsp, 168
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbp
    pop rbx
    ret
