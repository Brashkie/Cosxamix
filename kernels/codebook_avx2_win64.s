// SPDX-License-Identifier: GPL-3.0-or-later
//
// La busqueda en un diccionario de 8 dimensiones en AVX2 -- convencion de Windows x64.
//
//   void cosxamix_dic_mejores_asm(const float *c,      // c[l*n + p]
//                                 const float *medio,  // n
//                                 size_t n,            // multiplo de 64
//                                 const float *y,      // m consultas de 8
//                                 size_t m,
//                                 uint32_t *salida);   // m indices
//
//   c = rcx, medio = rdx, n = r8, y = r9, m = [rsp+40], salida = [rsp+48]
//
// El contrato y la especificacion ejecutable estan en src/kernels/codebook.rs.
// Pide AVX2 y FMA: el que llama lo comprueba.
//
// Generado por `scripts/gen_codebook_asm.py`.

    .text
    .globl cosxamix_dic_mejores_asm
    .p2align 4
cosxamix_dic_mejores_asm:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rsi
    push rdi
    mov rbx, qword ptr [rsp+96]
    mov rsi, qword ptr [rsp+104]
    mov r12, rcx
    mov r13, rdx
    mov r14, r8
    mov r15, r9
    sub rsp, 320
    vmovaps xmmword ptr [rsp+160], xmm6
    vmovaps xmmword ptr [rsp+176], xmm7
    vmovaps xmmword ptr [rsp+192], xmm8
    vmovaps xmmword ptr [rsp+208], xmm9
    vmovaps xmmword ptr [rsp+224], xmm10
    vmovaps xmmword ptr [rsp+240], xmm11
    vmovaps xmmword ptr [rsp+256], xmm12
    vmovaps xmmword ptr [rsp+272], xmm13
    vmovaps xmmword ptr [rsp+288], xmm14
    vmovaps xmmword ptr [rsp+304], xmm15
    mov rax, r14
    shl rax, 2
    lea r11, [rax+rax*2]
    mov edx, 8
    vmovd xmm15, edx
    vpbroadcastd ymm15, xmm15
    mov dword ptr [rsp+128], 0
    mov dword ptr [rsp+132], 1
    mov dword ptr [rsp+136], 2
    mov dword ptr [rsp+140], 3
    mov dword ptr [rsp+144], 4
    mov dword ptr [rsp+148], 5
    mov dword ptr [rsp+152], 6
    mov dword ptr [rsp+156], 7
.Lcdb_consulta:
    test rbx, rbx
    jz .Lcdb_fin
    mov edx, 0x7f800000
    vmovd xmm9, edx
    vbroadcastss ymm9, xmm9
    vmovaps ymm10, ymm9
    vpxor ymm11, ymm11, ymm11
    vpxor ymm12, ymm12, ymm12
    vmovdqu ymm13, ymmword ptr [rsp+128]
    mov r8, r12
    lea r9, [r12+rax*4]
    mov r10, r13
    mov rcx, r14
.Lcdb_tesela:
    vmovups ymm0, ymmword ptr [r10]
    vmovups ymm1, ymmword ptr [r10+32]
    vmovups ymm2, ymmword ptr [r10+64]
    vmovups ymm3, ymmword ptr [r10+96]
    vmovups ymm4, ymmword ptr [r10+128]
    vmovups ymm5, ymmword ptr [r10+160]
    vmovups ymm6, ymmword ptr [r10+192]
    vmovups ymm7, ymmword ptr [r10+224]
    vbroadcastss ymm8, dword ptr [r15+0]
    vfnmadd231ps ymm0, ymm8, ymmword ptr [r8]
    vfnmadd231ps ymm1, ymm8, ymmword ptr [r8+32]
    vfnmadd231ps ymm2, ymm8, ymmword ptr [r8+64]
    vfnmadd231ps ymm3, ymm8, ymmword ptr [r8+96]
    vfnmadd231ps ymm4, ymm8, ymmword ptr [r8+128]
    vfnmadd231ps ymm5, ymm8, ymmword ptr [r8+160]
    vfnmadd231ps ymm6, ymm8, ymmword ptr [r8+192]
    vfnmadd231ps ymm7, ymm8, ymmword ptr [r8+224]
    vbroadcastss ymm8, dword ptr [r15+4]
    vfnmadd231ps ymm0, ymm8, ymmword ptr [r8+rax]
    vfnmadd231ps ymm1, ymm8, ymmword ptr [r8+rax+32]
    vfnmadd231ps ymm2, ymm8, ymmword ptr [r8+rax+64]
    vfnmadd231ps ymm3, ymm8, ymmword ptr [r8+rax+96]
    vfnmadd231ps ymm4, ymm8, ymmword ptr [r8+rax+128]
    vfnmadd231ps ymm5, ymm8, ymmword ptr [r8+rax+160]
    vfnmadd231ps ymm6, ymm8, ymmword ptr [r8+rax+192]
    vfnmadd231ps ymm7, ymm8, ymmword ptr [r8+rax+224]
    vbroadcastss ymm8, dword ptr [r15+8]
    vfnmadd231ps ymm0, ymm8, ymmword ptr [r8+rax*2]
    vfnmadd231ps ymm1, ymm8, ymmword ptr [r8+rax*2+32]
    vfnmadd231ps ymm2, ymm8, ymmword ptr [r8+rax*2+64]
    vfnmadd231ps ymm3, ymm8, ymmword ptr [r8+rax*2+96]
    vfnmadd231ps ymm4, ymm8, ymmword ptr [r8+rax*2+128]
    vfnmadd231ps ymm5, ymm8, ymmword ptr [r8+rax*2+160]
    vfnmadd231ps ymm6, ymm8, ymmword ptr [r8+rax*2+192]
    vfnmadd231ps ymm7, ymm8, ymmword ptr [r8+rax*2+224]
    vbroadcastss ymm8, dword ptr [r15+12]
    vfnmadd231ps ymm0, ymm8, ymmword ptr [r8+r11]
    vfnmadd231ps ymm1, ymm8, ymmword ptr [r8+r11+32]
    vfnmadd231ps ymm2, ymm8, ymmword ptr [r8+r11+64]
    vfnmadd231ps ymm3, ymm8, ymmword ptr [r8+r11+96]
    vfnmadd231ps ymm4, ymm8, ymmword ptr [r8+r11+128]
    vfnmadd231ps ymm5, ymm8, ymmword ptr [r8+r11+160]
    vfnmadd231ps ymm6, ymm8, ymmword ptr [r8+r11+192]
    vfnmadd231ps ymm7, ymm8, ymmword ptr [r8+r11+224]
    vbroadcastss ymm8, dword ptr [r15+16]
    vfnmadd231ps ymm0, ymm8, ymmword ptr [r9]
    vfnmadd231ps ymm1, ymm8, ymmword ptr [r9+32]
    vfnmadd231ps ymm2, ymm8, ymmword ptr [r9+64]
    vfnmadd231ps ymm3, ymm8, ymmword ptr [r9+96]
    vfnmadd231ps ymm4, ymm8, ymmword ptr [r9+128]
    vfnmadd231ps ymm5, ymm8, ymmword ptr [r9+160]
    vfnmadd231ps ymm6, ymm8, ymmword ptr [r9+192]
    vfnmadd231ps ymm7, ymm8, ymmword ptr [r9+224]
    vbroadcastss ymm8, dword ptr [r15+20]
    vfnmadd231ps ymm0, ymm8, ymmword ptr [r9+rax]
    vfnmadd231ps ymm1, ymm8, ymmword ptr [r9+rax+32]
    vfnmadd231ps ymm2, ymm8, ymmword ptr [r9+rax+64]
    vfnmadd231ps ymm3, ymm8, ymmword ptr [r9+rax+96]
    vfnmadd231ps ymm4, ymm8, ymmword ptr [r9+rax+128]
    vfnmadd231ps ymm5, ymm8, ymmword ptr [r9+rax+160]
    vfnmadd231ps ymm6, ymm8, ymmword ptr [r9+rax+192]
    vfnmadd231ps ymm7, ymm8, ymmword ptr [r9+rax+224]
    vbroadcastss ymm8, dword ptr [r15+24]
    vfnmadd231ps ymm0, ymm8, ymmword ptr [r9+rax*2]
    vfnmadd231ps ymm1, ymm8, ymmword ptr [r9+rax*2+32]
    vfnmadd231ps ymm2, ymm8, ymmword ptr [r9+rax*2+64]
    vfnmadd231ps ymm3, ymm8, ymmword ptr [r9+rax*2+96]
    vfnmadd231ps ymm4, ymm8, ymmword ptr [r9+rax*2+128]
    vfnmadd231ps ymm5, ymm8, ymmword ptr [r9+rax*2+160]
    vfnmadd231ps ymm6, ymm8, ymmword ptr [r9+rax*2+192]
    vfnmadd231ps ymm7, ymm8, ymmword ptr [r9+rax*2+224]
    vbroadcastss ymm8, dword ptr [r15+28]
    vfnmadd231ps ymm0, ymm8, ymmword ptr [r9+r11]
    vfnmadd231ps ymm1, ymm8, ymmword ptr [r9+r11+32]
    vfnmadd231ps ymm2, ymm8, ymmword ptr [r9+r11+64]
    vfnmadd231ps ymm3, ymm8, ymmword ptr [r9+r11+96]
    vfnmadd231ps ymm4, ymm8, ymmword ptr [r9+r11+128]
    vfnmadd231ps ymm5, ymm8, ymmword ptr [r9+r11+160]
    vfnmadd231ps ymm6, ymm8, ymmword ptr [r9+r11+192]
    vfnmadd231ps ymm7, ymm8, ymmword ptr [r9+r11+224]
    vcmpltps ymm14, ymm0, ymm9
    vblendvps ymm9, ymm9, ymm0, ymm14
    vblendvps ymm11, ymm11, ymm13, ymm14
    vpaddd ymm13, ymm13, ymm15
    vcmpltps ymm14, ymm1, ymm10
    vblendvps ymm10, ymm10, ymm1, ymm14
    vblendvps ymm12, ymm12, ymm13, ymm14
    vpaddd ymm13, ymm13, ymm15
    vcmpltps ymm14, ymm2, ymm9
    vblendvps ymm9, ymm9, ymm2, ymm14
    vblendvps ymm11, ymm11, ymm13, ymm14
    vpaddd ymm13, ymm13, ymm15
    vcmpltps ymm14, ymm3, ymm10
    vblendvps ymm10, ymm10, ymm3, ymm14
    vblendvps ymm12, ymm12, ymm13, ymm14
    vpaddd ymm13, ymm13, ymm15
    vcmpltps ymm14, ymm4, ymm9
    vblendvps ymm9, ymm9, ymm4, ymm14
    vblendvps ymm11, ymm11, ymm13, ymm14
    vpaddd ymm13, ymm13, ymm15
    vcmpltps ymm14, ymm5, ymm10
    vblendvps ymm10, ymm10, ymm5, ymm14
    vblendvps ymm12, ymm12, ymm13, ymm14
    vpaddd ymm13, ymm13, ymm15
    vcmpltps ymm14, ymm6, ymm9
    vblendvps ymm9, ymm9, ymm6, ymm14
    vblendvps ymm11, ymm11, ymm13, ymm14
    vpaddd ymm13, ymm13, ymm15
    vcmpltps ymm14, ymm7, ymm10
    vblendvps ymm10, ymm10, ymm7, ymm14
    vblendvps ymm12, ymm12, ymm13, ymm14
    vpaddd ymm13, ymm13, ymm15
    add r8, 256
    add r9, 256
    add r10, 256
    sub rcx, 64
    jnz .Lcdb_tesela
    vmovups ymmword ptr [rsp], ymm9
    vmovups ymmword ptr [rsp+32], ymm10
    vmovdqu ymmword ptr [rsp+64], ymm11
    vmovdqu ymmword ptr [rsp+96], ymm12
    vmovss xmm0, dword ptr [rsp]
    mov edx, dword ptr [rsp+64]
    vmovss xmm1, dword ptr [rsp+4]
    mov ecx, dword ptr [rsp+68]
    vucomiss xmm1, xmm0
    jb .Lcdb_toma1
    jne .Lcdb_sigue1
    cmp ecx, edx
    jae .Lcdb_sigue1
.Lcdb_toma1:
    vmovaps xmm0, xmm1
    mov edx, ecx
.Lcdb_sigue1:
    vmovss xmm1, dword ptr [rsp+8]
    mov ecx, dword ptr [rsp+72]
    vucomiss xmm1, xmm0
    jb .Lcdb_toma2
    jne .Lcdb_sigue2
    cmp ecx, edx
    jae .Lcdb_sigue2
.Lcdb_toma2:
    vmovaps xmm0, xmm1
    mov edx, ecx
.Lcdb_sigue2:
    vmovss xmm1, dword ptr [rsp+12]
    mov ecx, dword ptr [rsp+76]
    vucomiss xmm1, xmm0
    jb .Lcdb_toma3
    jne .Lcdb_sigue3
    cmp ecx, edx
    jae .Lcdb_sigue3
.Lcdb_toma3:
    vmovaps xmm0, xmm1
    mov edx, ecx
.Lcdb_sigue3:
    vmovss xmm1, dword ptr [rsp+16]
    mov ecx, dword ptr [rsp+80]
    vucomiss xmm1, xmm0
    jb .Lcdb_toma4
    jne .Lcdb_sigue4
    cmp ecx, edx
    jae .Lcdb_sigue4
.Lcdb_toma4:
    vmovaps xmm0, xmm1
    mov edx, ecx
.Lcdb_sigue4:
    vmovss xmm1, dword ptr [rsp+20]
    mov ecx, dword ptr [rsp+84]
    vucomiss xmm1, xmm0
    jb .Lcdb_toma5
    jne .Lcdb_sigue5
    cmp ecx, edx
    jae .Lcdb_sigue5
.Lcdb_toma5:
    vmovaps xmm0, xmm1
    mov edx, ecx
.Lcdb_sigue5:
    vmovss xmm1, dword ptr [rsp+24]
    mov ecx, dword ptr [rsp+88]
    vucomiss xmm1, xmm0
    jb .Lcdb_toma6
    jne .Lcdb_sigue6
    cmp ecx, edx
    jae .Lcdb_sigue6
.Lcdb_toma6:
    vmovaps xmm0, xmm1
    mov edx, ecx
.Lcdb_sigue6:
    vmovss xmm1, dword ptr [rsp+28]
    mov ecx, dword ptr [rsp+92]
    vucomiss xmm1, xmm0
    jb .Lcdb_toma7
    jne .Lcdb_sigue7
    cmp ecx, edx
    jae .Lcdb_sigue7
.Lcdb_toma7:
    vmovaps xmm0, xmm1
    mov edx, ecx
.Lcdb_sigue7:
    vmovss xmm1, dword ptr [rsp+32]
    mov ecx, dword ptr [rsp+96]
    vucomiss xmm1, xmm0
    jb .Lcdb_toma8
    jne .Lcdb_sigue8
    cmp ecx, edx
    jae .Lcdb_sigue8
.Lcdb_toma8:
    vmovaps xmm0, xmm1
    mov edx, ecx
.Lcdb_sigue8:
    vmovss xmm1, dword ptr [rsp+36]
    mov ecx, dword ptr [rsp+100]
    vucomiss xmm1, xmm0
    jb .Lcdb_toma9
    jne .Lcdb_sigue9
    cmp ecx, edx
    jae .Lcdb_sigue9
.Lcdb_toma9:
    vmovaps xmm0, xmm1
    mov edx, ecx
.Lcdb_sigue9:
    vmovss xmm1, dword ptr [rsp+40]
    mov ecx, dword ptr [rsp+104]
    vucomiss xmm1, xmm0
    jb .Lcdb_toma10
    jne .Lcdb_sigue10
    cmp ecx, edx
    jae .Lcdb_sigue10
.Lcdb_toma10:
    vmovaps xmm0, xmm1
    mov edx, ecx
.Lcdb_sigue10:
    vmovss xmm1, dword ptr [rsp+44]
    mov ecx, dword ptr [rsp+108]
    vucomiss xmm1, xmm0
    jb .Lcdb_toma11
    jne .Lcdb_sigue11
    cmp ecx, edx
    jae .Lcdb_sigue11
.Lcdb_toma11:
    vmovaps xmm0, xmm1
    mov edx, ecx
.Lcdb_sigue11:
    vmovss xmm1, dword ptr [rsp+48]
    mov ecx, dword ptr [rsp+112]
    vucomiss xmm1, xmm0
    jb .Lcdb_toma12
    jne .Lcdb_sigue12
    cmp ecx, edx
    jae .Lcdb_sigue12
.Lcdb_toma12:
    vmovaps xmm0, xmm1
    mov edx, ecx
.Lcdb_sigue12:
    vmovss xmm1, dword ptr [rsp+52]
    mov ecx, dword ptr [rsp+116]
    vucomiss xmm1, xmm0
    jb .Lcdb_toma13
    jne .Lcdb_sigue13
    cmp ecx, edx
    jae .Lcdb_sigue13
.Lcdb_toma13:
    vmovaps xmm0, xmm1
    mov edx, ecx
.Lcdb_sigue13:
    vmovss xmm1, dword ptr [rsp+56]
    mov ecx, dword ptr [rsp+120]
    vucomiss xmm1, xmm0
    jb .Lcdb_toma14
    jne .Lcdb_sigue14
    cmp ecx, edx
    jae .Lcdb_sigue14
.Lcdb_toma14:
    vmovaps xmm0, xmm1
    mov edx, ecx
.Lcdb_sigue14:
    vmovss xmm1, dword ptr [rsp+60]
    mov ecx, dword ptr [rsp+124]
    vucomiss xmm1, xmm0
    jb .Lcdb_toma15
    jne .Lcdb_sigue15
    cmp ecx, edx
    jae .Lcdb_sigue15
.Lcdb_toma15:
    vmovaps xmm0, xmm1
    mov edx, ecx
.Lcdb_sigue15:
    mov dword ptr [rsi], edx
    add rsi, 4
    add r15, 32
    dec rbx
    jmp .Lcdb_consulta
.Lcdb_fin:
    vzeroupper
    vmovaps xmm6, xmmword ptr [rsp+160]
    vmovaps xmm7, xmmword ptr [rsp+176]
    vmovaps xmm8, xmmword ptr [rsp+192]
    vmovaps xmm9, xmmword ptr [rsp+208]
    vmovaps xmm10, xmmword ptr [rsp+224]
    vmovaps xmm11, xmmword ptr [rsp+240]
    vmovaps xmm12, xmmword ptr [rsp+256]
    vmovaps xmm13, xmmword ptr [rsp+272]
    vmovaps xmm14, xmmword ptr [rsp+288]
    vmovaps xmm15, xmmword ptr [rsp+304]
    add rsp, 320
    pop rdi
    pop rsi
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
