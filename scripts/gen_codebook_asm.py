# SPDX-License-Identifier: GPL-3.0-or-later
"""Genera kernels/codebook_avx2_win64.s y kernels/codebook_avx2_sysv.s.

La busqueda en un diccionario de 8 dimensiones (DECISIONES §63), con el
contrato de src/kernels/codebook.rs. Lo distinto de los intrinsecos:

- Lleva t = -s en lugar de s: t = medio y despues t = fnmadd(y, c, t). Como el
  redondeo al par mas cercano es simetrico, t es exactamente -s en cada paso,
  y asi la carga de `medio` va directo, sin negarla. Gana el menor t.
- Las 8 filas del diccionario se direccionan con dos bases y dos registros:
  [b], [b+S], [b+2S], [b+3S] y lo mismo desde b' = b + 4S.
- y se difunde desde la memoria en cada coordenada (`vbroadcastss` es solo
  una carga), y deja los registros para 8 acumuladores y dos cadenas de
  minimos.

Uso: python scripts/gen_codebook_asm.py
"""
import pathlib

RAIZ = pathlib.Path(__file__).resolve().parent.parent

# Despues del prologo, en las dos convenciones:
#   r12 = c, r13 = medio, r14 = n, r15 = y, rbx = m, rsi = salida
#   rax = S (n*4 bytes), r11 = 3S, r8 = b, r9 = b', r10 = medio de la tesela,
#   rcx = puntos que faltan, rdx = auxiliar
# ymm0-7 = t de la tesela, ymm8 = y difundida, ymm9/ymm10 = minimos A/B,
# ymm11/ymm12 = indices A/B, ymm13 = indices de este vector, ymm14 = mascara,
# ymm15 = 8 en cada carril.

FILAS = ['[r8{}]', '[r8+rax{}]', '[r8+rax*2{}]', '[r8+r11{}]',
         '[r9{}]', '[r9+rax{}]', '[r9+rax*2{}]', '[r9+r11{}]']


def desp(v):
    return '' if v == 0 else '+%d' % (32 * v)


def cuerpo():
    o = []
    a = o.append
    a('    mov rax, r14')
    a('    shl rax, 2')
    a('    lea r11, [rax+rax*2]')
    a('    mov edx, 8')
    a('    vmovd xmm15, edx')
    a('    vpbroadcastd ymm15, xmm15')
    for k in range(8):
        a('    mov dword ptr [rsp+%d], %d' % (128 + 4 * k, k))
    a('.Lcdb_consulta:')
    a('    test rbx, rbx')
    a('    jz .Lcdb_fin')
    a('    mov edx, 0x7f800000')
    a('    vmovd xmm9, edx')
    a('    vbroadcastss ymm9, xmm9')
    a('    vmovaps ymm10, ymm9')
    a('    vpxor ymm11, ymm11, ymm11')
    a('    vpxor ymm12, ymm12, ymm12')
    a('    vmovdqu ymm13, ymmword ptr [rsp+128]')
    a('    mov r8, r12')
    a('    lea r9, [r12+rax*4]')
    a('    mov r10, r13')
    a('    mov rcx, r14')
    a('.Lcdb_tesela:')
    for v in range(8):
        a('    vmovups ymm%d, ymmword ptr [r10%s]' % (v, desp(v)))
    for l in range(8):
        a('    vbroadcastss ymm8, dword ptr [r15+%d]' % (4 * l))
        for v in range(8):
            a('    vfnmadd231ps ymm%d, ymm8, ymmword ptr %s' % (v, FILAS[l].format(desp(v))))
    for v in range(8):
        m, i = (9, 11) if v % 2 == 0 else (10, 12)
        # gana = t < minimo (estricto: en un carril queda el primero)
        a('    vcmpltps ymm14, ymm%d, ymm%d' % (v, m))
        a('    vblendvps ymm%d, ymm%d, ymm%d, ymm14' % (m, m, v))
        a('    vblendvps ymm%d, ymm%d, ymm13, ymm14' % (i, i))
        a('    vpaddd ymm13, ymm13, ymm15')
    a('    add r8, 256')
    a('    add r9, 256')
    a('    add r10, 256')
    a('    sub rcx, 64')
    a('    jnz .Lcdb_tesela')
    # Los 16 candidatos a la pila, y el menor t (el de menor indice si empatan).
    a('    vmovups ymmword ptr [rsp], ymm9')
    a('    vmovups ymmword ptr [rsp+32], ymm10')
    a('    vmovdqu ymmword ptr [rsp+64], ymm11')
    a('    vmovdqu ymmword ptr [rsp+96], ymm12')
    a('    vmovss xmm0, dword ptr [rsp]')
    a('    mov edx, dword ptr [rsp+64]')
    for k in range(1, 16):
        a('    vmovss xmm1, dword ptr [rsp+%d]' % (4 * k))
        a('    mov ecx, dword ptr [rsp+%d]' % (64 + 4 * k))
        a('    vucomiss xmm1, xmm0')
        a('    jb .Lcdb_toma%d' % k)
        a('    jne .Lcdb_sigue%d' % k)
        a('    cmp ecx, edx')
        a('    jae .Lcdb_sigue%d' % k)
        a('.Lcdb_toma%d:' % k)
        a('    vmovaps xmm0, xmm1')
        a('    mov edx, ecx')
        a('.Lcdb_sigue%d:' % k)
    a('    mov dword ptr [rsi], edx')
    a('    add rsi, 4')
    a('    add r15, 32')
    a('    dec rbx')
    a('    jmp .Lcdb_consulta')
    a('.Lcdb_fin:')
    return o


def archivo(windows):
    o = []
    a = o.append
    conv = 'Windows x64' if windows else 'System V'
    a('// SPDX-License-Identifier: GPL-3.0-or-later')
    a('//')
    a('// La busqueda en un diccionario de 8 dimensiones en AVX2 -- convencion de %s.' % conv)
    a('//')
    a('//   void cosxamix_dic_mejores_asm(const float *c,      // c[l*n + p]')
    a('//                                 const float *medio,  // n')
    a('//                                 size_t n,            // multiplo de 64')
    a('//                                 const float *y,      // m consultas de 8')
    a('//                                 size_t m,')
    a('//                                 uint32_t *salida);   // m indices')
    a('//')
    if windows:
        a('//   c = rcx, medio = rdx, n = r8, y = r9, m = [rsp+40], salida = [rsp+48]')
    else:
        a('//   c = rdi, medio = rsi, n = rdx, y = rcx, m = r8, salida = r9')
    a('//')
    a('// El contrato y la especificacion ejecutable estan en src/kernels/codebook.rs.')
    a('// Pide AVX2 y FMA: el que llama lo comprueba.')
    a('//')
    a('// Generado por `scripts/gen_codebook_asm.py`.')
    a('')
    a('    .text')
    nombres = ['cosxamix_dic_mejores_asm'] if windows else ['cosxamix_dic_mejores_asm', '_cosxamix_dic_mejores_asm']
    for nm in nombres:
        a('    .globl %s' % nm)
    a('    .p2align 4')
    for nm in nombres:
        a('%s:' % nm)
    guardados = ['rbx', 'r12', 'r13', 'r14', 'r15'] + (['rsi', 'rdi'] if windows else [])
    for r in guardados:
        a('    push %s' % r)
    if windows:
        # 7 pushes: rsp quedo alineado a 16 (la pila: 128 bytes para los
        # candidatos, 32 para 0..7 y 160 para xmm6-15). Los argumentos de la pila,
        # 8 * 7 bytes mas arriba.
        a('    mov rbx, qword ptr [rsp+96]')
        a('    mov rsi, qword ptr [rsp+104]')
        a('    mov r12, rcx')
        a('    mov r13, rdx')
        a('    mov r14, r8')
        a('    mov r15, r9')
        a('    sub rsp, 320')
        for k in range(10):
            a('    vmovaps xmmword ptr [rsp+%d], xmm%d' % (160 + 16 * k, 6 + k))
    else:
        a('    mov r12, rdi')
        a('    mov r13, rsi')
        a('    mov r14, rdx')
        a('    mov r15, rcx')
        a('    mov rbx, r8')
        a('    mov rsi, r9')
        a('    sub rsp, 160')
    o += cuerpo()
    a('    vzeroupper')
    if windows:
        for k in range(10):
            a('    vmovaps xmm%d, xmmword ptr [rsp+%d]' % (6 + k, 160 + 16 * k))
        a('    add rsp, 320')
    else:
        a('    add rsp, 160')
    for r in reversed(guardados):
        a('    pop %s' % r)
    a('    ret')
    a('')
    return '\n'.join(o)


for windows, nombre in [(True, 'codebook_avx2_win64.s'), (False, 'codebook_avx2_sysv.s')]:
    (RAIZ / 'kernels' / nombre).write_text(archivo(windows), encoding='utf-8', newline='\n')
    print('kernels/' + nombre)
