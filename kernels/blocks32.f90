! SPDX-License-Identifier: GPL-3.0-or-later
!
! Los kernels fusionados de Q5_0 y Q8_0 en Fortran.
!
! Como el microkernel de la GEMM (sgemm_micro.f90): sintaxis de arreglos y
! las instrucciones las elige gfortran. Es lo que se mide: si un compilador
! de Fortran llega solo a lo que en Rust y en C se escribe con intrinsecos.
!
! Segunda version (DECISIONES §56), de 3.006 a 1.234 ns por fila de 4.864
! en Q5_0 y de 877 a 503 en Q8_0. Lo que cambio:
!
! - el quinto bit de Q5_0, con una mascara constante por valor y aritmetica
!   sin ramas: con `ishft` o `shiftr` de un corrimiento variable, o con
!   `merge`, gfortran no vectorizaba ("unsupported control flow");
! - la escala f16, con el truco de 2^112 y sin ramas: antes era una potencia
!   por bloque;
! - Q5_0 deja 8 sumas parciales y acumula 8 f32, como los intrinsecos; en
!   Q8_0 rinde mas la suma simple de productos, que gcc reconoce como
!   producto punto (`vpmaddwd`).
!
! Armar los valores en enteros de 8 bits fue peor: no vectoriza.
!
! Sin runtime de Fortran: `bind(C)`, sin E/S, sin arreglos asignables.
! Las especificaciones ejecutables son `scalar::dot_q5_0_i8` y
! `scalar::dot_q8_0_i8` en src/kernels/scalar.rs.

module cosxamix_blocks32
  use, intrinsic :: iso_c_binding, only: c_float, c_size_t, c_int8_t, c_int16_t, c_int32_t
  implicit none
  private
  public :: cosxamix_q5_0_f90, cosxamix_q8_0_f90

  ! La mascara del bit de `qh` de cada valor: 1, 2, 4... y el bit 31.
  integer :: desp_i
  integer(c_int32_t), parameter :: mascara(32) = [(ibset(0_c_int32_t, desp_i), desp_i = 0, 31)]

contains

  ! Dos bytes en f16 (little-endian) a real, sin ramas: el signo al bit 31,
  ! y el exponente y la mantisa corridos 13 bits quedan como un f32 que vale
  ! el f16 por 2^-112; multiplicado por 2^112 es exacto, tambien con los
  ! subnormales (que pasan por un subnormal de f32) y con el cero. La primera
  ! version re-sesgaba el exponente y calculaba aparte el subnormal: tres
  ! conversiones de entero a real por bloque, y era lo que mas pesaba.
  ! Infinito y NaN no aparecen en una escala de bloque.
  pure function f16_a_real(lo, hi) result(r)
    integer(c_int8_t), intent(in) :: lo, hi
    real(c_float) :: r
    integer(c_int32_t) :: bits
    bits = ior(iand(int(lo, c_int32_t), 255), ishft(iand(int(hi, c_int32_t), 255), 8))
    r = transfer(ior(ishft(iand(bits, 32768), 16), ishft(iand(bits, 32767), 13)), r) &
        * 5.192296858534828e33_c_float
  end function f16_a_real

  function cosxamix_q5_0_f90(bloques, xq, xe, xs, n) result(total) &
      bind(C, name="cosxamix_q5_0_f90")
    integer(c_size_t), value, intent(in) :: n
    integer(c_int8_t), intent(in) :: bloques(22, n), xq(32, n)
    real(c_float), intent(in) :: xe(n), xs(n)
    real(c_float) :: total, acc(8)
    integer(c_size_t) :: b
    integer(c_int32_t) :: qh, q(16), w(32)
    integer(c_int16_t) :: p(32)

    acc = 0.0_c_float
    do b = 1, n
      qh = ior(ior(iand(int(bloques(3, b), c_int32_t), 255), &
                   ishft(iand(int(bloques(4, b), c_int32_t), 255), 8)), &
               ior(ishft(iand(int(bloques(5, b), c_int32_t), 255), 16), &
                   ishft(int(bloques(6, b), c_int32_t), 24)))
      q = iand(int(bloques(7:22, b), c_int32_t), 255)
      ! u - 16, con signo. El quinto bit: `iand(qh, mascara)` es 0 o la
      ! mascara, e `ior(m, -m)` tiene el bit de signo encendido si y solo si
      ! m no es 0; corrido 31 (constante) queda en 0 o 1. Sin ramas.
      w = iand(qh, mascara)
      w(1:16) = iand(q, 15) + 16 * ishft(ior(w(1:16), -w(1:16)), -31) - 16
      w(17:32) = ishft(q, -4) + 16 * ishft(ior(w(17:32), -w(17:32)), -31) - 16
      ! Los productos a 16 bits (entran: 16 * 127) y sumados de a cuatro en
      ! 8 enteros, como dos `vpmaddwd`: el bloque queda en 8 carriles y se
      ! acumula en 8 f32, sin sumar todo en cada bloque.
      p = int(w, c_int16_t) * int(xq(:, b), c_int16_t)
      acc = acc + (f16_a_real(bloques(1, b), bloques(2, b)) * xe(b)) &
                  * real(int(p(1:8), c_int32_t) + int(p(9:16), c_int32_t) &
                         + int(p(17:24), c_int32_t) + int(p(25:32), c_int32_t), c_float)
    end do
    total = sum(acc)
  end function cosxamix_q5_0_f90

  function cosxamix_q8_0_f90(bloques, xq, xe, xs, n) result(total) &
      bind(C, name="cosxamix_q8_0_f90")
    integer(c_size_t), value, intent(in) :: n
    integer(c_int8_t), intent(in) :: bloques(34, n), xq(32, n)
    real(c_float), intent(in) :: xe(n), xs(*)
    real(c_float) :: total
    integer(c_size_t) :: b

    total = 0.0_c_float
    do b = 1, n
      ! La suma de productos extendidos a 32 bits: gcc la reconoce como
      ! producto punto (`vpmaddwd`). Con 8 sumas parciales a 16 bits, como en
      ! Q5_0, iba un 7% mas lento.
      total = total + f16_a_real(bloques(1, b), bloques(2, b)) * xe(b) &
                      * real(sum(int(bloques(3:34, b), c_int32_t) * int(xq(:, b), c_int32_t)), c_float)
    end do
  end function cosxamix_q8_0_f90

end module cosxamix_blocks32
