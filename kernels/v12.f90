! SPDX-License-Identifier: GPL-3.0-or-later
!
! El producto de una fila de pesos en v12 con una entrada en i8, en Fortran
! (DECISIONES §66). El contrato y la especificacion ejecutable estan en
! src/v12.rs (`fila_referencia`): por bloque de 256 pesos (100 bytes: 32
! grupos de 3 bytes con i1 | i2 << 12, y s1 y s2 en f16), los dos productos
! enteros exactos d1 y d2; c = (s * paso) * xe en f32, con los parentesis
! que obligan ese orden; total = total + d * c en f64, donde el producto es
! exacto (23 por 24 bits) y por eso da igual que gfortran lo contraiga en
! una FMA; y al final total a f32.
!
! Es la copia que hace de verificador independiente: lee los bytes y el f16
! por su cuenta, sin compartir nada con las demas.

module cosxamix_v12
  use, intrinsic :: iso_c_binding, only: c_float, c_double, c_size_t, c_int8_t, c_int32_t
  implicit none
  private
  public :: cosxamix_v12_fila_f90, cosxamix_v12_filas4_f90

contains

  ! Un byte de 0 a 255 (en Fortran no hay enteros sin signo).
  pure integer(c_int32_t) function byte(x)
    integer(c_int8_t), intent(in) :: x
    byte = iand(int(x, c_int32_t), 255_c_int32_t)
  end function byte

  ! f16 a f32: normales, subnormales y cero exactos; el exponente 31
  ! (infinito o NaN) no sale nunca de un archivo valido.
  pure real(c_float) function f16_a_f32(h)
    integer(c_int32_t), intent(in) :: h
    integer(c_int32_t) :: s, e, m, bits
    s = ishft(h, -15)
    e = iand(ishft(h, -10), 31_c_int32_t)
    m = iand(h, 1023_c_int32_t)
    if (e == 0) then
      f16_a_f32 = real(m, c_float) * (1.0_c_float / 16777216.0_c_float)
      if (s /= 0) f16_a_f32 = -f16_a_f32
    else
      if (e == 31) then
        bits = ior(int(z'7F800000', c_int32_t), ishft(m, 13))
      else
        bits = ior(ishft(e + 112, 23), ishft(m, 13))
      end if
      if (s /= 0) bits = ior(bits, ishft(1_c_int32_t, 31))
      f16_a_f32 = transfer(bits, f16_a_f32)
    end if
  end function f16_a_f32

  function cosxamix_v12_fila_f90(t1, t2, pasos, fila, bloques, xq, xe) result(r) &
      bind(C, name="cosxamix_v12_fila_f90")
    integer(c_int8_t), intent(in) :: t1(8, 0:4095), t2(8, 0:4095)
    real(c_float), intent(in) :: pasos(2)
    integer(c_int8_t), intent(in) :: fila(*)
    integer(c_size_t), value, intent(in) :: bloques
    integer(c_int8_t), intent(in) :: xq(*)
    real(c_float), intent(in) :: xe(*)
    real(c_float) :: r
    real(c_double) :: total
    real(c_float) :: s1, s2, c1, c2
    integer(c_int32_t) :: d1, d2, v, i1, i2, g, l, xl
    integer(c_size_t) :: b, o, x0

    total = 0.0_c_double
    do b = 0, bloques - 1
      o = 100 * b
      d1 = 0
      d2 = 0
      do g = 0, 31
        v = ior(byte(fila(o + 3 * g + 1)), ior(ishft(byte(fila(o + 3 * g + 2)), 8), &
                ishft(byte(fila(o + 3 * g + 3)), 16)))
        i1 = iand(v, 4095_c_int32_t)
        i2 = ishft(v, -12)
        x0 = 256 * b + 8 * g
        do l = 1, 8
          xl = int(xq(x0 + l), c_int32_t)
          d1 = d1 + xl * int(t1(l, i1), c_int32_t)
          d2 = d2 + xl * int(t2(l, i2), c_int32_t)
        end do
      end do
      s1 = f16_a_f32(ior(byte(fila(o + 97)), ishft(byte(fila(o + 98)), 8)))
      s2 = f16_a_f32(ior(byte(fila(o + 99)), ishft(byte(fila(o + 100)), 8)))
      c1 = (s1 * pasos(1)) * xe(b + 1)
      c2 = (s2 * pasos(2)) * xe(b + 1)
      total = total + real(d1, c_double) * real(c1, c_double)
      total = total + real(d2, c_double) * real(c2, c_double)
    end do
    r = real(total, c_float)
  end function cosxamix_v12_fila_f90

  ! La misma cuenta con 4 entradas a la vez (el prefill): los indices de cada
  ! grupo se leen una vez y sirven para las 4. La entrada r (de 1 a 4) es la
  ! columna r de xq(256 * bloques, 4), y sus escalas la de xe(bloques, 4).
  subroutine cosxamix_v12_filas4_f90(t1, t2, pasos, fila, bloques, xq, xe, salida) &
      bind(C, name="cosxamix_v12_filas4_f90")
    integer(c_int8_t), intent(in) :: t1(8, 0:4095), t2(8, 0:4095)
    real(c_float), intent(in) :: pasos(2)
    integer(c_int8_t), intent(in) :: fila(*)
    integer(c_size_t), value, intent(in) :: bloques
    integer(c_int8_t), intent(in) :: xq(256 * bloques, 4)
    real(c_float), intent(in) :: xe(bloques, 4)
    real(c_float), intent(out) :: salida(4)
    real(c_double) :: total(4)
    real(c_float) :: s1, s2, c1, c2
    integer(c_int32_t) :: d1(4), d2(4), v, i1, i2, g, l, r, xl
    integer(c_size_t) :: b, o, x0

    total = 0.0_c_double
    do b = 0, bloques - 1
      o = 100 * b
      d1 = 0
      d2 = 0
      do g = 0, 31
        v = ior(byte(fila(o + 3 * g + 1)), ior(ishft(byte(fila(o + 3 * g + 2)), 8), &
                ishft(byte(fila(o + 3 * g + 3)), 16)))
        i1 = iand(v, 4095_c_int32_t)
        i2 = ishft(v, -12)
        x0 = 256 * b + 8 * g
        do r = 1, 4
          do l = 1, 8
            xl = int(xq(x0 + l, r), c_int32_t)
            d1(r) = d1(r) + xl * int(t1(l, i1), c_int32_t)
            d2(r) = d2(r) + xl * int(t2(l, i2), c_int32_t)
          end do
        end do
      end do
      s1 = f16_a_f32(ior(byte(fila(o + 97)), ishft(byte(fila(o + 98)), 8)))
      s2 = f16_a_f32(ior(byte(fila(o + 99)), ishft(byte(fila(o + 100)), 8)))
      do r = 1, 4
        c1 = (s1 * pasos(1)) * xe(b + 1, r)
        c2 = (s2 * pasos(2)) * xe(b + 1, r)
        total(r) = total(r) + real(d1(r), c_double) * real(c1, c_double)
        total(r) = total(r) + real(d2(r), c_double) * real(c2, c_double)
      end do
    end do
    salida = real(total, c_float)
  end subroutine cosxamix_v12_filas4_f90

end module cosxamix_v12
