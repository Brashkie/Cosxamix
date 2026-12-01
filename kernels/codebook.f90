! SPDX-License-Identifier: GPL-3.0-or-later
!
! La busqueda en un diccionario de 8 dimensiones, en Fortran (DECISIONES §63).
! El contrato y la especificacion ejecutable estan en src/kernels/codebook.rs:
! s = -medio(p) y despues s = s + y(l) * c(p, l) para l de 1 a 8, que con
! -march=x86-64-v3 gfortran contrae en una FMA; gana el mayor s, el de menor
! indice si empatan.
!
! De a 64 puntos: los 64 acumuladores en un arreglo con las coordenadas por
! fuera, que gfortran vectoriza, y el maximo de cada carril de 8 en dos
! cadenas (vectores pares e impares). La coordenada l del punto p esta en
! c(p + (l - 1) * n), lo mismo que c[l*n + p] en C.

module cosxamix_codebook
  use, intrinsic :: iso_c_binding, only: c_float, c_size_t, c_int32_t
  implicit none
  private
  public :: cosxamix_dic_mejores_f90

contains

  ! Los 64 puntajes de una tesela. Va aparte (y sin inline) porque dentro
  ! del bucle de las consultas gfortran 16 desarma estos bucles y despues no
  ! los vectoriza ("complicated access pattern"); solos, si.
  subroutine puntuar(c, medio, np, base, yq, s)
    !GCC$ ATTRIBUTES noinline :: puntuar
    real(c_float), intent(in) :: c(*), medio(*), yq(8)
    integer(c_size_t), intent(in) :: np, base
    real(c_float), intent(out) :: s(64)
    integer(c_size_t) :: j, l
    real(c_float) :: yl
    do j = 1, 64
      s(j) = -medio(base + j)
    end do
    do l = 1, 8
      yl = yq(l)
      do j = 1, 64
        s(j) = s(j) + yl * c(base + j + (l - 1) * np)
      end do
    end do
  end subroutine puntuar

  ! El maximo de cada carril en dos cadenas (vectores impares y pares de la
  ! tesela). Con las cadenas en arreglos separados y `s` como s(8, 8)
  ! gfortran convierte los `if` en mascaras y vectoriza; con mejor(8, 2) y
  ! la cadena elegida por `iand`, no.
  subroutine acumular(s, base, ma, mb, ia, ib)
    !GCC$ ATTRIBUTES noinline :: acumular
    real(c_float), intent(in) :: s(8, 8)
    integer(c_size_t), intent(in) :: base
    real(c_float), intent(inout) :: ma(8), mb(8)
    integer(c_int32_t), intent(inout) :: ia(8), ib(8)
    integer :: v, j, b0
    b0 = int(base)
    do v = 1, 7, 2
      do j = 1, 8
        if (s(j, v) > ma(j)) then
          ma(j) = s(j, v)
          ia(j) = b0 + 8 * (v - 1) + j - 1
        end if
        if (s(j, v + 1) > mb(j)) then
          mb(j) = s(j, v + 1)
          ib(j) = b0 + 8 * v + j - 1
        end if
      end do
    end do
  end subroutine acumular

  subroutine cosxamix_dic_mejores_f90(c, medio, n, y, m, salida) &
      bind(C, name="cosxamix_dic_mejores_f90")
    integer(c_size_t), value, intent(in) :: n, m
    real(c_float), intent(in) :: c(*), medio(*), y(8, *)
    integer(c_int32_t), intent(out) :: salida(*)
    real(c_float) :: s(64), ma(8), mb(8), mejor(16), rv
    integer(c_int32_t) :: ia(8), ib(8), indice(16), ri
    integer(c_size_t) :: q, base
    integer :: j

    do q = 1, m
      ma = -huge(1.0_c_float)
      ma = ma - huge(1.0_c_float)  ! -infinito, sin el runtime de IEEE
      mb = ma
      ia = 0
      ib = 0
      do base = 0, n - 1, 64
        call puntuar(c, medio, n, base, y(:, q), s)
        call acumular(s, base, ma, mb, ia, ib)
      end do
      mejor(1:8) = ma
      mejor(9:16) = mb
      indice(1:8) = ia
      indice(9:16) = ib
      rv = mejor(1)
      ri = indice(1)
      do j = 2, 16
        if (mejor(j) > rv .or. (mejor(j) == rv .and. indice(j) < ri)) then
          rv = mejor(j)
          ri = indice(j)
        end if
      end do
      salida(q) = ri
    end do
  end subroutine cosxamix_dic_mejores_f90

end module cosxamix_codebook
