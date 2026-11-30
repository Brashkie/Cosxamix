! SPDX-License-Identifier: GPL-3.0-or-later
!
! Las sumas de la entropia de softmax(logits), en Fortran (DECISIONES §58).
!
! La misma exponencial propia en f32 que kernels/entropy.c: 2^t con el
! redondeo del numero magico 1,5 * 2^23 y un polinomio de grado 6, y el
! exponente armado con sus bits (`transfer`). Sin la `exp` de la biblioteca:
! el proyecto enlaza sin el runtime de Fortran. `maxval` y bucles comunes
! de a 8, que gfortran vectoriza. Da el maximo, S = sum e^d y D = sum d e^d;
! el logaritmo lo hace Rust.

module cosxamix_entropy
  use, intrinsic :: iso_c_binding, only: c_float, c_size_t, c_int32_t
  implicit none
  private
  public :: cosxamix_entropia_f90

contains

  elemental function exp_propia(d) result(y)
    real(c_float), intent(in) :: d
    real(c_float) :: y, t, r, f, p
    t = max(d, -87.0_c_float) * 1.44269504_c_float
    r = (t + 12582912.0_c_float) - 12582912.0_c_float
    f = t - r
    p = 1.5403530e-4_c_float
    p = p * f + 1.3333558e-3_c_float
    p = p * f + 9.6181291e-3_c_float
    p = p * f + 5.5504109e-2_c_float
    p = p * f + 2.4022651e-1_c_float
    p = p * f + 6.9314718e-1_c_float
    p = p * f + 1.0_c_float
    y = p * transfer(ishft(int(r, c_int32_t) + 127_c_int32_t, 23), y)
  end function exp_propia

  subroutine cosxamix_entropia_f90(l, n, salida) bind(C, name="cosxamix_entropia_f90")
    integer(c_size_t), value, intent(in) :: n
    real(c_float), intent(in) :: l(n)
    real(c_float), intent(out) :: salida(3)
    real(c_float) :: m, s(8), sd(8), d(8), e(8)
    integer(c_size_t) :: i, tope

    m = maxval(l)
    s = 0.0_c_float
    sd = 0.0_c_float
    tope = n - mod(n, 8_c_size_t)
    do i = 1, tope, 8
      d = l(i:i + 7) - m
      e = exp_propia(d)
      s = s + e
      sd = sd + d * e
    end do
    salida(1) = m
    salida(2) = sum(s)
    salida(3) = sum(sd)
    do i = tope + 1, n
      d(1) = l(i) - m
      e(1) = exp_propia(d(1))
      salida(2) = salida(2) + e(1)
      salida(3) = salida(3) + d(1) * e(1)
    end do
  end subroutine cosxamix_entropia_f90

end module cosxamix_entropy
