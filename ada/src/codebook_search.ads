--  SPDX-License-Identifier: GPL-3.0-or-later
--
--  La busqueda en un diccionario de 8 dimensiones, en Ada (DECISIONES §63).
--  El contrato y la especificacion ejecutable estan en
--  src/kernels/codebook.rs: S = -Medio (P) y despues S = fma (Y (L), C (L*N +
--  P), S) para L de 0 a 7; gana el mayor S, el de menor indice si empatan.
--
--  No va en SPARK: el contrato rellena el diccionario con puntos de medio
--  +infinito, que nunca ganan, y SPARK no admite infinitos. Se compila con
--  -O3 para x86-64-v3, y la FMA se pide explicita (__builtin_fmaf) para no
--  depender de que el compilador la contraiga.

with Interfaces; use Interfaces;

package Codebook_Search is

   type F32_Array is array (Natural range <>) of IEEE_Float_32;
   type U32_Array is array (Natural range <>) of Unsigned_32;

   --  Los arreglos que llegan de C: un puntero al primer elemento.
   subtype F32_C is F32_Array (0 .. Natural'Last - 1);
   subtype U32_C is U32_Array (0 .. Natural'Last - 1);

   --  C tiene 8 * N valores, Medio N (multiplo de 64), Y 8 * M y Salida M.
   procedure Mejores
     (C      : F32_C;
      Medio  : F32_C;
      N      : Unsigned_64;
      Y      : F32_C;
      M      : Unsigned_64;
      Salida : in out U32_C)
   with Export, Convention => C, External_Name => "cosxamix_dic_mejores_ada";

end Codebook_Search;
