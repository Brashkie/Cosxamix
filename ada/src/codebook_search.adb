--  SPDX-License-Identifier: GPL-3.0-or-later

with Ada.Unchecked_Conversion;

package body Codebook_Search is

   function Fma (A, B, C : IEEE_Float_32) return IEEE_Float_32
   with Import, Convention => Intrinsic, External_Name => "__builtin_fmaf";

   function A_F32 is new Ada.Unchecked_Conversion (Unsigned_32, IEEE_Float_32);

   type Tesela is array (0 .. 63) of IEEE_Float_32;
   type Carriles_F is array (0 .. 7) of IEEE_Float_32;
   type Carriles_U is array (0 .. 7) of Unsigned_32;
   --  La misma tesela vista como 8 vectores: con el indice partido en dos,
   --  GCC vectoriza Acumular; con 16 * V + J, no ("complicated access
   --  pattern").
   type Ocho is array (0 .. 7) of Carriles_F;
   function A_Ocho is new Ada.Unchecked_Conversion (Tesela, Ocho);

   --  Los 64 puntajes de una tesela. Va aparte (y sin inline) porque dentro
   --  del bucle de las consultas GCC 16 desarma estos bucles y despues no
   --  los vectoriza ("complicated access pattern"); solos, si. Lo mismo
   --  pasa con gfortran (kernels/codebook.f90).
   procedure Puntuar
     (C, Medio : F32_C; Np, Base : Natural; Yq : Carriles_F; S : out Tesela)
   with No_Inline;

   procedure Puntuar
     (C, Medio : F32_C; Np, Base : Natural; Yq : Carriles_F; S : out Tesela) is
   begin
      for J in Tesela'Range loop
         S (J) := -Medio (Base + J);
      end loop;
      for L in 0 .. 7 loop
         declare
            Yl   : constant IEEE_Float_32 := Yq (L);
            Fila : constant Natural := L * Np + Base;
         begin
            for J in Tesela'Range loop
               S (J) := Fma (Yl, C (Fila + J), S (J));
            end loop;
         end;
      end loop;
   end Puntuar;

   --  El maximo de cada carril en dos cadenas (vectores pares e impares de
   --  la tesela), en arreglos separados: asi GCC convierte los `if` en
   --  mascaras y vectoriza (lo mismo que en kernels/codebook.f90).
   procedure Acumular
     (S : Ocho; Base : Natural;
      Ma, Mb : in out Carriles_F; Ia, Ib : in out Carriles_U)
   with No_Inline;

   procedure Acumular
     (S : Ocho; Base : Natural;
      Ma, Mb : in out Carriles_F; Ia, Ib : in out Carriles_U) is
   begin
      for V in 0 .. 3 loop
         for J in 0 .. 7 loop
            pragma Loop_Optimize (No_Unroll, Vector);
            if S (2 * V) (J) > Ma (J) then
               Ma (J) := S (2 * V) (J);
               Ia (J) := Unsigned_32 (Base + 16 * V + J);
            end if;
            if S (2 * V + 1) (J) > Mb (J) then
               Mb (J) := S (2 * V + 1) (J);
               Ib (J) := Unsigned_32 (Base + 16 * V + 8 + J);
            end if;
         end loop;
      end loop;
   end Acumular;

   procedure Mejores
     (C      : F32_C;
      Medio  : F32_C;
      N      : Unsigned_64;
      Y      : F32_C;
      M      : Unsigned_64;
      Salida : in out U32_C)
   is
      Nn : constant Natural := Natural (N);
      Menos_Inf : constant IEEE_Float_32 := A_F32 (16#FF80_0000#);
   begin
      for Q in 0 .. Natural (M) - 1 loop
         declare
            Ma, Mb : Carriles_F := (others => Menos_Inf);
            Ia, Ib : Carriles_U := (others => 0);
            Yq     : Carriles_F;
            S      : Tesela;
            P      : Natural := 0;
            Rv     : IEEE_Float_32;
            Ri     : Unsigned_32;
         begin
            for L in 0 .. 7 loop
               Yq (L) := Y (8 * Q + L);
            end loop;
            while P < Nn loop
               Puntuar (C, Medio, Nn, P, Yq, S);
               Acumular (A_Ocho (S), P, Ma, Mb, Ia, Ib);
               P := P + 64;
            end loop;
            Rv := Ma (0);
            Ri := Ia (0);
            for J in 0 .. 7 loop
               if Ma (J) > Rv or else (Ma (J) = Rv and then Ia (J) < Ri) then
                  Rv := Ma (J);
                  Ri := Ia (J);
               end if;
               if Mb (J) > Rv or else (Mb (J) = Rv and then Ib (J) < Ri) then
                  Rv := Mb (J);
                  Ri := Ib (J);
               end if;
            end loop;
            Salida (Q) := Ri;
         end;
      end loop;
   end Mejores;

end Codebook_Search;
