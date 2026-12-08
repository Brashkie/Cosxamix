--  SPDX-License-Identifier: GPL-3.0-or-later

package body V12_Kernel with SPARK_Mode is

   --  |X * P| de dos enteros de 8 bits.
   Max_Producto : constant := 128 * 128;
   --  |D| de un bloque: 256 productos.
   Max_D : constant := 256 * Max_Producto;
   --  |C| = |(S * Paso) * Xe| <= 65504 * 1 * 1E6, con margen para el
   --  redondeo.
   Max_C : constant := 7.0E10;
   --  |D * C| de una etapa: Max_D * Max_C = 2,94E17, con margen.
   Max_Etapa : constant := 3.0E17;
   --  Lo que suma un bloque (dos etapas), con margen para el redondeo de
   --  las sumas: el invariante del total pide que cada bloque sume menos.
   Max_Bloque : constant := 7.0E17;

   subtype Exponente is Natural range 0 .. 31;
   subtype Mantisa is Natural range 0 .. 1023;

   --  2 ** (-N), para N de 1 a 24: constantes estaticas, exactas en f32 y
   --  sin codigo de elaboracion.
   type Potencias is array (1 .. 24) of IEEE_Float_32;
   Inversas : constant Potencias :=
     [2.0 ** (-1), 2.0 ** (-2), 2.0 ** (-3), 2.0 ** (-4), 2.0 ** (-5), 2.0 ** (-6),
      2.0 ** (-7), 2.0 ** (-8), 2.0 ** (-9), 2.0 ** (-10), 2.0 ** (-11), 2.0 ** (-12),
      2.0 ** (-13), 2.0 ** (-14), 2.0 ** (-15), 2.0 ** (-16), 2.0 ** (-17), 2.0 ** (-18),
      2.0 ** (-19), 2.0 ** (-20), 2.0 ** (-21), 2.0 ** (-22), 2.0 ** (-23), 2.0 ** (-24)];

   --  2 ** (E - 25) para E de 25 a 30.
   type Potencias_Enteras is array (25 .. 30) of Natural;
   Dobles : constant Potencias_Enteras := [1, 2, 4, 8, 16, 32];

   --  Un f16 de dos bytes, sin reinterpretar bits: con cuentas exactas.
   --  Los normales son (1024 + M) * 2 ** (E - 25), que es un entero si
   --  E >= 25 y si no el producto por una potencia de 2 negativa, exacto
   --  porque el valor es representable (lo mismo que dividir, bit a bit, pero
   --  los demostradores acotan mejor un producto). El exponente 31 (infinito
   --  o NaN) no sale de un archivo valido: da 0.
   function F16 (Lo, Hi : Unsigned_8) return IEEE_Float_32
   with Post => abs F16'Result <= Max_F16;

   function F16 (Lo, Hi : Unsigned_8) return IEEE_Float_32 is
      H : constant Unsigned_16 := Unsigned_16 (Lo) or Shift_Left (Unsigned_16 (Hi), 8);
      E : constant Exponente := Exponente (Shift_Right (H, 10) and 16#1F#);
      M : constant Mantisa := Mantisa (H and 16#3FF#);
      V : IEEE_Float_32;
   begin
      if E = 0 then
         V := IEEE_Float_32 (M) / 16_777_216.0;
         pragma Assert (V in 0.0 .. 1.0);
      elsif E = 31 then
         V := 0.0;
      elsif E >= 25 then
         --  E de 25 a 30: (1024 + M) * 2 ** (E - 25) <= 2047 * 32.
         pragma Assert (for all I in Dobles'Range => Dobles (I) in 1 .. 32);
         declare
            P : constant Natural := (1024 + M) * Dobles (E);
         begin
            pragma Assert (P <= 65_504);
            V := IEEE_Float_32 (P);
         end;
      else
         --  E de 1 a 24: por 2 ** (E - 25), de 2 ** (-24) a 1/2.
         pragma Assert (for all I in Potencias'Range => Inversas (I) in 0.0 .. 0.5);
         pragma Assert (Inversas (25 - E) in 0.0 .. 0.5);
         V := IEEE_Float_32 (1024 + M) * Inversas (25 - E);
         pragma Assert (V in 0.0 .. 1024.0);
      end if;
      pragma Assert (V in 0.0 .. Max_F16);
      if H >= 16#8000# then
         V := -V;
      end if;
      return V;
   end F16;

   --  Los dos productos enteros de un bloque.
   procedure Productos
     (T1, T2  : Tabla;
      Bytes   : Bytes_C;
      Xq      : Entrada_C;
      B       : Natural;
      D1, D2  : out Integer_32)
   with
     Pre  => B < Max_Bloques,
     Post => D1 in -Max_D .. Max_D and D2 in -Max_D .. Max_D;

   procedure Productos
     (T1, T2  : Tabla;
      Bytes   : Bytes_C;
      Xq      : Entrada_C;
      B       : Natural;
      D1, D2  : out Integer_32)
   is
      O : constant Natural := 100 * B;
   begin
      D1 := 0;
      D2 := 0;
      for G in 0 .. 31 loop
         pragma Loop_Invariant
           (D1 in -(Integer_32 (8 * G) * Max_Producto) .. Integer_32 (8 * G) * Max_Producto
            and D2 in -(Integer_32 (8 * G) * Max_Producto) .. Integer_32 (8 * G) * Max_Producto);
         declare
            V  : constant Unsigned_32 :=
              Unsigned_32 (Bytes (O + 3 * G))
              or Shift_Left (Unsigned_32 (Bytes (O + 3 * G + 1)), 8)
              or Shift_Left (Unsigned_32 (Bytes (O + 3 * G + 2)), 16);
            I1 : constant Natural := Natural (V and 16#FFF#);
            I2 : constant Natural := Natural (Shift_Right (V, 12) and 16#FFF#);
            X0 : constant Natural := 256 * B + 8 * G;
         begin
            for L in 0 .. 7 loop
               pragma Loop_Invariant
                 (D1 in -(Integer_32 (8 * G + L) * Max_Producto)
                         .. Integer_32 (8 * G + L) * Max_Producto
                  and D2 in -(Integer_32 (8 * G + L) * Max_Producto)
                         .. Integer_32 (8 * G + L) * Max_Producto);
               D1 := D1 + Integer_32 (Xq (X0 + L)) * Integer_32 (T1 (8 * I1 + L));
               D2 := D2 + Integer_32 (Xq (X0 + L)) * Integer_32 (T2 (8 * I2 + L));
            end loop;
         end;
      end loop;
   end Productos;

   --  La parte de una etapa de un bloque, en f64.
   function Etapa (D : Integer_32; S, Paso, X : IEEE_Float_32) return IEEE_Float_64
   with
     Pre  => D in -Max_D .. Max_D and S in -Max_F16 .. Max_F16
             and Paso in 0.0 .. 1.0 and X in 0.0 .. 1.0E6,
     Post => Etapa'Result in -Max_Etapa .. Max_Etapa;

   function Etapa (D : Integer_32; S, Paso, X : IEEE_Float_32) return IEEE_Float_64 is
      Sp : constant IEEE_Float_32 := S * Paso;
      C  : IEEE_Float_32;
   begin
      pragma Assert (Sp in -Max_F16 .. Max_F16);
      C := Sp * X;
      pragma Assert (C in -Max_C .. Max_C);
      return IEEE_Float_64 (D) * IEEE_Float_64 (C);
   end Etapa;

   --  Las dos etapas de un bloque sumadas al total de una entrada, en el
   --  mismo orden que Fila.
   procedure Acumular
     (Total        : in out IEEE_Float_64;
      B            : Natural;
      D1, D2       : Integer_32;
      S1, S2       : IEEE_Float_32;
      Paso1, Paso2 : IEEE_Float_32;
      X            : IEEE_Float_32)
   with
     Pre  => B < Max_Bloques
             and Total in -IEEE_Float_64 (B) * Max_Bloque .. IEEE_Float_64 (B) * Max_Bloque
             and D1 in -Max_D .. Max_D and D2 in -Max_D .. Max_D
             and S1 in -Max_F16 .. Max_F16 and S2 in -Max_F16 .. Max_F16
             and Paso1 in 0.0 .. 1.0 and Paso2 in 0.0 .. 1.0 and X in 0.0 .. 1.0E6,
     Post => Total in -IEEE_Float_64 (B + 1) * Max_Bloque .. IEEE_Float_64 (B + 1) * Max_Bloque;

   procedure Acumular
     (Total        : in out IEEE_Float_64;
      B            : Natural;
      D1, D2       : Integer_32;
      S1, S2       : IEEE_Float_32;
      Paso1, Paso2 : IEEE_Float_32;
      X            : IEEE_Float_32)
   is
   begin
      Total := Total + Etapa (D1, S1, Paso1, X);
      Total := Total + Etapa (D2, S2, Paso2, X);
   end Acumular;

   function Fila
     (T1, T2  : Tabla;
      Pasos   : Dos_Pasos;
      Bytes   : Bytes_C;
      Bloques : Unsigned_64;
      Xq      : Entrada_C;
      Xe      : Escalas_C) return IEEE_Float_32
   is
      Nb    : constant Natural := Natural (Bloques);
      Total : IEEE_Float_64 := 0.0;
   begin
      for B in 0 .. Nb - 1 loop
         pragma Loop_Invariant
           (Total in -IEEE_Float_64 (B) * Max_Bloque .. IEEE_Float_64 (B) * Max_Bloque);
         declare
            D1, D2 : Integer_32;
            O      : constant Natural := 100 * B;
         begin
            Productos (T1, T2, Bytes, Xq, B, D1, D2);
            Acumular
              (Total, B, D1, D2,
               F16 (Bytes (O + 96), Bytes (O + 97)), F16 (Bytes (O + 98), Bytes (O + 99)),
               Pasos (0), Pasos (1), Xe (B));
         end;
      end loop;
      --  Como en Filas4: cada bloque se suma con Acumular, cuya
      --  postcondicion da la cota de B + 1. Escrita a mano, el gnatprove 14
      --  de CI no llegaba de la invariante a que el total entra en f32.
      pragma Assert
        (Total in -IEEE_Float_64 (Nb) * Max_Bloque .. IEEE_Float_64 (Nb) * Max_Bloque);
      pragma Assert (IEEE_Float_64 (Nb) * Max_Bloque <= 5.0E22);
      pragma Assert (Total in -5.0E22 .. 5.0E22);
      return IEEE_Float_32 (Total);
   end Fila;

   type Enteros4 is array (0 .. 3) of Integer_32;

   --  Productos con 4 entradas: cada punto se lee una vez y se multiplica
   --  por las 4 (escritas una por una, para que los indices sean lineales).
   procedure Productos4
     (T1, T2 : Tabla;
      Bytes  : Bytes_C;
      Xq     : Entradas4_C;
      Largo  : Natural;
      B      : Natural;
      D1, D2 : out Enteros4)
   with
     Pre  => B < Max_Bloques and then Largo <= 256 * Max_Bloques
             and then 256 * B + 256 <= Largo,
     Post => (for all R in 0 .. 3 => D1 (R) in -Max_D .. Max_D and D2 (R) in -Max_D .. Max_D);

   procedure Productos4
     (T1, T2 : Tabla;
      Bytes  : Bytes_C;
      Xq     : Entradas4_C;
      Largo  : Natural;
      B      : Natural;
      D1, D2 : out Enteros4)
   is
      O : constant Natural := 100 * B;
   begin
      D1 := [others => 0];
      D2 := [others => 0];
      for G in 0 .. 31 loop
         pragma Loop_Invariant
           (for all R in 0 .. 3 =>
              D1 (R) in -(Integer_32 (8 * G) * Max_Producto)
                        .. Integer_32 (8 * G) * Max_Producto
              and D2 (R) in -(Integer_32 (8 * G) * Max_Producto)
                        .. Integer_32 (8 * G) * Max_Producto);
         declare
            V  : constant Unsigned_32 :=
              Unsigned_32 (Bytes (O + 3 * G))
              or Shift_Left (Unsigned_32 (Bytes (O + 3 * G + 1)), 8)
              or Shift_Left (Unsigned_32 (Bytes (O + 3 * G + 2)), 16);
            I1 : constant Natural := Natural (V and 16#FFF#);
            I2 : constant Natural := Natural (Shift_Right (V, 12) and 16#FFF#);
            X0 : constant Natural := 256 * B + 8 * G;
         begin
            for L in 0 .. 7 loop
               pragma Loop_Invariant
                 (for all R in 0 .. 3 =>
                    D1 (R) in -(Integer_32 (8 * G + L) * Max_Producto)
                              .. Integer_32 (8 * G + L) * Max_Producto
                    and D2 (R) in -(Integer_32 (8 * G + L) * Max_Producto)
                              .. Integer_32 (8 * G + L) * Max_Producto);
               declare
                  P1 : constant Integer_32 := Integer_32 (T1 (8 * I1 + L));
                  P2 : constant Integer_32 := Integer_32 (T2 (8 * I2 + L));
                  I  : constant Natural := X0 + L;
               begin
                  D1 (0) := D1 (0) + Integer_32 (Xq (I)) * P1;
                  D2 (0) := D2 (0) + Integer_32 (Xq (I)) * P2;
                  D1 (1) := D1 (1) + Integer_32 (Xq (Largo + I)) * P1;
                  D2 (1) := D2 (1) + Integer_32 (Xq (Largo + I)) * P2;
                  D1 (2) := D1 (2) + Integer_32 (Xq (2 * Largo + I)) * P1;
                  D2 (2) := D2 (2) + Integer_32 (Xq (2 * Largo + I)) * P2;
                  D1 (3) := D1 (3) + Integer_32 (Xq (3 * Largo + I)) * P1;
                  D2 (3) := D2 (3) + Integer_32 (Xq (3 * Largo + I)) * P2;
               end;
            end loop;
         end;
      end loop;
   end Productos4;

   procedure Filas4
     (T1, T2  : Tabla;
      Pasos   : Dos_Pasos;
      Bytes   : Bytes_C;
      Bloques : Unsigned_64;
      Xq      : Entradas4_C;
      Xe      : Escalas4_C;
      Salida  : out Salida4)
   is
      type Totales is array (0 .. 3) of IEEE_Float_64;
      Nb    : constant Natural := Natural (Bloques);
      Largo : constant Natural := 256 * Nb;
      Total : Totales := [others => 0.0];
   begin
      for B in 0 .. Nb - 1 loop
         pragma Loop_Invariant
           (for all R in 0 .. 3 =>
              Total (R) in -IEEE_Float_64 (B) * Max_Bloque .. IEEE_Float_64 (B) * Max_Bloque);
         declare
            D1, D2 : Enteros4;
            O      : constant Natural := 100 * B;
            S1     : constant IEEE_Float_32 := F16 (Bytes (O + 96), Bytes (O + 97));
            S2     : constant IEEE_Float_32 := F16 (Bytes (O + 98), Bytes (O + 99));
         begin
            Productos4 (T1, T2, Bytes, Xq, Largo, B, D1, D2);
            Acumular (Total (0), B, D1 (0), D2 (0), S1, S2, Pasos (0), Pasos (1), Xe (B));
            Acumular (Total (1), B, D1 (1), D2 (1), S1, S2, Pasos (0), Pasos (1), Xe (Nb + B));
            Acumular (Total (2), B, D1 (2), D2 (2), S1, S2, Pasos (0), Pasos (1), Xe (2 * Nb + B));
            Acumular (Total (3), B, D1 (3), D2 (3), S1, S2, Pasos (0), Pasos (1), Xe (3 * Nb + B));
         end;
      end loop;
      --  Hasta 65.536 bloques de menos de 7E17: menos de 4,6E22, que entra en
      --  f32.
      pragma Assert
        (for all R in 0 .. 3 =>
           Total (R) in -IEEE_Float_64 (Nb) * Max_Bloque .. IEEE_Float_64 (Nb) * Max_Bloque);
      pragma Assert (IEEE_Float_64 (Nb) * Max_Bloque <= 5.0E22);
      pragma Assert (for all R in 0 .. 3 => Total (R) in -5.0E22 .. 5.0E22);
      Salida := [for R in 0 .. 3 => IEEE_Float_32 (Total (R))];
   end Filas4;

end V12_Kernel;
