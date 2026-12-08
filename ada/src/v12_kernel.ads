--  SPDX-License-Identifier: GPL-3.0-or-later
--
--  El producto de una fila de pesos en v12 con una entrada en i8, en Ada y
--  en SPARK (DECISIONES §66). El contrato y la especificacion ejecutable
--  estan en src/v12.rs (`fila_referencia`): por bloque de 256 pesos (100
--  bytes: 32 grupos de 3 bytes con I1 | I2 << 12, y S1 y S2 en f16), los dos
--  productos enteros exactos D1 y D2; C = (S * Paso) * Xe en f32; Total :=
--  Total + D * C en f64, con el producto exacto (23 por 24 bits); y al final
--  Total a f32.
--
--  Es la copia que se demuestra: GNATprove prueba que con la precondicion
--  ningun indice se sale (los de 12 bits contra los 4.096 puntos, los bytes
--  de la fila y la entrada), que las sumas enteras no se desbordan y que el
--  resultado entra en f32. Lo que la precondicion pide es lo que garantiza
--  el que llama en Rust (`v12::fila_con`).

with Interfaces; use Interfaces;

package V12_Kernel with SPARK_Mode is

   Puntos      : constant := 4096;
   Max_Bloques : constant := 2 ** 16;

   type I8_Array is array (Natural range <>) of Integer_8;
   type U8_Array is array (Natural range <>) of Unsigned_8;
   type F32_Array is array (Natural range <>) of IEEE_Float_32;

   --  Los arreglos que llegan de C: un puntero al primer elemento, con el
   --  largo maximo que admite la precondicion.
   subtype Tabla is I8_Array (0 .. 8 * Puntos - 1);
   subtype Dos_Pasos is F32_Array (0 .. 1);
   subtype Bytes_C is U8_Array (0 .. 100 * Max_Bloques - 1);
   subtype Entrada_C is I8_Array (0 .. 256 * Max_Bloques - 1);
   subtype Escalas_C is F32_Array (0 .. Max_Bloques - 1);

   --  |S| de un f16 finito.
   Max_F16 : constant := 65_504.0;

   function Fila
     (T1, T2  : Tabla;
      Pasos   : Dos_Pasos;
      Bytes   : Bytes_C;
      Bloques : Unsigned_64;
      Xq      : Entrada_C;
      Xe      : Escalas_C) return IEEE_Float_32
   with
     Pre =>
       Bloques <= Max_Bloques
       and then (for all P of Pasos => P in 0.0 .. 1.0)
       and then (for all B in 0 .. Natural (Bloques) - 1 => Xe (B) in 0.0 .. 1.0E6),
     Export, Convention => C, External_Name => "cosxamix_v12_fila_ada";

   --  Cuatro entradas seguidas (la entrada R empieza en R * 256 * Bloques)
   --  y sus escalas (las de R empiezan en R * Bloques).
   subtype Entradas4_C is I8_Array (0 .. 4 * 256 * Max_Bloques - 1);
   subtype Escalas4_C is F32_Array (0 .. 4 * Max_Bloques - 1);
   subtype Salida4 is F32_Array (0 .. 3);

   --  La misma cuenta que Fila con 4 entradas a la vez (el prefill): los
   --  puntos de cada grupo se buscan una vez y sirven para las 4.
   procedure Filas4
     (T1, T2  : Tabla;
      Pasos   : Dos_Pasos;
      Bytes   : Bytes_C;
      Bloques : Unsigned_64;
      Xq      : Entradas4_C;
      Xe      : Escalas4_C;
      Salida  : out Salida4)
   with
     Pre =>
       Bloques <= Max_Bloques
       and then (for all P of Pasos => P in 0.0 .. 1.0)
       and then (for all I in 0 .. 4 * Natural (Bloques) - 1 => Xe (I) in 0.0 .. 1.0E6),
     Export, Convention => C, External_Name => "cosxamix_v12_filas4_ada";

end V12_Kernel;
