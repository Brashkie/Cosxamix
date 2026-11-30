--  SPDX-License-Identifier: GPL-3.0-or-later
--
--  El Viterbi del tokenizador unigram sobre un trie, en SPARK (DECISIONES
--  §57). La especificacion ejecutable es `segmentar_rust` en
--  src/viterbi.rs, y este da los mismos tokens: las mismas sumas en f64, el
--  mismo `>` estricto y los finales en el mismo orden.
--
--  Lo que agrega es la prueba. Los indices que recorre salen de los datos del
--  trie (el nodo de un byte, la pieza de un nodo, el rango de sus hijos), asi
--  que un trie roto en C, Rust o Zig lee fuera de los arreglos. Este recibe el
--  largo de cada uno, comprueba cada indice antes de usarlo, y GNATprove
--  demuestra que:
--
--  - ninguna lectura ni escritura cae fuera de su arreglo, ninguna cuenta se
--    desborda y ninguna suma de f64 da infinito, sea cual sea el trie;
--  - si devuelve una cantidad K, esta entre 1 y el largo del texto, y cada
--    uno de los K tokens es una pieza que existe (menor que Piezas): quien
--    llama puede indexar el vocabulario con ellos sin mirar.
--
--  Si el trie esta roto devuelve Invalido, y Rust usa su propia copia.
--
--  Lo que queda fuera de la prueba es la frontera con C: que los punteros
--  apunten a arreglos de al menos esos largos. Eso lo garantiza Rust, que
--  los arma de sus Vec.
--
--  Una diferencia con las otras copias: SPARK no admite infinitos, asi que
--  "posicion no alcanzada" es IEEE_Float_64'First y no -inf, y una posicion
--  con puntaje fuera de +-1e300 se salta. Con logp de f32 haria falta un
--  texto de 1e262 tokens para llegar ahi.

with Interfaces; use Interfaces;

package Viterbi_Trie with SPARK_Mode, Pure is

   type U8_Array  is array (Natural range <>) of Unsigned_8;
   type U32_Array is array (Natural range <>) of Unsigned_32;
   type F32_Array is array (Natural range <>) of IEEE_Float_32;
   type F64_Array is array (Natural range <>) of IEEE_Float_64;

   --  Los arreglos que llegan de C: un puntero al primer elemento. El largo
   --  real viaja aparte, y solo se mira la parte que dice.
   subtype U8_C  is U8_Array  (0 .. Natural'Last - 1);
   subtype U32_C is U32_Array (0 .. Natural'Last - 1);
   subtype F32_C is F32_Array (0 .. Natural'Last - 1);
   subtype F64_C is F64_Array (0 .. Natural'Last - 1);

   --  Ningun largo pasa de 2**30: las cuentas de indices no se acercan a
   --  Natural'Last.
   Tope : constant := 2 ** 30;

   Nada     : constant Unsigned_32 := Unsigned_32'Last;
   Invalido : constant Unsigned_64 := Unsigned_64'Last;

   --  Parte P (N bytes) con el trie: Raiz tiene 256 nodos; Pieza, Nodos;
   --  Desde, Nodos + 1; Hbyte y Hnodo, Hijos; Logp, Piezas. Mejor, Atras_I y
   --  Atras_Id tienen N + 1 lugares y Salida N. K es la cantidad de tokens o
   --  Invalido.
   procedure Segmentar
     (Raiz, Pieza, Desde : U32_C;
      Hbyte              : U8_C;
      Hnodo              : U32_C;
      Logp               : F32_C;
      Nodos, Hijos, Piezas : Unsigned_64;
      P                  : U8_C;
      N                  : Unsigned_64;
      Mejor              : in out F64_C;
      Atras_I, Atras_Id  : in out U32_C;
      Salida             : in out U32_C;
      K                  : out Unsigned_64)
   with
     Export, Convention => C, External_Name => "cosxamix_viterbi_ada",
     Post =>
       K = Invalido
       or else
         (N in 1 .. Tope and then Piezas <= Tope and then K in 1 .. N
          and then
            (for all J in 0 .. Natural (K) - 1 =>
               Unsigned_64 (Salida (J)) < Piezas));

end Viterbi_Trie;
