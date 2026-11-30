--  SPDX-License-Identifier: GPL-3.0-or-later

package body Viterbi_Trie with SPARK_Mode is

   --  El Viterbi sobre arreglos con sus largos reales: aca cada acceso se
   --  comprueba contra los limites verdaderos de cada uno.
   procedure Viterbi
     (Raiz, Pieza, Desde : U32_Array;
      Hbyte              : U8_Array;
      Hnodo              : U32_Array;
      Logp               : F32_Array;
      P                  : U8_Array;
      Mejor              : out F64_Array;
      Atras_I, Atras_Id  : in out U32_Array;
      Salida             : in out U32_Array;
      K                  : out Unsigned_64)
   with
     Pre =>
       Raiz'First = 0 and then Raiz'Last = 255
       and then Pieza'First = 0 and then Pieza'Length in 1 .. Tope
       and then Desde'First = 0 and then Desde'Last = Pieza'Last + 1
       and then Hbyte'First = 0 and then Hnodo'First = 0
       and then Hbyte'Last = Hnodo'Last and then Hbyte'Length <= Tope
       and then Logp'First = 0 and then Logp'Length <= Tope
       and then P'First = 0 and then P'Length in 1 .. Tope
       and then Mejor'First = 0 and then Mejor'Last = P'Last + 1
       and then Atras_I'First = 0 and then Atras_I'Last = P'Last + 1
       and then Atras_Id'First = 0 and then Atras_Id'Last = P'Last + 1
       and then Salida'First = 0 and then Salida'Last = P'Last,
     Post =>
       K = Invalido
       or else
         (K in 1 .. Unsigned_64 (P'Length)
          and then
            (for all J in 0 .. Natural (K) - 1 =>
               Unsigned_64 (Salida (J)) < Unsigned_64 (Logp'Length)))
   is
      N     : constant Natural := P'Length;
      Nn    : constant Natural := Pieza'Length;
      Menor : constant IEEE_Float_64 := IEEE_Float_64'First;
      Lim   : constant IEEE_Float_64 := 1.0E300;
      V     : constant Unsigned_64 := Unsigned_64 (Logp'Length);

      Nodo, F, A, B, C : Natural;
      Id, Otro         : Unsigned_32;
      Base, S          : IEEE_Float_64;
   begin
      K := Invalido;
      Mejor := [others => Menor];
      Mejor (0) := 0.0;

      for I in 0 .. N - 1 loop
         Base := Mejor (I);
         --  Menor (no alcanzada) cae fuera, y la suma no puede desbordar.
         if Base >= -Lim and then Base <= Lim then
            if Raiz (Natural (P (I))) >= Unsigned_32 (Nn) then
               return;
            end if;
            Nodo := Natural (Raiz (Natural (P (I))));
            F := I + 1;
            loop
               pragma Loop_Invariant (F in I + 1 .. N and then Nodo < Nn);
               Id := Pieza (Nodo);
               if Id /= Nada then
                  if Unsigned_64 (Id) >= Unsigned_64 (Logp'Length) then
                     return;
                  end if;
                  S := Base + IEEE_Float_64 (Logp (Natural (Id)));
                  if S > Mejor (F) then
                     Mejor (F) := S;
                     Atras_I (F) := Unsigned_32 (I);
                     Atras_Id (F) := Id;
                  end if;
               end if;
               exit when F = N;

               --  Los hijos de Nodo, si el rango cae dentro de Hbyte.
               if Desde (Nodo) > Desde (Nodo + 1)
                 or else Desde (Nodo + 1) > Unsigned_32 (Hbyte'Length)
               then
                  return;
               end if;
               A := Natural (Desde (Nodo));
               B := Natural (Desde (Nodo + 1));
               C := A;
               while C < B and then Hbyte (C) /= P (F) loop
                  pragma Loop_Invariant (C in A .. B - 1);
                  C := C + 1;
               end loop;
               exit when C = B;
               if Hnodo (C) >= Unsigned_32 (Nn) then
                  return;
               end if;
               Nodo := Natural (Hnodo (C));
               F := F + 1;
            end loop;
         end if;
      end loop;

      --  Hacia atras desde el final. Cada paso tiene que ir a una posicion
      --  anterior y traer una pieza que existe; si no, el trie estaba roto.
      declare
         Cuenta : Natural := 0;
         Atras  : Unsigned_32;
      begin
         F := N;
         while F > 0 loop
            pragma Loop_Invariant
              (F <= N and then Cuenta + F <= N
               and then (if Cuenta = 0 then F = N)
               and then
                 (for all J in 0 .. Cuenta - 1 => Unsigned_64 (Salida (J)) < V));
            Atras := Atras_I (F);
            if Unsigned_64 (Atras) >= Unsigned_64 (F)
              or else Unsigned_64 (Atras_Id (F)) >= V
            then
               return;
            end if;
            Salida (Cuenta) := Atras_Id (F);
            Cuenta := Cuenta + 1;
            F := Natural (Atras);
         end loop;
         --  Los pasos que gnatprove 14 no daba solo: el recorrido termino en
         --  0, asi que hubo al menos un token y a lo sumo N.
         pragma Assert (F = 0);
         pragma Assert (Cuenta in 1 .. N);

         --  Al derecho.
         A := 0;
         B := Cuenta;
         --  La salida va despues del invariante: asi vale tambien cuando no
         --  hay ninguna vuelta (un solo token), que gnatprove 14 no veia.
         loop
            pragma Loop_Invariant
              (Cuenta in 1 .. N and then B <= Cuenta and then A <= B
               and then
                 (for all J in 0 .. Cuenta - 1 => Unsigned_64 (Salida (J)) < V));
            exit when A + 1 >= B;
            Id := Salida (A);
            Otro := Salida (B - 1);
            pragma Assert (Unsigned_64 (Id) < V and then Unsigned_64 (Otro) < V);
            Salida (A) := Otro;
            Salida (B - 1) := Id;
            A := A + 1;
            B := B - 1;
         end loop;
         pragma Assert
           (for all J in 0 .. Cuenta - 1 => Unsigned_64 (Salida (J)) < V);
         K := Unsigned_64 (Cuenta);
      end;
   end Viterbi;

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
   is
   begin
      K := Invalido;
      if Nodos not in 1 .. Tope or else Hijos > Tope or else Piezas > Tope
        or else N not in 1 .. Tope
      then
         return;
      end if;
      Viterbi
        (Raiz     => Raiz (0 .. 255),
         Pieza    => Pieza (0 .. Natural (Nodos) - 1),
         Desde    => Desde (0 .. Natural (Nodos)),
         Hbyte    => Hbyte (0 .. Natural (Hijos) - 1),
         Hnodo    => Hnodo (0 .. Natural (Hijos) - 1),
         Logp     => Logp (0 .. Natural (Piezas) - 1),
         P        => P (0 .. Natural (N) - 1),
         Mejor    => Mejor (0 .. Natural (N)),
         Atras_I  => Atras_I (0 .. Natural (N)),
         Atras_Id => Atras_Id (0 .. Natural (N)),
         Salida   => Salida (0 .. Natural (N) - 1),
         K        => K);
      --  Lo que dice Viterbi sobre los cortes, dicho sobre los arreglos
      --  enteros: los mismos elementos, y Logp cortado tiene Piezas.
      if K /= Invalido then
         pragma Assert (K in 1 .. N);
         pragma Assert
           (for all J in 0 .. Natural (K) - 1 =>
              Unsigned_64 (Salida (0 .. Natural (N) - 1) (J))
              < Unsigned_64 (Logp (0 .. Natural (Piezas) - 1)'Length));
         pragma Assert
           (Unsigned_64 (Logp (0 .. Natural (Piezas) - 1)'Length) = Piezas);
         pragma Assert
           (for all J in 0 .. Natural (K) - 1 =>
              Unsigned_64 (Salida (J)) < Piezas);
      end if;
   end Segmentar;

end Viterbi_Trie;
