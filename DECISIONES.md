# Decisiones, con la medición que las sostiene

Este archivo existe porque las decisiones sin su medición se olvidan y se
revierten. Cada entrada dice **qué se probó, qué dio y qué se decidió** — y las
que salieron mal están acá igual, que son las que más ahorran tiempo.

Regla de la casa: nada entra por parecer buena idea. Entra por medir mejor que
lo que había, o por habilitar una plataforma donde no había nada.

---

## Índice

| | decisión | veredicto |
|---|---|---|
| 1 | Imitar el dialecto de Ollama en vez de inventar uno | adoptado |
| 2 | candle como motor, no llama.cpp | adoptado |
| 3 | Frontera de kernels con Zig | adoptado, por cobertura |
| 4 | D en el camino crítico | descartado |
| 5 | ASM, Fortran y Ada en la frontera | ASM dentro; Fortran y Ada, desde la 0.12.0 (§37, §41) |
| 6 | Embeddings sin descuantizar | adoptado, −431 MB |
| 7 | Caché de atención por sesión | adoptado, −76% al intercalar |
| 8 | Qwen2.5-3B en vez de 0,5B o 1,5B | adoptado |
| 9 | Q3_K_M en vez de Q4_K_M o IQ3 | adoptado, −363 MB |
| 10 | Decodificación especulativa | **implementada y borrada** |
| 11 | Kernel fusionado propio de Q3_K | **no escrito: ya existe** |
| 12 | Redes de tensores (MPS) | aplazado, ataca el lado equivocado |
| 13 | QNLP / DisCoCat | fuera de alcance |
| 14 | El nombre: Cosxamix | adoptado, verificado en 9 fuentes |
| 15 | La comprobación de límites costaba más que todos los kernels | arreglado |
| 16 | daiss: qué es nuestro y por qué dice `qwen2` | adoptado |
| 17 | El disco hace 41 MB/s | medido, cambia cuentas |
| 18 | `mmap` para los pesos | adoptado, 1,25x en la carga |
| 19 | El tokenizador propio | adoptado, 3,4% más tokens, modelo 9x más chico |
| 20 | Zig se compila para lo mismo que Rust | adoptado |
| 21 | Q3_K en tres lenguajes | el algoritmo dio 1,65x, el lenguaje nada |
| 22 | `sdot` desde C | adoptado en ARM |
| 23 | El motor propio, por defecto | adoptado, 11/15 contra 10 |
| 24 | La matmul por bloques del prefill | adoptado |
| 25 | El decode, medido dentro del forward | medido |
| 26 | El prefijo entre conversaciones | adoptado |
| 27 | `tokenizers` fuera del motor | adoptado |
| 28 | Escribir k-quants | adoptado |
| 29 | Chavín, el modelo grande | escrito, 2,38 tok/s |
| 30 | El kernel de Q2_K | adoptado |
| 31 | JSON: dónde está y dónde no | decidido |
| 32 | Entrenar desde cero | adoptado, por debajo de `xz` |
| 33 | El techo de verdad | ~81-87% del techo de memoria |
| 34 | El kernel de Q5_K | adoptado |
| 35 | Q3_K por hilo | cerrado: no queda más sin perder precisión |
| 36 | Sin candle | adoptado: imágenes 2,3x, LoRA 1,9x |
| 37 | Qwen3 y el primer kernel en Fortran | adoptados; Fortran empata en x86 |
| 38 | El prefill de 47 a 57 tok/s, binario −22% | adoptado |
| 39 | La memoria del motor; caché en f16, atención por cabeza | adoptado |
| 40 | Pesos como fórmulas: E8 | primer filtro pasado; la simulación era solo `ffn_down` (§42) |
| 41 | Ada/SPARK: los límites de cada tensor | adoptado, 110 obligaciones |
| 42 | E8 con la Hessiana, secuencial y en su métrica | un tercio de la KL de Q2_K con −20% de bits; no alcanza a Q3_K; en el 0,5B (§43) |
| 43 | E8 en el 3B | KL 0,66 contra 0,91 de Q2_K, pero batería 1/15 contra 7/15: la calibración no generaliza |
| 44 | Calibrar con chat | el modelo escribe su calibración: 5/15 en vez de 1/15, KL de otro tema bajo Q2_K |
| 45 | Perfil `probar` | recompilar en 5,2 s en vez de 29,2, misma velocidad en F16 |
| 46 | E8 residual | 11/15 como el F16 con 4,125 bits; 9/15 con 3,125 contra 7/15 de Q3_K |
| 47 | El kernel de E8 | en enteros y en frío, 0,48x de Q4_K: lo que cuesta es armar los puntos, no el diccionario |
| 48 | La especulativa, otra vez | verificar 4 cuesta 1,94 tokens; el 0,5B acierta el 76% pero cuesta 0,58 del 3B: falta un borrador de 0,1 |
| 49 | Q5_0 y Q8_0 fusionados | el 0,5B de 41,6 a 20 ms por token; como borrador, 1,11x en la cuenta; recortar la salida no sirve |
| 50 | La especulativa, escrita y medida | exacta (0 de 36 respuestas distintas) pero 1,03x; kernels de varias filas: verificar 2 cuesta 1,20 y no 1,34 |
| 51 | Borrador de n-gramas | 1,04x sin RAM extra, hasta 1,13x al reescribir un texto; borrador de 3 como mucho, para que sea exacta |
| 52 | N-gramas en el motor, con muestreo | la misma distribución, 1,03-1,04x con temperatura; encendido por defecto; un 6% «más lento» que era la medición |
| 53 | El caché en Q8_0, con las claves equilibradas | 47% menos por token, KL 0,0015 en el 3B y ≤ 0,006 en los cuatro modelos, misma velocidad; por defecto |
| 54 | Unigram con Viterbi contra BPE, para daiss | comprime igual (±1%); aprende más rápido al principio y empata a 1.500 pasos; queda como opción, el BPE sigue |
| 55 | Muestrear según la entropía, y min-p | la compuerta por entropía da lo mismo que min-p solo; min-p 0,05 acierta 9,92/15 contra 9,42 de top-p, por defecto en el motor |
| 56 | Q5_0 y Q8_0 en cinco lenguajes | C iba al doble que los intrínsecos de Rust con el mismo algoritmo: una dependencia falsa que puso LLVM; arreglada, Rust al doble; el forward no cambia (RAM) |
| 57 | El Viterbi del unigram sobre un trie, en Rust, C, Zig y Ada/SPARK | 2,1 veces más rápido que con `HashMap`, los mismos tokens; los cuatro empatan, y el de SPARK tiene demostrado que no lee fuera de los arreglos |
| 58 | La entropía de los logits en Rust, C, Zig y Fortran | una exponencial propia en f32: de 934 a 85 µs por token en Rust; C 122, Zig 140, Fortran 212 |
| 59 | El kernel de E8, otra vez: era la caché | con el diccionario en L1 el kernel en enteros va 2,2x; dos etapas de 4.096 puntos (32 KB) leen a 0,74-1,02x de Q4_K en frío; `vpgatherdq`, peor |
| 60 | Dos etapas de diccionarios de 4.096 puntos aprendidos | 10% menos error en los pesos que E8 residual en las raíces, pero 15% más KL en el 0,5B (0,241 contra 0,210); queda como opción más rápida, no más fiel |
| 61 | El caché en Q8_0 con un primer prefill de un token | el equilibrio de las claves se fijaba con el máximo de un solo token: KL 1,27 en vez de 0,11 en el 0,5B midiendo de a un token; ahora hace falta un primer prefill de 16 |
| 62 | La Hessiana amortiguada, y una fila rota | con λ = 0,01 (el de GPTQ) la compensación sobreajusta a la calibración: una fila de `ffn_up` rompía los diccionarios (KL 0,995); con λ = 0,1 E8 residual baja de 0,2305 a 0,1898 y los diccionarios quedan en 0,212-0,214 |
| 63 | Cuantizar con menos CPU, y la búsqueda en diccionario en siete copias | E8 residual en el 0,5B de 3.310 a 1.538 s de CPU (−54%) y los diccionarios de 1.515 a 588 s de reloj, con la misma KL; el kernel de búsqueda va 3,3x en ensamblador, 3,1x en Zig, 3,0x en C, 2,6x en Rust, 2,1x en Fortran y 1,7x en Ada |
| 64 | Los diccionarios de 12 bits no pierden en las colas | La hipótesis de la §60 era falsa: en el 1% de grupos más grandes los diccionarios dejan menos error que E8 residual (0,040-0,049 contra 0,058-0,071 en el 0,5B); pesar las colas, entrenar las dos etapas juntas o sobre pesos reales no mejora; la diferencia de KL está dentro de lo que la KL de 602 tokens no distingue |
| 65 | Qwen3-4B en 3,125 bits: más inteligencia con los mismos MB | Con los diccionarios de 12 bits el 4B pesa lo del 3B de hoy y saca 66/75 contra 59/75; en 2.871 tokens se aparta del F16 menos que el Q3_K_M oficial (KL 0,119 contra 0,137, diferencia +0,018 ± 0,017), que pesa un 19% más; E8 residual queda abajo en la batería (63); los diccionarios son el formato para el motor |
| 66 | Los diccionarios de 12 bits dentro del motor | tipo GGUF `V12`, 100 bytes por 256 pesos, kernel en siete copias que dan lo mismo bit a bit (la de Ada demostrada con SPARK, 341 comprobaciones); el Qwen3-4B pesa 1.664 MB, saca 69/75 (el Q3_K_M oficial 70) y en KL no se separa de él (0,126 contra 0,137, −0,011 ± 0,013); pero genera a 7,0 tok/s contra 10,2: el kernel espera a las tablas, que no caben en L1 |
| 67 | V12 de a cuatro entradas, y las tablas no eran todo | kernel de varias entradas en las siete copias, bit a bit igual (Ada: 477 comprobaciones); el prefill por matriz va 2,1-2,5 veces más rápido y el del 4B baja de 3.265 a 2.466 ms; con las tablas en L1 el kernel gana solo un 5-23%, y los puntos de 4 bits suben un 3% el error: el formato no cambia, lo que frena es armar los puntos |
| 68 | Dónde se va el tiempo del kernel de V12: todavía no se sabe | de un hilo, V12 gasta 4,4-4,5 ns por tramo de 32 pesos y Q3_K 1,8-2,1; `vpgatherdq` va 3,5 veces más lento (Downfall, probablemente); con las tablas siempre en L1 o sin tablas gana como mucho un 12%; los recortes al decodificado no ganan; hace falta un perfilador con contadores |
| 69 | Los contadores del procesador: V12 hace tres veces más instrucciones | con `wpr` (viene con Windows): V12 ejecuta 61 instrucciones por tramo a 3,1 por ciclo, y Q3_K 21 a 2,7; la frecuencia (4,0 GHz), la caché (0,16 fallos de LLC por tramo, igual que Q3_K) y los saltos (0,015 por tramo) no explican nada; para ganar hay que hacer menos instrucciones, sobre todo al decodificar los índices |
| 70 | Menos instrucciones no alcanzó; dos filas a la vez, sí | puntos y entrada en i16 hacen menos instrucciones y tardan lo mismo; adelantar los puntos pierde; dos filas con la misma entrada solapan las cadenas y ganan un 14-17%; perfilador propio sin administrador (`--perfil`); el decode pasa a dos filas, en las siete copias |
| A-D | [las cuatro investigaciones recibidas](#apéndice-las-investigaciones-recibidas-una-por-una) | qué se tomó de cada una |

---

## 1. Imitar el dialecto de Ollama

WinsiBot le habla a Ollama por **exactamente dos endpoints**: `GET /api/tags` y
`POST /v1/chat/completions`. Implementándolos, Cosxamix es un reemplazo directo sin
tocar una línea del bot — solo apuntar `OLLAMA_URL`.

Se eligió eso sobre inventar un formato propio porque permite cambiar el motor
de abajo, o volver a Ollama, sin tocar a quien consume. Un formato propio
obligaría a modificar cada cliente y mantenerlo para siempre, a cambio de nada.

La única extensión es `cosxamix_sesion` en el cuerpo, que Ollama ignora sin
quejarse.

---

## 2. candle, no llama.cpp

| | candle | llama.cpp |
|---|---|---|
| dependencias | 155 crates, Rust puro | + toolchain de C++ por plataforma |
| build release | 84 s | minutos, con compilador instalado |
| cruza a `aarch64-linux-android` | **sí** | con NDK y pelea |

Decide la última fila: Termux es un objetivo, y un motor que pide compilador de
C++ en el teléfono reintroduce el requisito que se quería quitar.

**Trampa que solo se vio probando**: `tokenizers` trae por defecto el feature
`onig` — Oniguruma, una librería de C — y rompe el cruce a Android con
`failed to run custom build command for onig_sys`. Con
`default-features = false` usa `fancy-regex`, Rust puro, y toda la pila cruza.

---

## 3. Zig: se queda, pero no por lo que uno esperaría

Dos kernels implementados por triplicado (referencia Rust, Rust+AVX2, Zig):

**`dot`**, mediana de Criterion:

| n | escalar | AVX2 | Zig | Zig vs AVX2 |
|---|---:|---:|---:|---:|
| 1.024 | 1,039 µs | **54,1 ns** | 58,2 ns | +7,5% |
| 65.536 | 75,9 µs | 8,53 µs | **8,50 µs** | empate |
| 1.000.003 | 1,633 ms | **933 µs** | 1,010 ms | +8,2% |

**`rmsnorm`**:

| n | escalar | AVX2 | Zig |
|---|---:|---:|---:|
| 2.048 | 2,874 µs | **294,6 ns** | 375,4 ns |
| 8.192 | 12,185 µs | **1,970 µs** | 2,033 µs |

**En x86-64 Zig pierde por 3-8%.** Por velocidad sola, la regla 3 lo borraría.

Se queda por **cobertura**: el mismo `dot.zig`, sin tocar una línea, compila
para `aarch64-linux-gnu` y `aarch64-linux-android`. El camino de Rust es
`core::arch::x86_64`, solo x86 — en un teléfono cae a la referencia escalar, 19
veces más lenta. Un kernel portable que rinde casi como el específico vale más
que uno específico que en media flota no existe.

La regla 3 se reformuló por esto: *ganarle a la referencia **o** habilitar una
plataforma donde no había aceleración*.

**Coste de cruzar la FFI**, medido con funciones vacías: **~0,8 ns**. Para `dot`
con n=1024 es el 1,5% del total. Antes la guía afirmaba "menos de 1,5 ns" sin
respaldo; acertaba, pero no estaba medido.

---

## 4. D: fuera del camino crítico

`ldc2` usa LLVM, el mismo backend que Rust y Zig, así que en álgebra pura no
puede ser intrínsecamente más rápido. Y su runtime y GC no cruzan bien una FFI
de este tipo: habría que usar BetterC, y ahí pierde casi todo lo que lo hace D.

Súmese que Zig cruza a Termux sin cadena de herramientas y D no.

---

## 5. Los lenguajes que todavía no entraron, y qué los haría entrar

La frontera de `src/kernels/` no es "Rust y Zig": es Rust y **el lenguaje que
gane la medición**. Zig está porque cubre ARM, no porque sea el único
candidato. Lo que sigue es qué aporta cada uno y qué falta para que entre,
escrito para que la pregunta no haya que rehacerla.

### Ensamblador: escrito y medido

Hasta la 0.3.0 este punto decía "el método es bueno, el momento no" y se
apoyaba en un razonamiento: que el bucle que importa ya está escrito a mano en
candle. Razonar no es medir. Así que se escribió.

El kernel vive en **dos archivos de ensamblador sueltos**,
`kernels/dot_avx2_win64.s` y `kernels/dot_avx2_sysv.s`, no en `asm!` metido
entre Rust.

**El ensamblador es el único lenguaje de esta frontera que tiene que saber de
la plataforma, y resultó depender de tres cosas y no de una.** Rust, Zig y
Fortran no se enteran de ninguna:

| | |
|---|---|
| **convención de llamada** | Windows pasa en `rcx rdx r8 r9`, System V en `rdi rsi rdx rcx` |
| **formato de objeto** | `.type sym, @function` es de ELF; el de Mach-O lo rechaza con *unknown directive* |
| **decoración de símbolos** | en Mach-O una función de C se llama `_foo` para el enlazador, en ELF `foo` |

Las dos últimas se aprendieron rompiendo el build de macOS en CI, después de
compilar 155 crates. El archivo de System V sirve ahora para Linux y macOS
porque no lleva la directiva de ELF y define el símbolo con y sin guion bajo.

Y una trampa de método que costó una afirmación falsa: **`cargo check` no
sirve para comprobar esto**. No genera código, así que nunca ensambla el
`global_asm!` y pasa aunque el archivo esté roto. Hace falta
`cargo build --lib`, que sí compila y no necesita SDK porque no enlaza.
Comprobado reintroduciendo el bug a propósito: con `check` pasa, con
`build --lib` da el mismo *unknown directive* que CI.

Se ensamblan con LLVM por `global_asm!`, así que no hace falta ningún
ensamblador externo. Cuatro acumuladores, `vfmadd231ps` con el segundo operando
en memoria, 32 elementos por vuelta, y solo registros volátiles —`ymm0` a
`ymm5`— para no tener que salvar `xmm6`-`xmm15`, que en Windows x64 son no
volátiles. La cola y la suma horizontal son
**el mismo código** que la versión de intrínsecos, factorizado en
`x86::reducir_y_cola`, para que lo único que separe a las dos sea el bucle. El
resultado sale **bit a bit idéntico**, comprobado en largos de 0 a 4097.

Criterion, mediana:

| n | AVX2 (intrínsecos) | ensamblador | |
|---:|---:|---:|---|
| 1.024 | **49,4 ns** | 50,3 ns | +1,9% |
| 4.096 | **216,0 ns** | 217,1 ns | +0,5% |
| 65.536 | 7,96 µs | **7,79 µs** | −2,1% |
| 1.000.003 | **146,5 µs** | 183,4 µs | **+25%** |

**No gana.** Empata en los tamaños chicos, gana un 2% en uno, y pierde un 25%
en el más grande — donde LLVM claramente hace algo que el bucle a mano no:
prefetch, o un desenrollado distinto para datos que no entran en caché.

El kernel se deja en el árbol y en el banco, pero **fuera del despachador**:
no es un backend, es una medición que se puede repetir. Importa porque el
resultado **depende de la microarquitectura**, y hay un caso donde podría dar
vuelta: candle no usa **AVX-512** —`avx.rs` es de 256 bits— ni **SVE**
—`neon.rs` es de 128—, y esta máquina es un i5-10400, que no tiene AVX-512.
En una que lo tenga, duplicar el ancho del vector es algo que el compilador no
va a hacer solo mientras candle no se lo pida.

Lo que quedó claro, y vale más que el kernel: **contra un bucle que LLVM ya
vectoriza bien, escribirlo a mano no compra nada.** El sitio del ensamblador
es donde el compilador no tiene permiso para ir, no donde ya está.

### Cuándo entra el ensamblador, con un criterio comprobable

La pregunta vuelve, así que acá queda contestada con una medición y no con
"cuando el perfilado lo diga".

**El ensamblador gana donde el compilador se queda sin registros.** Es el
motivo por el que los microkernels de BLIS y OpenBLAS son ensamblador: cuando
hay que mantener doce o dieciséis acumuladores vivos a la vez, el asignador de
registros empieza a volcar a memoria, y volcar dentro del bucle caliente cuesta
más que cualquier cosa que el compilador gane reordenando.

Así que el criterio es inspeccionable, no opinable: **mirar el ensamblador
generado y contar volcados dentro del bucle**. Medido hoy sobre nuestros
kernels:

| kernel | líneas | registros `ymm` usados | volcados en el bucle |
|---|---:|---:|---:|
| `dot_i8_escalado_avx2` | 63 | 6 de 16 | **0** |
| `dot_i8_avx2` | 224 | 6 de 16 | **0** |
| `dot_avx2` | 84 | 8 de 16 | **0** |

Los cuatro `vmovaps [rsp...]` que aparecen en `dot_avx2` son el prólogo
guardando `xmm6` y `xmm7`, que en Windows x64 son no volátiles. No son
volcados de presión.

**Con 6 registros de 16 ocupados no hay nada que un humano pueda recuperar**, y
eso explica sin misterio por qué el `dot` en ensamblador salió bit a bit
idéntico y perdió un 25% en el tamaño grande.

#### Lo que sí abriría la puerta

Un **microkernel con bloqueo de registros**: calcular un bloque de salidas de
una vez —por ejemplo 4 columnas por 2 filas— manteniendo ocho acumuladores
vivos más los operandos. Eso sube la presión a propósito, y es además la
optimización que hace falta, porque reutiliza cada vector de pesos cargado para
varias filas en vez de releerlo.

El criterio queda así, y es falsable:

1. escribir el microkernel bloqueado con intrínsecos;
2. medirlo y **mirar si LLVM vuelca dentro del bucle**;
3. si vuelca, ahí va el ensamblador, y se compara contra la versión con
   intrínsecos — no contra código genérico.

Si no vuelca, no entra. Como hasta ahora.

### Se ejecutó el criterio, y la respuesta es que no

Se escribió `dot_q4k_i8_x4_avx2`: el kernel fusionado de Q4_K para **cuatro
columnas de una vez**, con los cuatro acumuladores vivos y la entrada cargada
una sola vez en vez de cuatro.

Los dos pasos del criterio, medidos:

| kernel | instrucciones | ymm usados | volcados a pila |
|---|---:|---:|---:|
| `dot_i8_escalado_avx2` | 151 | 6/16 | **0** |
| `dot_q3k_i8_avx2` | 277 | 8/16 | **0** |
| `dot_q4k_i8_avx2` | 568 | 8/16 | **0** |
| `dot_q4k_i8_x4_avx2` | 1031 | **12/16** | **0** |

LLVM subió a 12 registros y **no volcó nada**. Y lo segundo, que ni siquiera
hacía falta preguntar: el bloqueo es **más lento**, 855 ns contra 712 de
cuatro llamadas sueltas, un 20% peor.

**El motivo no tiene nada que ver con registros**, que es lo interesante.
Cuatro llamadas sueltas recorren **una fila contigua cada una**: acceso
secuencial perfecto, que es lo que el prefetcher hace bien. La bloqueada salta
entre cuatro filas separadas por el ancho de una fila entera, o sea cuatro
flujos entrelazados. Lo que se ahorra —una carga de la entrada, que está en
L1— cuesta menos que lo que se pierde.

Y el ensamblador no arregla eso: el patrón de acceso es del algoritmo, no de
la selección de instrucciones. Una persona escribiendo a mano choca con los
mismos cuatro flujos.

Por la regla 3 el microkernel se borró. Y con él se cierra la pregunta que
esta sección dejaba abierta desde hace versiones:

> **No hay ninguna apertura para el ensamblador en este código hoy.** Se midió
> la presión de registros de los cuatro kernels calientes —ninguno pasa de
> 12 de 16, ninguno vuelca— y se construyó el único algoritmo que se suponía
> que la crearía, que resultó más lento por una razón ajena a los registros.

Lo que **sí** apareció en el camino, y es lo contrario de lo que se buscaba:
el bloqueo que gana ya estaba puesto, y es el otro. `matmul_i8_fusionado`
recorre una columna de pesos y la usa para las `m` filas de entrada: un solo
flujo de pesos, contiguo, reutilizado. Bloquear por el lado de la salida
rompía justamente eso.

### Qué es exactamente lo que hay en `kernels/*.s`, dicho sin adornos

Conviene que esto esté escrito, porque mirando el repositorio la pregunta
aparece sola: los dos `.s` cubren `cosxamix_dot_bloques`, que es el producto
punto de `f32` —el **primer** kernel del proyecto— y **no** cubren los
fusionados de Q4_K y Q3_K, que son el camino caliente de hoy. El ensamblador
no siguió al resto.

Eso no es un olvido, y tampoco es que dé igual. Es el resultado de lo medido
arriba: ninguno de los cuatro kernels calientes pasa de 12 de 16 registros,
ninguno vuelca, el único algoritmo que iba a crear presión salió 20% más
lento, y adelantar el trabajo escalar fuera del bucle vectorial no movió la
aguja —188,9 ns contra 186,2, dentro del ruido—, o sea que LLVM ya lo estaba
programando bien. Tres hipótesis, tres mediciones, ninguna apertura.

Para qué siguen entonces: están **verificados idénticos a los intrínsecos**
por un test, y un job de CI comprueba que ensamblan en los tres formatos de
objeto —ELF, COFF y Mach-O—, que es donde se rompió un release una vez por
una directiva `.type` que solo existe en ELF. Ese valor es real y no depende
de que sean el camino rápido.

**Qué los haría crecer.** Una medición, no una intención. En concreto,
cualquiera de estas tres:

1. que un kernel caliente empiece a volcar registros a la pila;
2. que aparezca una instrucción que el compilador no emite y la CPU tenga
   —`vpdpbusd` de AVX-VNNI haría en una lo que hoy son dos, `vpmaddubsw` más
   `vpmaddwd`, pero este i5-10400 es Comet Lake y no la tiene, así que medirlo
   acá es imposible—;
3. que el perfil muestre al planificador de LLVM perdiendo ciclos en un bucle
   concreto.

### El ensamblador del kernel fusionado, y lo que midió

`kernels/q4k_avx2_win64.s` y `kernels/q4k_avx2_sysv.s` son el bucle vectorial
del fusionado de Q4_K, partiendo del que genera el compilador y limpiado a
mano: las constantes armadas con inmediatos en vez de leerse de una sección de
datos —que se declara distinto en COFF, ELF y Mach-O—, etiquetas numéricas
locales para no chocar con las que genera rustc dentro de `global_asm!`, y el
de System V sin `.type` y con el símbolo con y sin guion bajo, así sirve a ELF
y Mach-O a la vez. Solo `ymm0`–`ymm5`, sin prólogo. Un solo índice que avanza
de a 8 hace de tres punteros con las escalas del direccionamiento: `×4` son 32
bytes de `qs`, `×8` son 64 de `xq`, `×1` son dos `f32` de `esc`.

**Es correcto**: los tres tests pasan, contra la referencia escalar, contra los
intrínsecos y con filas de uno y de diecisiete bloques. Y mide así, en el
mismo proceso, dos pasadas, con las escalas y la reducción calculadas con el
**mismo código** en los dos caminos para que lo único distinto sea el bucle:

| camino | tiempo |
|---|---:|
| escalar | 690 ns |
| Zig | 296–301 ns |
| **ensamblador** | **107–110 ns** |
| intrínsecos | 92–93 ns |

6,4x sobre el escalar y 2,8x sobre Zig; 1,16x detrás de los intrínsecos. Y la
causa está medida, no supuesta: de las 82 instrucciones que ejecuta por
bloque, **14 son de armar y desarmar la llamada** —leer `acc`, reconstruir las
dos constantes, guardar `acc`, `vzeroupper`, volver—, o sea el 17%. Los
intrínsecos hacen eso una vez por fila; este kernel, una vez por bloque, ocho
por fila del 3B. **No es el bucle, es el contrato**: una llamada por bloque.

Para cerrar esa distancia el ensamblador tendría que recorrer la fila entera
en una llamada, con el acumulador y las constantes en registros de punta a
punta. Eso pide cambiar el contrato: el paso entre bloques —144 bytes, con
`qs` a 16 de cada comienzo— y las escalas de todos los bloques de la fila.

**El contrato por fila ya está del lado de Rust**: `cosxamix_q4k_fila`, con los
mismos cinco argumentos en las mismas posiciones —así la entrada de la ABI no
cambia— pero recorriendo bloques enteros. De los tres punteros, solo `qs` no es
contiguo a lo largo de la fila; `xq` y `esc` sí, y avanzan por par igual que en
el contrato por bloque. Rust calcula las escalas de a 64 bloques, 2 KB de pila,
y llama una vez por tanda: una sola llamada para cualquier fila del 3B.
`build.rs` detecta cada contrato por su **etiqueta** y no por el nombre a
secas, porque el nombre aparece en los comentarios de cabecera y eso daba por
presente una función ausente; puede haber uno, el otro o los dos en el mismo
archivo, y el bench los compara.

### El contrato por fila: el bucle gana, el kernel pierde

`cosxamix_q4k_fila` quedó escrito en los dos `.s` —un índice global para `xq` y
`esc` que no se reinicia entre bloques, un puntero propio para `qs` que salta
144 por bloque—, pasa los tres tests y da bit a bit lo mismo que el contrato por
bloque. Pero de punta a punta salió **más lento**, y hubo que desarmar el
porqué en capas.

**Una: el arreglo puesto en cero.** El envoltorio declaraba
`[0f32; TANDA * 8]`, 2 KB escritos en cada llamada aunque una fila de 8 bloques
usa 256 bytes, más una copia con comprobación de límites. La hipótesis vino del
lado del ensamblador, sin medirla, y era correcta: sin ponerlo en cero, de
139–141 a **120–121 ns**.

**Dos: el bucle aislado.** Midiendo los dos bucles con las escalas calculadas
fuera de lo cronometrado:

| | tiempo |
|---|---:|
| bucle por fila | **61–62 ns** |
| bucle por bloque | 71–73 ns |

El bucle por fila es **14% más rápido**, que es justo lo que se ahorra al no
armar la llamada en cada bloque. El ensamblador hizo exactamente lo que se le
pidió, y su bucle solo cuesta menos que el kernel entero de intrínsecos.

**Tres: lo que lo hunde es el envoltorio.** Por fila calcula todas las escalas
en una pasada aparte, las copia a un buffer y recién después llama. Llamarlo en
tandas chicas no lo arregla, y lo prueba un caso: con tanda 1 hace una llamada
por bloque, igual que el contrato por bloque, y aun así mide 130 ns contra 108.
La diferencia no está en el ensamblador sino en cómo se le entregan las escalas.

**Lo que haría ganar al ensamblador** es dejar de entregárselas: que calcule
las escalas él mismo, intercaladas con el bucle bloque por bloque, en una sola
pasada sin buffer y sin llamada por bloque. Ahí además puede usar `vcvtph2ps`,
que convierte los `f16` de `d` y `dmin` con una instrucción, donde el Rust de
hoy los convierte por software.

### El contrato completo: el primer ensamblador en el camino caliente

`cosxamix_q4k_completo` calcula todo en una sola pasada: `d` y `dmin` con
`vcvtph2ps`, las escalas con el desempaquetado sin ramas, el bucle con los 4
pares desenrollados, y el desplazamiento sobre `acc[8..16]`. En Windows no toca
ningún registro no volátil —así no necesita directivas de desenrollado— y
guarda las 8 escalas del bloque en el espacio de sombra; en System V, en la zona
roja. Pasa los tres tests, que lo recorren junto a los otros dos contratos.

Contra los intrínsecos de entonces ganaba **1,28x a 1,32x**. Pero no se le
atribuyó esa ganancia sin antes separarla, y fue lo correcto:

| | |
|---|---:|
| intrínsecos, `f16` por software | 96–99 ns |
| **intrínsecos con `vcvtph2ps`** | **78–79 ns** |
| ensamblador completo | 74–77 ns |

**La mayor parte era la instrucción.** Dándosela a los intrínsecos, sin tocar
nada más, pasaron de ~97 a ~79 ns: 1,24x. El Rust convertía los `f16` de cada
bloque por software desde siempre y nadie lo había notado, hasta que el
ensamblador usó la instrucción y ganó. Se pasó a `escalas_q4k`, y F16C entró a
la detección del camino AVX2 —todo procesador con AVX2 la tiene, pero una
máquina virtual puede esconder una extensión y dejar la otra—.

Con la misma instrucción de los dos lados, en tres pasadas:

| | 1 | 2 | 3 |
|---|---:|---:|---:|
| intrínsecos | 79,9 | 78,4 | 78,1 |
| **ensamblador completo** | **73,8** | **75,6** | **75,4** |
| ventaja | 1,08x | 1,04x | 1,04x |

Chica, pero en las tres pasadas en la misma dirección y con los intervalos sin
cruzarse. Por la regla 3, **el ensamblador entra primero en el despachador**
cuando `asm_q4k` está encendida: el primer ensamblador del proyecto en el camino
caliente, y entró midiendo, como cualquier otro kernel.

**De punta a punta.** En la matmul del 3B sobre Q4_K, el fusionado con una fila
—el caso del decode— queda **parejo con candle**, entre 0,81x y 1,09x en el mismo
proceso, donde antes perdía entre 0,55x y 0,85x: eso es `vcvtph2ps` llegando al
motor. En el 0,5B, generar con y sin el ensamblador da lo mismo, 28 tok/s, porque
ahí casi ningún tensor pasa por este kernel: el ancho, 896, no es múltiplo de
256, y solo `ffn_down` lo usa.

**Una lección de medición.** La primera comparación de punta a punta daba el
motor con ensamblador un 30% más lento. Era ruido, y con causa: con `cargo run`,
cambiar de features dispara una recompilación justo antes de medir, y la corrida
sale con el procesador caliente. Con los dos binarios compilados de antemano y
alternados, ronda por ronda, salen parejos. El motor completo se mide así.

**Una optimización que se probó antes de pedirla, y no servía.** El
ensamblador acumula el desplazamiento en memoria, `acc[8..16]`, con una lectura
y una escritura por bloque, porque no le queda un `ymm` libre sin tocar `xmm6`.
Tenerlo en un registro pediría salvar `xmm6`, y en Windows eso obliga a declarar
el prólogo con `.seh_savexmm` para el desenrollado. Antes de pedir ese cambio se
probó lo inverso en los intrínsecos, que ya lo tienen en registro: una variante
que lo lee y lo escribe en memoria en cada bloque, con accesos volátiles para que
LLVM no lo devolviera a un registro —verificado en el ensamblador generado, 11
movimientos con la pila contra 2—.

| | 1 | 2 | 3 |
|---|---:|---:|---:|
| en registro | 77,3 | 81,0 | 76,0 |
| en memoria | 78,7 | 78,7 | 77,5 |

La diferencia cambia de signo entre pasadas y no pasa del 3%. **El procesador
esconde la ida y vuelta**, porque la cadena del desplazamiento no depende de la
del acumulador principal. Así que la forma del ensamblador era la correcta: no
salvar `xmm6` le evita las directivas de desenrollado a cambio de nada que se
pueda medir. Es la segunda vez que probar en Rust antes de pedir un cambio en el
ensamblador evitó trabajo inútil; la primera fueron los acumuladores múltiples.

**Lo que no se ejecutó todavía**: el de System V. Ensambla para ELF y Mach-O,
pero se desarrolla en Windows. CI lo ejecuta ahora en `ubuntu-latest` con
`asm_q4k` en la matriz; el de Mach-O x86-64 sigue solo ensamblado, porque
`macos-latest` es ARM.

### ARM: donde el ensamblador no es una opción sino el único camino

En x86 el ensamblador le gana a los intrínsecos por un 4-8%, porque los dos
usan las mismas instrucciones. En ARM64 la pregunta es otra, y se comprobó
antes de escribir nada:

- **Rust estable no expone `sdot`.** `vdotq_s32` da E0658, detrás de
  `stdarch_neon_dotprod`. Lo que sí es estable es
  `is_aarch64_feature_detected!("dotprod")`: se puede preguntar si está, pero
  no usarla;
- **Zig no la genera.** `cosxamix_dot_q4k_i8_f32` compilado con
  `-mcpu=cortex_a76`, que la tiene, sale con 26 `smull`/`smlal` y ningún
  `sdot`: LLVM no reconoce el patrón de ensanchar y multiplicar.

`sdot` hace 16 productos de `i8` por instrucción, cuatro por carril de 32 bits,
que es la forma exacta del producto de Q4_K. Hoy el camino vectorizado de ARM es
el de Zig, que ensancha a `i32`. Así que el kernel NEON es la primera vez que un
lenguaje del proyecto entra **por habilitar algo que los otros no pueden**, que
es la segunda mitad de la regla 3.

El andamio está puesto con el mismo contrato `completo`, en AAPCS64: un solo
`kernels/q4k_neon.s` para Linux, Android y macOS, con `.arch_extension dotprod`
para que el ensamblador acepte la instrucción, sin tocar `v8`–`v15` ni `x18`.
`build.rs` lo detecta por la etiqueta, como a los de x86, y si falta avisa sin
romper nada.

**Lo que esta máquina no puede hacer es ejecutarlo**: es x86-64, sin WSL ni
QEMU. Se verificó lo que sí se puede —clippy para `aarch64-unknown-linux-gnu`
con el módulo, sus tests y el bench, con y sin Zig— y la ejecución queda en dos
lugares: el job `arm` de CI, en un runner ARM64 nativo con `dotprod`, que
prueba que **calcula bien**; y un teléfono con Termux, que es la plataforma
objetivo y la única medición que decide si **entra al despachador**.

### Las escalas sin ramas, y una regresión de 2x que salió de escribirlas mal

Las 8 escalas y los 8 mínimos de 6 bits se rearman ahora con máscaras sobre
tres palabras de 32 bits, sin ramas —la técnica de llama.cpp para estos mismos
bloques—, en lugar de 8 llamadas a `escala_y_minimo` con su `if j < 4`. Un test
lo compara **bit a bit** contra la versión legible sobre 5.000 bloques al azar.
Aislado calcula las escalas un 23% más rápido; en los tres kernels **no se
nota**, porque ese trabajo ya se superponía con el vectorial.

Pero la primera versión **duplicó** el tiempo del kernel de intrínsecos, de 90 a
178 ns, con un escalar de control que no se movió. El ensamblador generado
mostró por qué: leía los 12 bytes con `bloque[4 + i]` uno por uno, y las doce
comprobaciones de límites con sus caminos de pánico agrandaron la función lo
suficiente para que LLVM **dejara de ponerla en línea**. Con una llamada por
bloque y el resultado devuelto por memoria se perdió la superposición. Leyendo
los 12 bytes como un solo arreglo de tamaño fijo —una comprobación— vuelve a
quedar en línea y a 92 ns. La técnica estaba bien; la hundió cómo estaba
escrita, que es el mismo tipo de error que el de §15.

### Una hipótesis sobre el bucle que no se sostuvo

Antes de cambiar el contrato se probó otra explicación de la lentitud. En cada
par, los dos `vfmadd213ps` encadenan el acumulador: cada uno espera el
resultado del anterior, unos 4 ciclos, así que hay un piso de 8 ciclos por par.
Con varios acumuladores independientes las cadenas se solapan.

Se probó en los intrínsecos, donde se puede tocar sin costo, antes de pedir
tocarlo en el ensamblador:

| | pasada 1 | pasada 2 |
|---|---:|---:|
| 1 acumulador | 94,1 ns | 104,8 ns |
| 2 acumuladores | 90,5 ns | 104,5 ns |
| 4 acumuladores | 92,1 ns | 95,8 ns |

En cada pasada gana uno distinto, y las diferencias quedan dentro del ruido de
la máquina. **La cadena no es el cuello**: cada par tiene suficiente trabajo
independiente —cargas, `maddubs`, `madd`, conversiones— para que la CPU cubra
la espera del FMA. Se borró por la regla 3, y de haberse pedido en el
ensamblador sin probarlo, habría sido trabajo para nada.

Por la regla 3 el despachador sigue eligiendo los intrínsecos, igual que con
`dot_avx2_*.s`. La regla decide qué va primero en el camino caliente, no qué
lenguajes tiene el proyecto: el ensamblador queda compilado con
`asm_q4k`, con sus tests y en el bench.

Para el armado del lado de Rust hubo que corregir dos cosas del andamio. El
puente calculaba las escalas de a una, que es la forma lenta reemplazada por
el 1,90x, y medido así el ensamblador habría parecido peor por culpa del
envoltorio; ahora las calcula `x86::escalas_q4k`, compartida con los
intrínsecos. Y el test armaba los encabezados de los bloques con bytes al
azar, que con 17 bloques dieron un `f16` infinito: el kernel y la referencia
daban NaN los dos, y como NaN no es igual a NaN el test fallaba aunque
coincidieran.

#### Un detalle chico a favor del escrito a mano

LLVM usó `ymm6` y `ymm7` en `dot_avx2` y pagó por eso un prólogo y un epílogo
en Windows. El `.s` escrito a mano se limita a `ymm0`-`ymm5`, que son volátiles,
y no necesita ninguno de los dos. Es poco, pero es una decisión que el
compilador no tomó y un humano sí.

### Fortran

El argumento es real y no es nostalgia: **BLAS y LAPACK son Fortran**, y no por
inercia. Sus arreglos no admiten aliasing por defecto, y eso le deja al
compilador vectorizar sin las comprobaciones que un `*mut f32` de C obliga a
hacer. `gfortran` y `flang` generan código numérico excelente.

> **Actualización, 0.12.0: entró.** Con el gfortran 16.1 de 64 bits de MSYS2
> (`C:\msys64\ucrt64`), `kernels/sgemm_micro.f90` es el microkernel de la GEMM
> en f32: empata con los intrínsecos de Rust en x86-64, igual bit a bit, y en
> ARM64 va por defecto ([§37](#37-qwen3-y-el-primer-kernel-en-fortran)). Lo
> que sigue es como estaba antes, que es lo que explica por qué tardó.

**Se intentó medirlo y está bloqueado por el toolchain, no por el argumento.**
El `gfortran` de esta máquina es MinGW de 32 bits —`-dumpmachine` dice
`mingw32` y el objeto que produce es COFF i386— mientras que Rust compila para
`x86_64-pc-windows-msvc`. Los objetos no enlazan, así que no hay comparación
posible acá.

Lo desbloquea un gfortran de 64 bits —el de MSYS2 `mingw-w64`— o `flang`.
Hasta entonces el argumento queda sin comprobar, que no es lo mismo que
descartado.

Y después queda la plataforma: haría falta un compilador de Fortran en cada
objetivo, y para `aarch64-linux-android` eso es exactamente el requisito que el
proyecto se quitó de encima al elegir candle sobre llama.cpp.

### Ada y SPARK

Lo que aporta no es velocidad: GNAT usa el mismo backend que los demás. Es
**verificación**. SPARK puede demostrar la ausencia de desbordamientos y de
accesos fuera de rango en un kernel, no comprobarla con tests.

Eso vale justo donde este proyecto es más frágil: los kernels corren con
`-OReleaseFast` y sin comprobaciones de desbordamiento, y lo único que hoy los
protege son los tests contra la referencia. Un kernel probado formalmente sería
más fuerte que uno probado con casos.

**No hay compilador instalado en esta máquina** —ni `gnat` ni `gnatmake`—, así
que tampoco se pudo probar. Es lo primero que haría falta para pasar de la idea
al dato.

> **Actualización, 0.12.0: entró, y por la verificación, como decía arriba.**
> Con Alire (GNAT y GNATprove 16.1), `ada/src/gguf_bounds` decide los límites
> de cada tensor de un GGUF, con 110 obligaciones demostradas: sin desbordes, y
> la regla exacta ([§41](#41-adaspark-los-límites-de-cada-tensor-demostrados)).
> No es un kernel de cómputo sino la validación de lo que viene del archivo,
> que es donde un error no da un número peor sino una lectura fuera de lugar.

### La regla sigue siendo la misma

Ninguno entra por ser mejor en abstracto. Entra el que **le gane a la
referencia midiendo**, o el que habilite una plataforma donde no había
aceleración — que es por lo que está Zig, que en x86-64 pierde un 3-8%.

---

## 6. Embeddings: 938 → 506 MB

La guía de teoría atribuía el exceso de RAM a que la carga convencional
"duplica el consumo". Medido, la causa era otra:

| | |
|---|---:|
| archivo en disco | 468,6 MB |
| tensores cuantizados | 463,0 MB |
| **tabla de embeddings pasada a f32** | **519,3 MB** |
| medido en el proceso | 938,1 MB |

`from_gguf` hacía `dequantize()` sobre la tabla entera, que pesa **más que el
modelo completo**. Un forward solo necesita las filas de los tokens que entran:
3,5 KB por token. Ahora queda cuantizada y se descuantizan solo esas filas.

**`mmap` habría ahorrado mucho menos.** La relación RAM/disco pasó de x2,0 a
**x1,03**.

### Un bug de candle encontrado acá

La primera versión generaba basura. Aislando: de siete filas pedidas, seis
salían exactas y solo fallaba **la primera del recorte** — el mismo índice 0
estaba bien si no iba primero.

```rust
fn as_t_slice<T>(data: Cow<'_, [u8]>) -> &[T] {   // toma el Cow POR VALOR
    let ptr = data.as_ptr();
    unsafe { std::slice::from_raw_parts(ptr as *const T, ...) }
}                                                  // y aquí libera el Vec
```

Con `Cow::Owned` el `Vec` lo posee la variable local y se libera al salir; el
slice queda colgando y el `.to_vec()` de quien llama lee memoria liberada. Casi
toda sigue intacta —por eso seis de siete salían bien— menos los primeros
bytes, que el asignador pisa con su lista de libres.

Upstream no lo nota porque siempre pasa `Cow::Borrowed`. Haciendo lo mismo, la
diferencia contra descuantizar la tabla entera es **exactamente cero**.

---

## 7. Caché de atención por sesión

De fábrica hay **uno solo**, dentro del modelo. Con conversaciones intercaladas
—lo normal en WhatsApp— cada una invalidaba la de la otra:

| dos conversaciones, mismas 6 peticiones | tiempo | reaprovechados |
|---|---:|---:|
| secuencial | 5541 ms | 244 |
| intercalado | 9770 ms | **0** |

Las dos salidas obvias se midieron y se descartaron. **Un modelo por sesión**:
931 MB cada instancia, diez chats serían 9,1 GB. **La API del crate**:
`ModelWeights` no es `Clone` y su `kv_cache` es privado.

Así que `quantized_qwen2.rs` pasó al repositorio con tres métodos agregados
—`tomar_cache`, `poner_cache`, `limpiar_cache`—. Resultado: **intercalado y
secuencial empatan**, 244 tokens reaprovechados en los dos órdenes.

### Reutilizar el prefijo común, no "solo si extiende"

La primera versión exigía que el prompt nuevo empezara con *todo* lo cacheado.
Funciona en una conversación que crece, pero **no en el caso real de WinsiBot**,
que manda `system + pregunta` sin historial: el turno 2 comparte el system y
después diverge.

Medido contra el bot de verdad: **`cacheados=0` siempre**. El caché no servía.

Con prefijo común más largo y `truncar_cache`, pasa a **131** — el system
entero, con perfiles y catálogo de comandos, que antes se reprocesaba en cada
mensaje.

### Por qué el texto cambia y no es un bug

Con el caché puesto el mismo prompt da otro texto. Costó dos pruebas
demostrar que no está roto.

**La primera** fijó el prompt en 69 tokens y comparó tres caminos:

| | caché | prefill | salida |
|---|---|---|---|
| A | no | en bloque | *…controlar chats y mucho más* |
| B | no | de a un token | *…controlar tu conversación y mucho más* |
| C | **sí** | de a un token | *…y mucho más* |

**A y B difieren y ninguno usa caché.** Lo único que cambia es la forma de la
matriz: `gemm` acumula en otro orden según el bloque.

**La segunda** comparó los logits con un prompt real — con ids inventados la
distribución queda plana y el argmax lo decide el ruido:

```
rango de los logits  33,42
diferencia maxima     0,68   (2,0% del rango)
token mas probable   68012 sin cache | 68012 con cache  ->  IGUAL
```

---

## 8. Qwen2.5-3B

Tres tamaños, mismo cuantizado, 15 preguntas de respuesta verificable
—aritmética encadenada, seguir formato, conocimiento, trampas, negaciones— y
velocidad como mediana de 3 repeticiones:

| | 0,5B | 1,5B | 3B |
|---|---:|---:|---:|
| residente | 504 MB | 1108 MB | 2051 MB |
| decode | ~32 tok/s | 19,3 | 10,0 |
| respuesta de 40 tokens | ~2,1 s | ~2,9 s | ~5,6 s |
| aciertos | 7/15 | 8/15 | **10/15** |

**El 1,5B no es el punto dulce**, contra lo que se había recomendado: cuesta
1,7x de velocidad y gana una pregunta de quince, que es ruido. El salto está en
el 3B, que acierta el kilo de plomo contra el de plumas, los 206 huesos y
Canberra, y contesta "pingüino" donde el 0,5B dice "girafas" y el 1,5B
"urálico".

La primera versión de esta prueba tenía **6 preguntas triviales** y comparaba
por palabra clave; daba 5/6 para los dos y no distinguía nada. Una prueba sin
resolución es peor que ninguna, porque parece que decide.

---

## 9. Q3_K_M, y por qué no IQ3

**candle no soporta los formatos IQ.** Su enumeración llega a los k-quants
clásicos; IQ3_M e IQ2_XXS son de llama.cpp.

Q3K es lo más parecido disponible. Mismo 3B, mismas 15 preguntas:

| | disco | residente | decode | aciertos |
|---|---:|---:|---:|---:|
| Q2_K | 1313 MB | — | 13,7 tok/s | **6/15** |
| **Q3_K_M** | **1644 MB** | **1687 MB** | **11,9** | **10/15** |
| Q4_K_M | 2007 MB | 2051 MB | 10,8 | 10/15 |

Q3 acierta lo mismo que Q4 con 363 MB menos y 10% más rápido.

**Q2 se rompe**, y vale ver cómo: dice *"canossa"* por Canberra, *1972* por
1969, *"20 mandile"* donde va un número, y mete acentos franceses en medio del
español. No falla con un error — responde cosas que casi parecen bien.

---

## 10. Decodificación especulativa: implementada y borrada

La idea: el 0,5B propone K tokens y el 3B los verifica en una pasada, leyendo
sus pesos una vez en vez de K. Promete 2-3x.

Se implementó entera —borrador, verificación, recorte de caché— y salió
**1,91x más lenta** (46.045 ms contra 24.128). Se borró por la regla 3.

### Por qué no puede funcionar acá

La técnica supone que procesar K posiciones cuesta casi lo mismo que una.
Medido sobre el 3B:

| posiciones | ms | vs 1 |
|---:|---:|---:|
| 1 | 112 | 1,00x |
| 2 | 202 | 1,80x |
| 5 | 420 | 3,74x |
| 8 | 663 | 5,91x |

**Escala casi lineal.** La primera sospecha fue la capa de salida —151.936
tokens de vocabulario— pero resultó ser el **15%** del modelo, y el 15% no
explica 3,74x.

> **Revisado dos veces en la 0.3.0.** La primera revision concluyo que el motor
> esta limitado por memoria y que la culpa era del orden de los bucles de
> candle. El experimento la desmintio. Queda lo que la evidencia sostiene, y
> queda escrito el error porque costo medio dia.

Hay **dos regimenes distintos**, y confundirlos fue el error:

**Con una sola fila —el decode, que es el caso dominante— manda la memoria.**
Medido matriz por matriz a 6 hilos, el escalado depende de si la matriz entra
en los 12 MB de L3:

| matriz | pesos | 6 hilos |
|---|---:|---:|
| attn q · 2048→2048 | ~1,8 MB | **7,03x** |
| FFN gate · 2048→11008 | ~9,6 MB | 2,82x |
| FFN down · 11008→2048 | ~9,6 MB | 1,76x |
| salida · 2048→151936 | ~133 MB | 2,25x |

Eso explica el escalado de hilos del forward completo: ponderando cada matriz
por su participacion da **2,47x** contra los **2,60x** medidos.

**Con mas de una fila manda el calculo**, y es lo que hace cierta la conclusion
original. El bucle de filas de candle es el externo y relee la matriz entera
por fila, lo que parecia la causa:

```rust
for row_idx in 0..m {                    // en serie
    dst_row.into_par_iter().for_each(|col_idx, dst| { ... })
```

Se escribio el kernel con los bucles al reves —columnas afuera, filas adentro,
reusando la columna ya leida— y **no gano nada**: entre 0,91x y 1,17x segun la
corrida, dentro del ruido.

El motivo es que intercambiar los bucles ahorra releer **bytes**, pero
`vec_dot` rehace el desempaquetado del k-quant por cada par (fila, columna) de
todas formas. Para comprobarlo se escribió una segunda variante que descuantiza
cada columna una sola vez y después hace `m` productos punto en f32 — o sea que
elimina ese trabajo repetido por completo. Salió entre 5 y 25 veces más lenta:

| filas | candle | bucles al revés | descuantizar una vez |
|---:|---:|---:|---:|
| 1 | 0,292 ms | 1,05x | **0,04x** |
| 8 | 1,743 ms | 1,10x | 0,20x |

> **Corregido en la 0.3.0, y el error era mío.** Esa segunda variante reservaba
> el buffer de la columna **dentro** del bucle de columnas: once mil
> asignaciones por multiplicación. No medía el coste de descuantizar, medía el
> del asignador.
>
> Rehecha con un buffer por tramo, sobre los pesos reales del `ffn_gate` del
> 3B, **sí amortiza**:
>
> | filas | candle por fila | nuestra por fila |
> |---:|---:|---:|
> | 1 | 0,637 ms | 6,728 ms |
> | 2 | 0,636 | 3,010 |
> | 5 | 0,762 | 1,319 |
> | 8 | 0,773 | **1,072** |
>
> El coste por fila cae **6,3 veces** mientras el de candle se queda plano. La
> conclusión que se sostiene no es "separar el desempaquetado es inviable",
> sino otra: **separarlo amortiza, y lo que queda caro es el producto en f32**.
> A ocho filas la nuestra ya está cerca del techo aritmético de f32 en esta
> máquina, mientras candle multiplica en enteros sobre pesos de 3 bits.
>
> O sea que el camino no es volver a `vec_dot` por par, ni materializar f32:
> es **desempaquetar a registros una vez y hacer los `m` productos en enteros
> mientras el bloque sigue ahí**. Está en el [ROADMAP](ROADMAP.md) §9.

Los dos kernels se borraron por la regla 3.

**Conclusion que queda:** procesar K posiciones cuesta ~K de verdad, y la causa
es el trabajo aritmetico de descuantizar, que ningun orden de bucles evita. La
especulativa no puede ganar aca, y no por el hardware ni por un detalle de
candle: por lo que cuesta un k-quant.

**Vuelve a tener sentido** con un formato de pesos cuyo desempaquetado sea
barato o inexistente, o si el modelo pasara a f16 — ahi los pesos se leen una
vez y el lote si amortiza.

### Una advertencia sobre estas mediciones

Los milisegundos absolutos de esta seccion **no son estables entre corridas
distintas**. El FFN gate pesa 9,7 MB contra 12 MB de L3, asi que su tiempo
depende de que mas haya residente: la misma multiplicacion dio 1,10 ms en un
proceso con 150 MB de tensores cargados y 0,24 ms en uno con un solo tensor.
Verificado que no eran ni los pesos reales contra sinteticos ni la entrada en
cero contra datos: los dos pares dan lo mismo.

Lo comparable son **las relaciones dentro de una misma corrida**, no las cifras
entre secciones.

A eso se suma que el 0,5B coincide con el 3B en el **28-50%** de los tokens.

**Vuelve a tener sentido** si el motor se acerca al techo de memoria, o con un
borrador que coincida mucho más.

### Lo que quedó

Dos piezas que hicieron falta para intentarlo y que valen solas:

* **La máscara causal contempla el caché.** La original era cuadrada y solo
  valía con el caché vacío. Arreglada, el delta entra por lotes: el banco de
  intercalado pasó de 5422 a **4772 ms**.
* **`truncar_cache`**, que candle no expone — y sin la cual el caché por prefijo
  común del punto 7 no habría sido posible.

La regla 3 borra lo que no rinde, no lo que se aprendió haciéndolo.

---

## 11. El kernel fusionado propio: se escribió, y había que escribirlo

Se propuso escribir un `fused_dequant_gemv` para Q3_K, partiendo de que la ruta
convencional descuantiza a f32 y después multiplica.

**candle no hace eso.** Tiene `vec_dot_q3k_q8k` en `avx.rs`: un kernel
fusionado en intrínsecos AVX2 escritos a mano, derivado del de llama.cpp, que
desempaqueta los bloques directo a registros y acumula con FMA.

Competir contra eso tiene muy poca chance. Por la regla 3 se borraría igual,
solo que después de días de trabajo.

### Revertido, y por una medición

Eso era un pronóstico, no un número, y el número dice otra cosa. Se escribió:
`kernels::dot_q4k_i8`, con referencia escalar y versión AVX2, y
`ops::matmul_i8_fusionado`.

Sobre el `ffn_gate` del 3B en Q4_K, 2048 → 11008, todo en el mismo proceso:

| filas | candle | i8 directo | **fusionado** | fusionado vs candle |
|---:|---:|---:|---:|---:|
| 1 | 0,912 ms | 1,426 | **1,079** | 0,85x |
| 2 | 1,574 | 1,500 | **1,224** | **1,29x** |
| 5 | 4,037 | 2,734 | **2,179** | **1,85x** |
| 8 | 6,279 | 3,937 | **3,252** | **1,93x** |

En tres pasadas, el fusionado le gana al camino con buffer entre **1,16x y
1,44x** en todas las filas, y contra candle va de 0,82-0,92x con una fila a
1,93-2,39x con ocho. El caso de una fila, que estaba en 0,55x, queda en 0,85x:
candle sigue adelante pero por un 15%, no por el 80%.

Exactitud sin cambios: 0,26% de diferencia contra candle, a nuestro favor.

**Lo que el pronóstico no vio.** Dos cosas, y ninguna es "esforzarse más":

- **Q4_K no necesita el rodeo del signo.** Sus nibbles son enteros **sin
  signo**, 0 a 15, y la entrada cuantizada es con signo: eso es literalmente
  la firma de `vpmaddubsw`, `u8 × i8 → i16`. El kernel de `dot_i8_escalado` usa
  `vpsignb` para fabricar esa combinación a partir de dos operandos con signo,
  y acá no hay nada que fabricar. Se va también su único caso límite, el del
  −128 en los dos lados a la vez. Y no puede saturar: 15 × 127 = 1905, dos de
  esos son 3810, contra 32.767 que entran en un `i16` — 8,6 veces de margen.
- **Una fila en Q4_K son 1152 bytes.** Cabe de sobra en L1, así que las `m`
  filas de salida la reusan desde ahí. El camino con buffer tocaba `k` bytes
  de `i8` más sus escalas por cada columna.

Lo que el pronóstico **sí** acertó: competir con candle a una fila es duro, y
ahí sigue adelante. Pero perder por un 15% mientras se gana 1,9x en lote no es
lo mismo que no haberlo escrito.

### Q3_K también, y con el rodeo que le corresponde

Q3_K es el formato dominante del modelo por defecto, así que era el siguiente.
Sus valores van de **−4 a 3**, con signo, y `vpmaddubsw` quiere un operando sin
signo. El rodeo es sumarles 4 —con lo que quedan en 0 a 7— y descontarlo
después:

```text
    Σ x·q  =  Σ x·(q + 4)  −  4·Σx
```

y `Σx` por sub-bloque es exactamente `xs`, que el multiplicador ya calcula una
vez por fila. La corrección sale gratis. Su sub-bloque es de 16, que se
resuelve con el reparto de carriles ya usado en §15.

### Y acá apareció lo que el fusionado no puede: el lote

| filas | Q4_K con buffer | Q4_K fusionado | Q4_K `f32` | Q3_K con buffer | Q3_K fusionado |
|---:|---:|---:|---:|---:|---:|
| 1 | 1,412 | **1,123** | 1,316 | 1,347 | **1,147** |
| 2 | 1,712 | **1,350** | 1,774 | **1,547** | 1,742 |
| 4 | 2,381 | **1,998** | 2,052 | **1,915** | 3,028 |
| 8 | 4,125 | 3,189 | **2,929** | **2,955** | 5,776 |
| 16 | 7,409 | 6,507 | **4,757** | **4,646** | 10,926 |
| 32 | 13,905 | 12,558 | **9,611** | **9,052** | 22,941 |

**El fusionado desempaqueta una vez por fila de salida; el camino con buffer,
una vez por columna.** Con una fila no hay nada que amortizar y el fusionado
gana; al crecer el lote paga `m` desempaquetados contra uno. Q3_K cruza antes
que Q4_K porque su desempaquetado cuesta mucho más —máscara de bits y
rearmado de 16 escalas de 6 bits por bloque, contra enmascarar nibbles—, y con
32 filas llega a ser **2,5x peor**.

Y aparece un tercero que no estaba en el plan: **con lote grande en Q4_K gana
el camino de `f32`**, porque la multiplicación deja de estar limitada por el
desempaquetado y los productos en `f32` tienen FMA de 8 carriles sin
recuantizar nada.

O sea que ninguno de los tres gana siempre. El punto del ROADMAP que decía
"hoy hay que elegir a mano, debería elegirlo el motor" queda cerrado con
`ops::matmul_auto`, que despacha por formato y por número de filas. Los
umbrales son **un valor por defecto medido en un tensor y esta máquina**, no
una ley; en otro hardware el cruce se mueve y la forma de saberlo es correr
`measure_own_matmul`.

### Leer el ensamblador que genera el compilador dio 1,90x

Esto llegó por el camino menos esperado. La pregunta era si los `.s` del
proyecto se estaban quedando atrás; la respuesta resultó ser que sí, pero lo
útil no fue escribir ensamblador sino **leerlo**.

Volcando lo que LLVM genera para `dot_q4k_i8_avx2`:

```
40 vmulss    16 vcvtsi2ss    8 vsubss        <- escalar
 8 vpmaddubsw  8 vpmaddwd  8 vfmadd213ps     <- vectorial
```

**Más instrucciones escalares que vectoriales** en el bucle caliente. Son las
escalas: ocho sub-bloques por bloque, cada uno con dos conversiones de entero
a flotante y cinco multiplicaciones, todo de a uno. Eso no se ve leyendo el
código, que parece razonable; se ve leyendo la salida del compilador.

Un intento previo las había **adelantado** fuera del bucle vectorial y no
cambió nada —188,9 ns contra 186,2, dentro del ruido—, y ahí se cerró mal la
pregunta: adelantarlas las mueve, no las quita. Lo que faltaba era
**calcularlas las ocho juntas**, y se puede porque `xe[bl*8 + j]` con `j` de 0
a 7 es contiguo, igual que `xs`:

| | tiempo |
|---|---:|
| escalar | 698 ns |
| AVX2, escalas de a una | 175,3 ns |
| **AVX2, escalas de a ocho** | **92,2 ns** |

**1,90x**, y sin tocar una sola instrucción del producto punto. `cvtepu8_epi32`
más `cvtepi32_ps` convierten ocho bytes en dos instrucciones donde había
dieciséis.

A Q3_K le tocó lo mismo y algo peor que arreglar: además de calcular las
escalas de a dos, armaba el vector de ocho con `_mm256_setr_ps` de valores
sueltos, que son ocho inserciones por grupo y ocho grupos por bloque. Ahora
sale de **una carga y una permutación** —`permutevar8x32_ps` con el patrón
`[0 0 0 0 1 1 1 1]`, que reparte dos escalas en las dos mitades de los
carriles, que es exactamente la forma que el reparto de AVX2 pide—. Queda en
156 ns contra 2.297 del escalar.

### Lo que eso le hizo a la tabla de despacho

La rehizo entera, y conviene decirlo porque es el riesgo de escribir umbrales
medidos:

| filas | Q4_K antes | Q4_K ahora | Q3_K antes | Q3_K ahora |
|---:|---|---|---|---|
| 1 a 2 | fusionado | **fusionado** | fusionado (solo 1) | **fusionado** |
| 4 | reñido | **fusionado** | con buffer | **fusionado** |
| 8 y más | `f32` | **fusionado** | con buffer | con buffer |

En Q4_K el fusionado pasó a ganar en **todo el rango medido**, de 1 a 32
filas, y el camino de `f32` dejó de tener un hueco donde ganara. Q3_K sigue
cruzando en 8 porque su desempaquetado cuesta bastante más.

Los tres umbrales anteriores eran correctos **para el kernel de entonces**.
Un umbral medido hay que volver a medirlo cuando cambia lo que mide.

Y en el forward entero, sobre el 0,5B en Q4_K: prefill **72 ms contra 149 de
candle, 2,07x**, y la generación voraz sale idéntica en los 24 tokens sobre el
modelo cuantizado, donde antes divergía en el 13. Eso último **no es una
mejora de precisión** y no hay que leerlo así: la diferencia de logits sigue
siendo del mismo orden, 1,67% contra 1,88%. Lo que cambió es de qué lado
cayeron los empates cercanos.

### Y en ARM lo hace Zig, porque si no no lo hace nadie

El kernel fusionado se escribió en intrínsecos de AVX2, que **no existen fuera
de x86-64**. En ARM y en Termux —objetivo declarado del proyecto— el
despachador caía a la referencia escalar: byte a byte, en el bucle más
caliente del motor. Era un agujero abierto por las dos tandas anteriores, y lo
tapa `cosxamix_dot_q4k_i8_f32` en `kernels/dot.zig`.

| camino | tiempo | contra escalar |
|---|---:|---:|
| escalar | 683 ns | 1,00x |
| **Zig** | **303 ns** | **2,25x** |
| AVX2 | 179 ns | 3,81x |

Zig pierde contra AVX2 y eso es esperado: no reproduce el truco de
`vpmaddubsw`, que suma pares de productos de 8 bits dentro de un registro de
16 y es lo que le da a AVX2 sus 32 carriles; Zig ensancha a `i32` y
multiplica, que con NEON de 128 bits son 8. Por eso el despachador sigue
eligiendo AVX2 primero en x86-64.

Pero **en ARM la elección no es Zig contra AVX2, es Zig contra el escalar**, y
ahí son 2,25x. Entra por el segundo brazo de la regla 3.

A cambio de la pérdida de ancho gana en otra cosa: `@Vector` deja que LLVM
elija la instrucción de cada arquitectura, así que en ARMv8.2 con `dotprod`
puede salir `sdot` —el producto punto de cuatro `i8` en un `i32`— y si el
objetivo no lo tiene sale la versión con `smull` y sigue andando. Verificado
que cruza: el objeto de `aarch64-unknown-linux-gnu` contiene el símbolo y
`clippy` para ese target pasa limpio.

Hay un test aparte para el camino de Zig, y hace falta: en x86-64 el
despachador elige AVX2 y nunca lo llamaría, así que sin ese test el único
camino que tiene ARM se quedaría sin probar en la máquina donde se desarrolla.

**Los cinco formatos que faltan** caen a `matmul_i8_directo`, que los cubre.
Cada uno resta algo distinto —32 en Q6_K, 16 en Q5_0, un mínimo por sub-bloque
en Q2_K y Q5_K— así que cada uno pide su propio rodeo, y cada uno tiene que
justificarse midiendo. Visto el cruce de arriba, varios puede que no lleguen a
justificarse nunca.

### Un detalle con consecuencias

```rust
#[cfg(target_feature = "avx2")]   // COMPILACIÓN, no ejecución
return super::avx::vec_dot_q3k_q8k(n, xs, ys);
```

Es un `cfg`, no detección en tiempo de ejecución. Si el target no declara AVX2,
el kernel vectorizado **no se compila** y cae al escalar, aunque la CPU lo
soporte, y sin avisar.

Eso explica el 4x del `target-cpu=x86-64-v3` de `.cargo/config.toml`:

```
genérico     4428 ms por respuesta    1,8 tok/s
x86-64-v3    1094 ms                  6,1 tok/s
native       1066 ms                  6,3 tok/s
```

Se eligió `x86-64-v3` y no `native` porque `native` ata el binario a la CPU que
compiló. El coste: no arranca en un x86 anterior a 2015.

---

## 12. Redes de tensores (MPS / Tensor-Train): aplazado

> Medido sobre un daiss entrenado en §32: en las tablas de vocabulario, Q2_K
> gana a Tensor-Train por dos órdenes de magnitud.

Es álgebra lineal clásica, real y aplicable — descomponer matrices grandes en
cadenas de rango bajo reduce parámetros de verdad.

Pero **reduce bytes que leer de la RAM**, y el motor está limitado por cálculo.
Es la misma trampa que mató a la especulativa: una optimización del lado de la
memoria sobre un motor que no está limitado por memoria.

No se descarta, se ordena: primero cerrar la brecha de cómputo.

**La excepción que sí valdría**: comprimir específicamente la **matriz de
salida**. En el 3B son 243 MB —el 15%— y se multiplica entera en cada token
para producir logits sobre 151.936 palabras, de las cuales se usa una. Ahí una
descomposición de rango bajo atacaría bytes leídos *y* aritmética a la vez.

Cuánto pesa el vocabulario, medido:

| | embeddings | salida | juntos |
|---|---:|---:|---:|
| 0,5B | 19,3% | 29,8% | **49,1%** |
| 3B | 7,8% | 14,9% | **22,6%** |

### Medido, y no se aplazó por lo que yo creía

El aplazamiento de arriba era un argumento, no un número, así que se midió.
`examples/measure_rank.rs` estima la fracción de energía de Frobenius que
captura la mejor aproximación de rango `k`, con un buscador de rango
aleatorizado e iteraciones de potencia —el método de Halko, Martinsson y
Tropp—, que da una cota **por debajo**: si dice que hay estructura, la hay.

La comparación es controlada: el mismo tensor y la misma forma en un modelo
entrenado (Qwen2.5-0.5B) y en uno recién inicializado (daiss-0.5b).

`output.weight`, 151.936 × 896, rango máximo 896:

| k | k/máx | Qwen entrenado | daiss aleatorio | ventaja |
|---:|---:|---:|---:|---:|
| 8 | 0,9% | **20,3%** | 0,9% | **22,1x** |
| 32 | 3,6% | 23,5% | 3,7% | 6,41x |
| 128 | 14,3% | 34,3% | 14,6% | 2,34x |
| 256 | 28,6% | 47,5% | 29,2% | 1,63x |

Y `blk.0.ffn_gate.weight`, 4864 × 896: 10,9% con k=8 contra 1,4%, o sea 7,58x,
bajando a 1,37x con k=256.

**Tres conclusiones, y una es contra mí.**

**Uno: sobre daiss no sirve, y ahora está probado.** La matriz aleatoria
captura exactamente `k / rango_máximo` —0,9% con k=8, 29,2% con k=256— que es
lo que la teoría predice para rango completo. Cero estructura. Toda
descomposición de rango bajo apuesta a que el entrenamiento concentró la
información en pocas direcciones, y en un peso recién inicializado no hay nada
concentrado. Que el estimador reproduzca la predicción teórica al décimo de
punto en todo el rango es además lo que valida el estimador.

**Dos: la excepción que §12 ya había aislado es la correcta, y ahora se sabe
por qué.** `output.weight` tiene la señal más fuerte con `k` chico, 22,1x
contra 7,58x del FFN: hay unas ocho direcciones que cargan el 20% de la
energía. Ese es el sitio donde una descomposición de rango bajo pagaría.

**Tres, y esto contradice a los papers que se citan a favor:** las cifras de
50-70% de reducción de parámetros con más del 98% de precisión **no se ven
acá**. Para llegar al 47,5% de la energía de `output.weight` hace falta el
28,6% del rango; recortar el 50-70% de los parámetros tiraría la mayor parte
de la matriz.

La salvedad, que es real y hay que decirla: **energía de Frobenius no es
precisión.** Puede que las direcciones descartadas importen funcionalmente
menos de lo que pesan, y los papers miden la precisión después de curar el
modelo con reentrenamiento. Así que esto no refuta sus cifras: muestra que
cualquier compresión de ese tamaño se apoya en una de esas dos cosas, y
ninguna de las dos es gratis. Que es exactamente lo que los 50-70% no dicen.

### El control que hubo que hacer antes de creerse nada

Los pesos de Qwen vienen cuantizados, y el error de cuantización es de rango
completo por naturaleza, así que infla el rango aparente. Si fuera el que
manda, la medición no diría nada sobre la matriz de verdad.

El mismo tensor del 3B a tres niveles de ruido, `blk.0.ffn_gate.weight`:

| k | Q2_K | Q3_K_M | Q4_K_M |
|---:|---:|---:|---:|
| 8 | 4,1% | 4,3% | 4,4% |
| 32 | 8,6% | 9,0% | 9,2% |
| 128 | 21,7% | 22,7% | 22,9% |

Entre Q2_K, que son unos 2,6 bits por valor, y Q4_K_M hay **entre 0,3 y 1,2
puntos**. El ruido no explica nada y lo medido es la matriz.

---

## 18. `mmap`: 1,25x en la carga, y el 1,22x era gratis

`Gguf::datos_de` abría el archivo **de nuevo por cada tensor** y copiaba sus
bytes a un `Vec`. En el daiss-7b son 339 aperturas y 7,5 GB al montículo.

Había dos arreglos y había que saber cuánto aporta cada uno antes de sumar una
dependencia por el segundo. `examples/measure_mmap.rs`, sobre el 3B en Q4_K,
1,95 GB en 435 tensores, con el archivo ya en la caché del sistema:

| camino | ms | GB/s | vs hoy |
|---|---:|---:|---:|
| reabriendo (hoy) | 2352 | 0,83 | 1,00x |
| un solo descriptor | 1924 | 1,02 | **1,22x** |
| mapeado, sin copias | 1820 | 1,07 | **1,29x** |

Estable entre corridas: 1,21x, 1,28x y 1,29x en tres.

**El 1,22x no cuesta nada**: es dejar de reabrir el archivo. Lo que compra
`memmap2` encima es un 4-5% de tiempo y **1,95 GB de montículo que no se
reservan** —7,5 GB en el daiss-7b—, y en una máquina donde el daiss-7b no
entra en RAM eso es el argumento, no el 5%.

### Y una afirmación mía que no sobrevivió

Al conectar el mapeo a los dos ejemplos del camino caliente, sus cifras
empeoraron —el desempaquetado de Q4_K de 2,36 a 3,25 ms— y lo atribuí a que
releer el mismo tensor miles de veces paga recorrer 3.072 páginas por vuelta,
cosa que un `Vec` residente no hace. Suena bien y es falso: estaba comparando
**entre procesos distintos**, que es justo lo que §15 prohíbe porque en esta
máquina el trabajo que recorre memoria varía hasta 1,8x entre corridas.

Medido en el mismo proceso, mapeado contra copiado sobre el mismo tensor de
12,1 MB con 21 pasadas: **1,17x, 0,93x y 1,04x** en tres corridas. O sea
ninguna diferencia. La copia que había agregado para arreglar el problema no
arreglaba nada porque no había problema, y se quitó.

La conclusión de diseño queda más simple de lo que yo había complicado: se
mapea y se usa la porción tal cual, en los dos regímenes.

Y habilita algo que el tiempo no muestra: `Pesos::de` devuelve una porción que
apunta al archivo, y `descuantizar`, `desempaquetar_i8` y las dos `matmul` ya
reciben `&[u8]`. El camino del disco al producto punto queda **sin una sola
copia**.

Lo que esto NO arregla: la primera lectura. El disco hace 41 MB/s (§17) y la
pagan los tres caminos igual.

### El test encontró el bug en el acto

`Pesos` es `unsafe`, y una porción fuera de rango sobre un mapeo no devuelve
`Err`: da una violación de acceso que mata el proceso. El test que prueba un
offset absurdo falló en la primera corrida — `inicio_datos + offset` se
desbordaba **antes** de llegar a la comprobación de límites, y en release eso
da un índice envuelto que apunta a cualquier parte del mapeo. Las tres cuentas
van comprobadas ahora.

---

## 13. QNLP / DisCoCat: fuera de alcance

El diagnóstico que acompaña a esta propuesta es correcto: los tokenizadores son
un parche heurístico, fragmentan sin entender morfología, penalizan al español
frente al inglés, y la capa de salida es un cuello real.

También es correcto desmontar el "token cuántico": las redes **ya** trabajan en
espacios continuos. El entero discreto solo existe en la entrada y la salida; en
cuanto cruza la tabla de embeddings es un vector en ℝᵈ. Confundir eso con
computación cuántica mezcla álgebra lineal sobre transistores con mecánica
cuántica sobre hardware criogénico.

**La afirmación que no se acepta sin medir**: "eficiencia por parámetro hasta
cinco órdenes de magnitud mayor que un Transformer". Cinco órdenes son
100.000x. Los resultados de DisCoCat y `lambeq` conocidos son de escala juguete
—decenas de frases, vocabularios de docenas de palabras— y comparar eficiencia
por parámetro en ese régimen contra un Transformer entrenado en billones de
tokens no es una comparación justa. Además, simular circuitos cuánticos en
hardware clásico cuesta exponencialmente.

Es exactamente el tipo de número que hay que medir antes de construir encima,
como pasó con la especulativa: prometía 2-3x y dio 0,52x.

**Lo que sí transfiere**: sea BPE, byte-patches, Mamba o lo que venga, abajo
sigue habiendo GEMM, RMSNorm y productos punto. El trabajo de kernels no se
tira.

---

## 14. El nombre: por qué Cosxamix y no el primero

El proyecto se llamó **Xoryn** las primeras semanas. Se cambió porque choca de
oído con **Zorin OS**, una distribución de Linux conocida: un nombre que se
confunde con otro producto obliga a explicarlo cada vez que se menciona, y eso
no se arregla después.

El error de fondo no fue elegir mal, fue **no verificar**. Así que el reemplazo
se buscó con un procedimiento, no con intuición: 131 candidatos inventados
contra nueve fuentes —crates.io, npm, PyPI, RubyGems, Docker Hub, usuario de
GitHub, repos de GitHub con ese nombre exacto, Wikipedia en español e inglés, y
búsqueda web— descartando cualquiera con un vecino reconocible.

Lo que enseñó el barrido, y vale para la próxima vez:

| | |
|---|---|
| nombres de **dos sílabas** | el espacio más disputado: de 44 probados, **2** pasaron limpios |
| nombres de **tres sílabas latinas** | pasan fácil, pero suenan a laboratorio: las terminaciones `-vex`, `-vrix` y `-velo` son el molde con que se inventan las marcas de medicamentos, y la búsqueda devuelve puro fármaco |
| derivar de **raíces griegas o latinas** | mala idea para la unicidad: cualquiera deriva lo mismo, y por eso `tachra` (de *tachys*) o `nebryx` (de *nebula*) ya tenían dueño |

**Cosxamix** dio cero coincidencias exactas en las nueve fuentes, con el usuario
de GitHub libre.

Se eligió sabiendo lo que cuesta, y queda escrito para que nadie lo
redescubra como si fuera un defecto nuevo:

* El grupo **`sx`** no existe en español. Quien oiga el nombre no sabe si
  escribir *Cosamix*, *Cossamix* o *Cosxamix*, y es un nombre que hay que
  tipear: `cargo add cosxamix`, la URL del repositorio, el comando. Si alguna
  vez conviene, el camino es publicar `cosamix` como alias en los registros,
  no renombrar otra vez.
* Tiene tres vecinos reconocibles, ninguno exacto y ninguno en software:
  **COSMAX** (cosmética, cotiza en bolsa en Corea), *Cosmix* (productor
  musical) y *Cosumix Plus* (medicamento veterinario).
* En español se descompone de oído como "cosa" + "mix".

La alternativa que se descartó fue **Duzanix**, igual de libre y más fácil de
escribir, pero con la terminación `-nix` —que en software se lee como "tipo
Unix": Unix, Linux, Minix, Xenix, NixOS, Nix el gestor de paquetes— apuntando a
un sistema o un empaquetador antes que a un motor de inferencia.

También se descartaron por colisión real, por si vuelven a proponerse:
**Tensil** (compilador de aceleradores de ML, 400 estrellas, el mismo terreno),
**Zarith** (aritmética de precisión arbitraria de OCaml, 276), **Tezro**
(estación de trabajo de Silicon Graphics), **Qorvo** y **Quevron** (eco a
Chevron), **Axiora** (≈ Axora), **Numetra** (≈ Numetric) y **Nuvrex**
(≈ Nuvex ApS, consultora de cloud e IA).

---

## 15. La comprobación de límites costaba más que todos los kernels juntos

Es la medición más incómoda del proyecto, porque dice que semanas de trabajo
sobre kernels vectoriales y ensamblador a mano estaban buscando donde no había
nada, mientras un factor de entre 4 y 12 esperaba en una línea de Rust
ordinario.

### Cómo apareció

La matmul propia le ganaba a candle en lote **sobre Q4_K**. Al probar el mismo
código sobre **Q3_K**, que es el formato dominante del 3B que el bot usa por
defecto, perdía en las cuatro filas medidas — y perdía sobre una matriz **más
chica**, 9,2 MB contra 12,1. Un código que va más lento sobre menos datos no
tiene un problema de ancho de banda.

Había dos sospechosos y adivinar cuál habría sido el error de siempre, así que
se escribió `examples/profile_i8.rs`, que mide el desempaquetado y el kernel
por separado sobre los dos formatos con el mismo número de valores:

| formato | sub-bloque | MB | desempaquetado | kernel |
|---|---:|---:|---:|---:|
| Q4_K | 32 | 12,1 | 10,733 ms | 1,517 ms |
| Q3_K | 16 | 9,2 | **31,616 ms** | 1,068 ms |

Las dos hipótesis eran que Q3_K desempaqueta bits más retorcidos, o que el
camino de sub-bloque 16 del kernel es más caro porque arma su vector de escalas
con un `setr_ps` de valores sueltos.

**La segunda era falsa, y por el lado contrario:** el kernel con sub-bloques de
16 resultó *más rápido* que con 32, 1,07 contra 1,52 ms. Queda anotado como
conjetura desmentida.

El desempaquetado era el **94% del trabajo de un hilo** — 31,6 ms contra 1,1.

### Lo que estaba pasando

Los bucles escribían por índice calculado:

```rust
for j in 0..32 {
    let b = qs[base + j];
    q[i * 256 + par * 64 + j] = (b & 0xF) as i8;
    q[i * 256 + par * 64 + 32 + j] = (b >> 4) as i8;
}
```

`q` es un `&mut [i8]` y el índice se calcula en tiempo de ejecución, así que
cada escritura lleva su comprobación de límites. Y una comprobación de límites
dentro del bucle **le prohíbe vectorizar**: LLVM no puede reordenar escrituras
que pueden entrar en pánico a mitad de camino.

Costaba 0,43 ns por valor en Q4_K, unos 1,3 ciclos a 3 GHz. Eso es un bucle
escalar, byte a byte, en el camino más caliente del motor.

El arreglo es pedir la ventana **una vez**, con su longitud fija, y recorrerla:

```rust
let desde = i * 256 + par * 64;
let (bajos, altos) = q[desde..desde + 64].split_at_mut(32);
for ((b, lo), hi) in qs[base..base + 32].iter().zip(bajos).zip(altos) {
    *lo = (b & 0xF) as i8;
    *hi = (b >> 4) as i8;
}
```

Un solo chequeo al cortar la ventana, y adentro un par de iteradores de
longitud conocida: nada que comprobar y nada que impida vectorizar.

Antes de eso hubo un segundo arreglo, más chico y del mismo tipo: en Q2_K y
Q3_K el bucle interno iba de 16 en 16 porque el formato tiene sub-bloques de
16, pero los dos sub-bloques seguidos comparten corrimiento y máscara y son
contiguos en el origen y en el destino. Partirlos dejaba el bucle a **medio
registro** de AVX2 sin ningún motivo. Fusionarlos a 32 dio la primera mejora.

### Lo medido

Desempaquetado a `i8`, un hilo, los 11008×2048 valores del `ffn_gate`:

| formato | antes | fusionando a 32 | sin comprobación de límites | total |
|---|---:|---:|---:|---:|
| Q4_K | 10,733 ms | 9,798 | **2,364** | **4,5x** |
| Q3_K | 31,616 | 17,054 | **2,623** | **12,1x** |
| Q2_K | 18,114 | 17,387 | **4,192** | **4,3x** |

Los mismos diez bucles existían en el camino de `f32`, que es el que usan
`matmul` y el rodeo, y se arreglaron igual. Sobre Q3_K con una fila, la matmul
en `f32` pasó de **5,827 a 1,126 ms**.

Y el total de `matmul_i8_directo` con una fila sobre Q3_K, con hilos, de
**5,989 a 0,880 ms**.

### Que siga siendo exacto es el punto

Un arreglo de rendimiento en un descuantizador no vale nada si cambia un bit.
`cargo run --features candle --example check_quant` compara valor por valor
contra candle sobre los modelos reales: **21 tensores, 8 formatos, cero
diferencias**, con el Q6_K de 311.164.928 valores de `output.weight` incluido.

### Lo que esto le hace al criterio del ensamblador

En §5 quedó escrito que el ensamblador entra cuando LLVM se queda sin
registros, y que medido no se quedaba: 6 de 16 registros ymm y cero volcados en
el bucle. Era cierto y sigue siéndolo, pero le faltaba un paso **anterior**:

> Antes de preguntar si una persona puede mejorar el código vectorizado que
> generó el compilador, hay que comprobar que el compilador vectorizó algo.

La cuenta de ns por valor lo dice en un renglón y no hace falta leer
ensamblador: si un bucle que procesa bytes anda a más de ~0,2 ns por byte, no
está usando vectores, y ahí no hay nada que afinar hasta que los use.

### Sobre medir en esta máquina

De paso se encontró un defecto en el banco mismo. `measure_own_matmul` fijaba
20 repeticiones por muestra, así que una llamada de 0,2 ms daba una muestra de
4 ms y el ruido del reloj y del planificador se la comía. Dos pasadas seguidas
del **mismo binario**, sin tocar una línea, dieron para candle con una fila
**0,205 y 0,361 ms** — un 76% de diferencia. Lo nuestro, que tardaba diez veces
más, variaba un 4%.

O sea que el banco estaba sesgado **a favor de quien fuera más rápido**, y una
medición que depende de a quién mide no decide nada. Ahora el número de
repeticiones se calibra para juntar 60 ms por muestra, con cinco muestras y
mediana: la celda de una fila pasó de ±76% a ±3%.

Queda una variación que no es del banco: en trabajo que recorre memoria, esta
máquina da hasta **1,8x de diferencia entre pasadas** del mismo binario — el
desempaquetado de Q2_K midió 4,19 y 7,54 ms. Por eso de acá en adelante solo se
comparan cifras tomadas **en el mismo proceso**, y las comparaciones entre
ejecuciones distintas no se usan para decidir.

---

## 16. daiss: qué es nuestro, qué no, y por qué dice `qwen2`

**daiss** es la familia de modelos propia: cinco tamaños de 0,08 a 14,77 mil
millones de parámetros, definidos en `src/daiss.rs`, inicializados y escritos
como GGUF por `src/gguf_write.rs`.

Conviene separar las tres cosas sin adornos, porque la diferencia importa y
confundirlas sería venderse humo a uno mismo.

**Nuestro**: los tamaños, la inicialización, el generador con semilla, el
cuantizador, el escritor de GGUF, y —cuando se entrene— los pesos, que son el
modelo.

**No nuestro**: la forma del bloque. daiss es un decoder con RMSNorm, atención
agrupada, SwiGLU y RoPE, que es la misma forma que usan Llama, Qwen y Mistral
desde 2023. Inventar una forma distinta sin tener con qué entrenarla sería
inventar un problema, no resolver uno.

**Prestado a propósito**: el vocabulario, 151.936 piezas de Qwen2.5. Un
tokenizador propio es el punto 3 del ROADMAP §8 y no está escrito; hasta que
lo esté, reusar uno que funciona permite evaluar el modelo en vez de
esperarlo.

### Por qué `general.architecture` dice `qwen2` y no `daiss`

Porque esa clave no nombra a un modelo sino a una **forma de bloque**, y es la
que daiss tiene. Poner `daiss` ahí haría que ningún runtime del mundo lo
cargara —ni el nuestro, que lee esa clave en `model/qwen2.rs`— a cambio de
nada. El nombre va en `general.name`, que es donde se mira.

### La verificación

Que nuestro lector lea lo que nuestro escritor escribe no prueba casi nada:
los dos podrían estar equivocados igual. La prueba es **candle**, que no
comparte una línea con el escritor. Sobre el daiss-7b recién creado:

- 339 tensores y 17 metadatos, los mismos que contamos nosotros;
- `output.weight` descuantizado, 544.538.624 valores, **cero diferencias**;
- los 339 tensores que el cargador pide, presentes y con su forma.

El modelo entero no se construye acá y no por culpa del archivo: cargarlo pide
7,5 GB y la máquina tiene 7,3 libres. Con el daiss-mini, que sí entra, candle
lo construye entero.

### Un hallazgo de la familia: el 0.5b no admite k-quants

`daiss-0.5b` tiene `dim` 896, que son 3,5 bloques de 256, y los k-quants piden
filas de 256 exactas. No es un descuido de la tabla: es exactamente la razón
por la que los GGUF de Qwen2.5-0.5B que circulan **mezclan formatos**, con la
atención en Q8_0 o Q5_0 y solo el FFN en k-quant. Hay un test que afirma que
el 0.5b es el único de la familia así, para que se entere si algún día cambia.

### Lo que este módulo no hace

No entrena. Un daiss recién escrito genera ruido. Lo que da es que el camino
completo exista y esté verificado, que es la condición previa de cualquier
entrenamiento.

---

## 17. El disco de esta máquina hace 41 MB/s, y eso cambia cuentas

Escribir el daiss-mini daba 24 MB/s. Se paralelizó la generación por tandas
acotadas y subió a 34. Se agruparon las filas para amortizar las reservas de
memoria y las escrituras —316.000 de cada una solo en el `token_embd`— y
subió a **35**.

Las dos hipótesis apuntaban al código. Las dos eran falsas, y la segunda no
movió la aguja un 3%. Lo que faltaba era medir el disco:

| unidad | escritura secuencial |
|---|---:|
| **F:**, donde vive el proyecto | **41 MB/s** |
| C:, el del sistema | 165 MB/s |

Estábamos al **85% del techo físico** de F:. El generador nunca fue el cuello
de botella. Escribiendo el mismo modelo en C: da **324 MB/s**, así que el
código puede dar al menos nueve veces lo que ese disco acepta.

La paralelización se queda igual, y por la regla 3: a 24 MB/s estaba por
debajo del techo del disco y ahora choca contra él, y en una unidad normal da
324. No se queda "por si acaso" — se queda porque se midió que gana.

Lo que esto cambia más allá de daiss: **cargar un modelo en frío desde F: es
disco y nada más.** El 3B en Q4_K son 12,1 GB, o sea unos 5 minutos de lectura
en frío si no está en la caché del sistema operativo. Cualquier medición de
arranque hecha sobre este disco está midiendo el disco.

---

## 19. El tokenizador propio: 3,4% más tokens por un modelo 9 veces más chico

Era el punto que bloqueaba los tamaños chicos de daiss, y la pregunta se podía
contestar con un número antes de decidir nada: **¿cuánto peor comprime un
vocabulario de 8.192 que uno de 151.936?**

`src/tokenizer.rs` es un BPE **a nivel de bytes**, con entrenamiento propio.
`examples/train_tokenizer.rs` lo entrena con los documentos del proyecto y los
comentarios de su código —382 KB de español técnico— y mide sobre el **20%
final, que el entrenamiento no vio**. Sin esa separación el número sería
mentira: un BPE medido sobre su propio corpus comprime de maravilla y no
generaliza nada.

| vocabulario | fusiones | tokens | bytes/token | entrenar |
|---:|---:|---:|---:|---:|
| 256 (solo bytes) | 0 | 78.256 | 1,00 | — |
| 1.024 | 768 | 32.190 | 2,43 | 0,9 s |
| 4.096 | 3.840 | 24.843 | 3,15 | 3,5 s |
| **8.192** | 7.185 | **23.433** | **3,34** | 5,6 s |
| **Qwen2.5, 151.936** | — | **22.659** | **3,45** | — |

**El nuestro de 8.192 necesita un 3,4% más de tokens que el de Qwen**, con un
vocabulario 18 veces más chico. Y lo que eso compra, en daiss-mini —256 de
ancho, 6 capas—:

| vocabulario | parámetros | % en tablas de vocabulario | Q8_0 |
|---:|---:|---:|---:|
| 1.024 | 5,2 M | 10% | 5 MB |
| **8.192** | **8,9 M** | **47%** | 9 MB |
| 32.768 | 21,5 M | 78% | 22 MB |
| 151.936 | 82,5 M | **94%** | 84 MB |

Con el vocabulario de Qwen, un daiss chico es **94% tabla de búsqueda**: el
transformer sería el 6% de los parámetros y el resto, memoria de palabras. Con
8.192 pasa a 47% y el modelo es **9,3 veces más chico**. El canje es a favor
por un margen que no deja lugar a discusión.

### Las dos salvedades, que son reales

**El entrenamiento se saturó en 7.185 fusiones.** Los objetivos de 16.384 y
32.768 dieron exactamente lo mismo que el de 8.192, porque en 306 KB no queda
ningún par que aparezca dos veces. Eso es lo correcto —llenar el vocabulario
con rarezas de un solo uso sería gastarlo— pero significa que el 3,4% está
medido con unos 7.441 tokens efectivos y que **no se sabe qué pasa con un
vocabulario grande bien lleno**. Para eso hace falta un corpus de gigabytes.

**El texto de prueba es del mismo dominio que el de entrenamiento.** Parte de
ese 3,4% es especialización y no eficiencia: nuestro tokenizador conoce
"descuantizar" y "sub-bloque" porque los vio, y el de Qwen los parte. Sobre
texto general la comparación le iría peor, y el límite ahí sería el **corpus**
y no el tamaño del vocabulario. La forma de la curva es creíble; el número
exacto no se extrapola.

### Decisiones de diseño, y por qué

**A nivel de bytes, con los 256 bytes como base.** Así no existe un token
desconocido y no hace falta un `<unk>`: cualquier secuencia se representa
siempre. Para un bot de WhatsApp eso no es teoría — un emoji nuevo o un byte
roto en un mensaje no puede tirar nada. Hay un test que lo afirma sobre bytes
al azar, incluidos los que no son UTF-8 válido.

**Codificar aplica siempre la fusión de menor rango primero.** No es un
detalle de implementación: es lo que hace que el resultado sea determinista y
coincida con lo que el entrenamiento aprendió. Fundiendo de izquierda a
derecha, el mismo texto daría tokens distintos según dónde empezara.

**El entrenamiento desempata por el par más chico.** `HashMap` no tiene orden,
así que entre dos pares igual de frecuentes el elegido dependería de la semilla
de la tabla y el tokenizador cambiaría en cada corrida. Hay un test que entrena
dos veces y compara.

**El formato guardado son solo las fusiones.** Los 256 bytes son implícitos y
la pieza de cada token se reconstruye desde su par, con el rango igual a su
posición: 8 bytes por fusión, y el de 8.192 pesa **57 KB**. Al cargar se
comprueba que cada fusión se apoye en tokens anteriores, que es lo que
convierte un archivo corrupto en un error con nombre en vez de un pánico por
índice.

### El círculo cerrado, y medido

Un tokenizador que no usa nadie es un adorno, así que daiss lo incrusta:
`daiss::escribir_con` acepta un `Bpe`, y cuando se le pasa uno **el
vocabulario del tokenizador manda sobre el de la configuración** — un modelo
cuya tabla de embeddings no coincide con su tokenizador está roto, y en
silencio, así que no se deja que las dos cifras puedan discrepar.

Medido de punta a punta, daiss-mini con nuestro vocabulario de 7.441 tokens:

| | vocabulario | archivo |
|---|---:|---:|
| prestado de Qwen2.5 | 151.936 | **84 MB** |
| propio | 7.441 | **9 MB** |

Nueve veces más chico, el tokenizador viaja dentro del archivo y el que sale
codifica igual que el que entró, y candle sigue construyendo el modelo entero
con cero diferencias sobre los pesos.

Las fusiones van bajo `cosxamix.tokenizer.*` y **no** bajo `tokenizer.ggml.*`,
que es la convención de ggml. Es a propósito: esa convención guarda las piezas
como cadenas y las nuestras son secuencias de bytes, que para representarse
como texto necesitan la tabla de byte-a-unicode de GPT-2. Esa tabla no está
escrita ni verificada, y poner las fusiones bajo la clave estándar sin ella
haría que otro runtime leyera un vocabulario equivocado **creyendo que lo
entiende**. Con nuestra clave, un runtime ajeno la ignora y lo dice.

**La pre-tokenización es más simple que la de GPT-2** —espacio pegado a la
palabra siguiente, corridas de letras, corridas de dígitos, y todo lo demás de
a un carácter— y lo que se pierde está dicho: en inglés, las contracciones con
apóstrofo dan tres piezas en vez de dos. En español no hay y la diferencia no
aparece.

------

## 20. Zig se compila para lo mismo que Rust

`.cargo/config.toml` fija `target-cpu=x86-64-v3` y lo dice claro: el binario no
arranca en un x86 anterior a 2015, y para esos hace falta compilar sin esa
línea. Esa compilación existía en el papel y no andaba con `zig`, por dos
motivos que se tapaban uno al otro:

1. `build.rs` compilaba Zig **siempre** para `x86_64_v3`. Rust sin AVX2, Zig con
   AVX2: primer kernel, instrucción ilegal.
2. Seis caminos de `kernels/mod.rs` preguntaban `matches!(elegido(),
   Backend::Avx2 | Backend::Zig)` antes de llamar a los kernels de Rust con
   AVX2. Con Zig elegido en una CPU sin AVX2, otra instrucción ilegal, aunque
   se arreglara lo primero.

**La regla ahora: Zig asume lo mismo que Rust, nunca más.** `build.rs` lee
`CARGO_CFG_TARGET_FEATURE`. Si Rust ya tiene AVX2 y FMA, Zig va en v3 y una
sola copia, porque una baseline no correría nunca. Si no, dos copias del mismo
fuente —baseline y `_v3`— y se elige al arrancar, como en WinsiBot 8.18.0,
donde se resolvió lo mismo para los kernels de imagen.

Se pensó primero en llevar siempre las dos copias. No: en la compilación de
siempre la baseline es peso muerto, y en un proyecto que mide cada MB no se
carga lo que no puede ejecutarse.

**Lo que se gana, medido** (Rust sin `target-cpu`, en este i5-10400 ejecutando
código SSE2):

| kernel | Rust escalar | Zig baseline (SSE2) | |
|---|---:|---:|---:|
| `dot` n=1024 | 994 ns | 85 ns | **11,7x** |
| `dot` n=4096 | 4,07 µs | 331 ns | **12,3x** |
| `dot` n=1.000.003 | 1,00 ms | 162 µs | **6,2x** |
| `rmsnorm` n=2048 | 2,56 µs | 401 ns | **6,4x** |
| `rmsnorm` n=8192 | 10,3 µs | 1,91 µs | **5,4x** |
| `dot_q4k_i8` (fila de 256) | 746 ns | 308 ns | **2,4x** |
| `dot_i8_escalado` n=2048 | 576 ns | 382 ns | **1,5x** |
| `silu` n=11008 | 37,2 µs | 35,2 µs | 1,06x |

Una primera medición, hecha en la compilación de siempre, daba números
parecidos y estaba mal: el "escalar" de Rust ya estaba compilado para v3 y el
compilador lo había vectorizado con AVX2 donde pudo. Se tiró y se midió de
nuevo con un binario de verdad sin `target-cpu`.

`dot_i8_escalado` en Zig se usaba solo fuera de x86-64. En un x86-64 sin AVX2
gana 1,5x a la referencia, así que ahora se usa también ahí. Y `silu` queda
como estaba, en Zig: el 6% está cerca del ruido, pero no pierde.

**Lo que esto no arregla:** candle sigue sin elegir en tiempo de ejecución, y
en esa compilación corre 4 veces más lento. Lo que sí cambia es que el motor
propio, que usa estos kernels, deja de pagar la referencia escalar.

---

## 21. Q3_K en tres lenguajes: el algoritmo dio 1,65x, el lenguaje nada

Q3_K es el formato del modelo por defecto y era el kernel fusionado más lento:
~19 ns por bloque contra ~10 de Q4_K, moviendo **menos** bytes (110 contra
144). O sea que no era la memoria: era trabajo de más.

Leyendo el kernel aparecieron cuatro cosas, y ninguna era de lenguaje:

| qué | antes | después |
|---|---|---|
| las 16 escalas de 6 bits | ~30 operaciones escalares (`escalas_q3k`) | 8 en vector: un `vpsrlvd` con `[0 2 4 6]` pone los dos bits altos de las cuatro palabras de una vez |
| dónde viven | 16 `f32` a la pila y 8 lecturas por bloque | dos registros y una permutación de patrón constante por grupo |
| el tercer bit | constante por grupo, `and`, `cmpeq`, `and` | corrimiento inmediato de 16 bits y `and`: lo que arrastra del byte vecino cae fuera del bit 2 |
| las FMA | una cadena | dos |

En Rust, **154 → 91 ns** por fila de 2048. Ese es el que usa el despachador.

**Después, el mismo algoritmo en C y en ensamblador**, para saber si el
lenguaje aporta algo encima. Mismas instrucciones, mismo orden; el de
ensamblador da **igual bit a bit** que los intrínsecos.

| | ns, tres tandas |
|---|---:|
| Rust | 90,1 – 91,5 |
| ensamblador | 90,1 – 92,2 |
| C (`zig cc`) | 94,4 – 95,4 |

**El ensamblador empata.** En Q4_K había ganado 4-8%, y se averiguó que la
mayor parte era una instrucción (`vcvtph2ps`) que los intrínsecos no usaban
(§5). Acá los intrínsecos ya la usan, y lo que le queda a la mano es el reparto
de registros: el compilador lo hace igual de bien. Un indicio de que el kernel
ya está contra el límite de los puertos 0 y 1, por donde pasan los
corrimientos, `vpmaddubsw`, `vpmaddwd`, la conversión y la FMA: probar **cuatro
acumuladores** en vez de dos lo hizo 3-4% más lento —el compilador se quedó sin
registros— en vez de más rápido.

**C pierde un 4%** con el mismo LLVM por debajo. No se buscó la causa: con
Rust a la par del ensamblador, un 4% de C en x86 no cambia ninguna decisión.

**Lo que C sí trae**, y por eso entra igual con su feature:

- las extensiones de CPU **por función**, `__attribute__((target))`, como
  `#[target_feature]` y a diferencia de Zig, que las fija por archivo con
  `-mcpu`. El objeto va en baseline y es seguro en cualquier x86-64;
- en ARM, **`vdotq_s32`** —la instrucción `sdot`— en `arm_neon.h`, estable. Rust
  estable no la expone (`stdarch_neon_dotprod`) y Zig no la genera (§5). Es el
  sitio donde C habilita una plataforma, el segundo brazo de la regla 3, y el
  siguiente paso: el kernel NEON de Q4_K y Q3_K en C, ejecutado en el runner
  ARM de CI.

**Por la regla 3, ni el de C ni el de ensamblador entran al despachador.**
Quedan detrás de `c` y `asm_q3k`, fuera del binario de siempre, con sus tests y
en el bench, como los contratos de Q4_K que perdieron: sirven de vara cuando
cambie el hardware. En una CPU con **AVX-VNNI** (`vpdpbusd` hace `vpmaddubsw` y
`vpmaddwd` en una instrucción, y libera justo los puertos que acá están
llenos), la comparación se repite.

---

## 22. `sdot` desde C: lo que ningún otro lenguaje del proyecto alcanzaba

En ARM el camino vectorizado de los fusionados era el de Zig, que ensancha
`i8` a `i32` y multiplica de a 8 carriles: 2,25x sobre el escalar pero 1,7x
por debajo de AVX2. `sdot` hace 16 productos de `i8` por instrucción, y estaba
fuera de alcance por tres lados (§5): Rust estable no expone `vdotq_s32`, Zig
no la genera, y el andamio en ensamblador seguía sin cuerpo.

En C es `arm_neon.h`. Comprobado antes de escribir el kernel: `zig cc -target
aarch64-linux-gnu` emite `sdot v0.4s, v1.16b, v2.16b` con
`__attribute__((target("dotprod")))` en la función, y el f16 se convierte con
un solo `fcvt`. Compila igual para Android y macOS, sin libc.

Lo que hace distinto del de x86:

- **Q3_K sin el rodeo del +4.** `vpmaddubsw` quiere un operando sin signo y
  obliga a subir los valores a 0-7 y descontar `4·Σx` después; `sdot`
  multiplica con signo los dos, así que se resta 4 en el byte y listo. El `xs`
  de Q3_K ni se lee.
- **Un `sdot` por sub-bloque de 16** en Q3_K y dos por cada uno de 32 en Q4_K,
  con la conversión a `f32` y una FMA por sub-bloque, en dos cadenas.

**Lo que no se sabe todavía es cuánto gana**, y por eso no está en el
despachador: esta máquina es x86-64 y no tiene cómo ejecutarlo, ni QEMU ni WSL.
Los tests —contra la referencia escalar en 1, 2, 8, 17 y 43 bloques, y contra
Zig— y el bench corren en el runner ARM64 de CI, un Neoverse N2 con `dotprod`.
La medición que decide es la de un teléfono con Termux, que es la plataforma
objetivo:

```bash
pkg install zig rust
cargo bench --features zig,c --bench kernels -- dot_q4k_i8
```

Ahí se ve `zig` contra `c con sdot` y `q3k escalar` contra `q3k c con sdot`.
Si gana, entra al despachador preguntando `dotprod`; en un A53 o un A72, que no
la tienen, sigue el de Zig.

**Ganó, y entró en la 0.5.1.** Medido en el runner ARM64 de CI, un Neoverse
N2, fila de 2048:

| | antes | con `sdot` | |
|---|---:|---:|---:|
| Q4_K | 382 ns (Zig) | 162 ns | 2,4x |
| Q3_K | 1998 ns (referencia) | 367 ns | 5,4x |

Q3_K es el número que importa: es el formato del modelo por defecto y en ARM no
tenía ningún camino vectorizado. Falta la cifra de un teléfono, que con menos
ancho de banda puede mover el reparto entre cómputo y memoria; con 2,4x y 5,4x
de margen, no la decisión.

---

## 23. El motor propio en el servidor, y por qué pasó a ser el de por defecto

El forward propio ya generaba texto, pero solo desde un ejemplo. Enchufarlo
al servidor fue escribir `MotorPropio` —sesiones, prefijo común, texto en
partes— detrás del mismo trait que candle, y hacer que el gestor de modelos
sirva cualquiera de los dos.

**La medición que decide es la del uso real, no la del ejemplo.**
`examples/generate` mide un prompt sin caché y 48 tokens: ahí el propio
procesa el prompt 1,8x más rápido y escribe un 8% más lento, y la suma no dice
mucho. WinsiBot manda siempre el mismo *system* y una pregunta distinta, con
el *system* reaprovechado del caché; cada mensaje es entonces procesar una
pregunta de ~15 tokens y escribir una respuesta de ~12. Medido así, con el 3B
Q3_K_M y el servidor de verdad:

| | candle | propio |
|---|---:|---:|
| carga del modelo | 2,7 – 3,6 s | **1,1 s** |
| primer mensaje (nada en caché, ~155 tokens) | 8,3 – 12,9 s | **6,2 – 9,4 s** |
| mensajes 2 a 8, media por mensaje | 2528 – 3727 ms | **1570 – 1940 ms** |
| velocidad contando todo | 3,3 – 4,9 tok/s | **5,7 – 7,1 tok/s** |
| tokens del *system* reaprovechados | 142 – 144 | 142 – 144 |

**1,6 a 1,9 veces más rápido por mensaje**, y la carga en un tercio.

**La calidad, con la batería y no con ocho preguntas.** La regla del
reemplazo (ROADMAP §9) dice que nada sale de candle hasta que la pieza propia
dé lo mismo sobre los modelos reales, y sobre un modelo cuantizado no da lo
mismo token por token: diverge a los 5 tokens en el 3B y a los ~28 en el 0,5B.
No es un error —sobre el modelo en F32 coinciden enteras, y la diferencia es
íntegramente cuantización de los dos lados—, pero cambia qué se le contesta a
la gente. En las ocho preguntas de la tabla cada motor erró un dato distinto,
y ocho no alcanzan. Decidió la batería de 15 preguntas verificables con la
que se eligió el 3B (§8), en modo voraz, sobre el mismo archivo:

| | candle | propio |
|---|---:|---:|
| aciertos | 10/15 | **11/15** |
| decode, mediana de 3 | 10,5 tok/s | **11,3 tok/s** |
| prefill | 1782 ms | **1279 ms** |
| carga, desde el disco | 43,7 s | **39,2 s** |

candle saca el mismo 10/15 de cuando se eligió el 3B: la batería reproduce.
En 13 de las 15 responden lo mismo. El propio acierta además la de dos pasos
("100 menos 37, dividido por 7": 9, y candle dijo 25). Su respuesta del barco
es confusa y cuenta solo porque nombra el agua, así que con rigor es 10 contra
10 u 11 contra 10.

**Igual o mejor en calidad, y 1,6-1,9x más rápido en el uso real: desde la
0.6.0 es el de por defecto.** Candle no sale del proyecto: queda detrás de
`COSXAMIX_MOTOR=candle` y como vara de los tests, que es lo que la regla del
reemplazo pide que siga siendo.

---

## 24. La matmul por bloques, y lo que el freno resultó ser

`examples/measure_response` midió una respuesta como la de WinsiBot: en el
primer mensaje de un chat, **el 72% del tiempo era leer el prompt** (333
tokens, 11,2 s) y el decode ya usaba el 67% de la RAM. El aire estaba en el
prefill, que es una multiplicación de matrices de verdad y no de un vector.

**Primera hipótesis: la caché.** `matmul_i8_directo` hacía un producto punto
por llamada y, por cada columna, recorría la entrada entera: 680 KB con 333
filas, que no entran en L2. `matmul_i8_bloques` desempaqueta el tramo de
columnas una vez, recorre la entrada en franjas y calcula teselas de 4 filas
× 2 columnas en registros. Ganó 1,53x. Pasar los pesos a sin signo y las
escalas a una por carril, que quitaban instrucciones, casi no movió nada.

**Segunda hipótesis: las cuentas.** Las escalas enteras de llama.cpp dejan 3
instrucciones por trozo en vez de 5. Ganaron solo un 8 a 12%, y con una
escala cada 32 valores, nada. **Y partir `k` en tajadas que entraran en L2
tampoco ganó.** Si ni menos instrucciones ni mejor caché mueven el número,
el freno estaba en otro lado.

**Lo que era: dos etapas en un solo hilo.** Medido por etapas dentro de una
llamada: cuantizar la entrada y transponer la salida —las dos en un hilo,
con los otros once esperando— eran entre el 24% (`ffn_gate`) y el 64%
(`attn_k`) de cada multiplicación. En paralelo, la mejora pasó de 1,65x a
**2x**, y de punta a punta el prompt de 333 tokens bajó a **6,6 s (1,70x)**.

La lección, para la próxima: **medir por etapas antes de optimizar un
kernel.** Dos de los tres intentos atacaron algo que no era el freno.

**Las escalas enteras se sacaron, aunque ya con el freno resuelto ganaban un
15%.** `examples/measure_precision` compara la distribución entera del
próximo token contra el camino que no cuantiza la entrada: el que quedó
pierde KL 0,0011 —lo mismo que el camino de antes, 0,0010—, y las enteras
entre 0,0027 y 0,0071 según cada cuánto lleva escala la entrada. En la
batería, 10 de 15 contra 11. Un 15% de prefill no paga 3 a 7 veces más
error, y el que lo ve es el usuario del bot.

## 25. El decode: medir dentro del forward

Con el prefill resuelto, el decode quedó como lo que más pesa en una
respuesta larga, al 66% de lo que da la RAM. `examples/measure_decode`
recorrió todas las matrices en orden y señaló la de salida —Q6_K, sin kernel
fusionado— como el 25% del token a 12,9 GB/s. Se le escribió el kernel, y la
matmul suelta bajó a la mitad... y el forward no se movió.

**La medición aislada mentía.** Medida dentro del forward —con un cronómetro
temporal por etapa—, la salida por el camino con buffer costaba 11,3 ms y no
19,7, y el kernel nuevo la dejó en 9,7: un 2%, no un 12%. Lo que sí mostró la
medición en contexto fue otra cosa: **q, k y v iban a 12 GB/s** contra 21 de
las ffn. Tres llamadas paralelas seguidas, dos de ellas a matrices de 0,2 MB
donde el costo fijo de repartir los hilos (~10 µs) era casi todo. Juntarlas
en una pasada, y gate con up, bajó el token un 3 a 5%.

Lo que queda: las ffn van a 21-22 GB/s de 28. Con los pesos en caché el
kernel de Q3_K hace 33 GB/s, solo 1,2 veces lo que da la RAM, así que ahí el
límite es casi tanto de cálculo como de memoria, y las escalas enteras que lo
aliviarían ya se descartaron por precisión (§24).

## 26. El prefijo entre conversaciones

El caché de atención se guarda por sesión, y WinsiBot usa una sesión por
chat. Desde que su *system* dejó de cambiar con cada mensaje (WinsiBot 9.1.0),
dentro de un chat solo se lee lo nuevo. Quedaba el primer mensaje de cada
chat, y el de cada grupo cada media hora, cuando se renueva la foto de su
perfil: ahí se leía el *system* entero, aunque su comienzo —quién es el bot,
su personalidad, las reglas— fuera el mismo en todos los grupos.

**Copiar es exacto.** El caché de un token depende solo de los tokens
anteriores, así que si dos prompts empiezan igual, el tramo común es el mismo
en los dos. Se busca entre las sesiones guardadas —16 como mucho, comparar
prefijos no cuesta nada— la que comparte más, y se copia ese tramo. Copiar
130 tokens del 3B son ~10 MB; leerlos, unos 2,5 s.

**La otra mitad del arreglo estaba en WinsiBot.** Sus dos instrucciones fijas
del final ("responde como un miembro del grupo", "no recicles los ejemplos")
iban después del perfil del grupo, fuera del tramo común. Pasarlas arriba
llevó el tramo de 68 a 130 tokens, y el primer mensaje de 4,9 a 3,5 s (6,0
sin préstamo).

**No es bit a bit idéntico a leerlo**: el tramo copiado puede haberse
calculado en un lote de otro tamaño —y desde 24 filas va por la matmul por
bloques—, así que puede diferir en el redondeo. En las pruebas, la respuesta
sale igual; y `check_sessions` confirma que la conversación de la que se
copia no cambia.

## 27. Sacar `tokenizers` del motor

El BPE propio ya existía, pero **no servía a nadie**: a Qwen lo seguía tokenizando
el crate. Medido sobre el `tokenizer.json` de Qwen:

| | crate | propio |
|---|---:|---:|
| cargar | 278 ms | **12,7 ms** |
| codificar | 1,6 MB/s | **34 MB/s** |
| decodificar | 16,8 MB/s | **235 MB/s** |
| pico de memoria del proceso | 67,7 MB | **13,8 MB** |

Ese archivo solo pide cuatro piezas fijas: especiales, NFC, la expresión regular
de GPT-2 y BPE. Están escritas a mano en `tokenizer_json.rs`, y si un archivo pide
otra cosa es un error que lo dice: un tokenizador equivocado no falla, da texto
sin sentido.

**Los tests de la primera versión no servían tanto como parecía, y se vio
metiendo errores a propósito.** Pasaban "todo Unicode" con una letra menos en la
tabla de `\p{L}`, sin la `ſ` y con el especial más corto primero: comparar tokens
no alcanza, porque si no hay una fusión que cruce un límite, partir ahí o no
partir da lo mismo. Ahora se comparan **los límites de cada pieza** contra el
pre-tokenizador del crate, en todo Unicode y sin depender del vocabulario, y un
vocabulario sintético prueba los especiales que son prefijo de otro. Las 11
mutaciones se atrapan.

**El kernel no decidió nada, y hay que decirlo.** Clasificar bytes de a 32 está
en cinco lenguajes y da ~6,5 GB/s con cualquiera de los SIMD —Zig, C, ensamblador
y Rust empatan: el límite ahí es la memoria—, contra 2,7 de la referencia. Pero
son 50 µs de los 5,8 ms de codificar. La mejora vino de otro lado: la tabla plana
en lugar de SipHash, recordar los rangos de los pares, y recordar las palabras
ya vistas en un texto largo. Los kernels quedan: el proyecto es políglota a
propósito, y para un corpus de gigabytes clasificar sí pesa más.

**Una trampa de la medición de 255 MB**: ese texto repite el corpus, así que la
caché de palabras acierta casi siempre. Los 412 MB/s no se extrapolan a un corpus
de verdad.

## 28. Escribir k-quants, ahora que hay contra qué comparar

`quant.rs` decía que los k-quants no estaban porque "escribirlos sin tener contra
qué compararlos sería justo lo que este proyecto no hace". Sigue siendo cierto, y
lo que cambió es que sí hay contra qué: los archivos oficiales de Qwen 3B en Q2_K,
Q3_K_M y Q4_K_M. El algoritmo es la misma búsqueda de los cuantizadores de GGML.

| error contra los pesos de Q4_K (RMSE ×1000) | oficial | nuestro |
|---|---:|---:|
| Q3_K | 4,991 | 4,487 |
| Q2_K | 9,061 | 8,802 |

**Esa tabla favorece al nuestro y no prueba que sea mejor.** El nuestro cuantiza
justo los pesos de Q4_K contra los que se mide; el oficial partió de los pesos
originales, así que su error incluye la distancia entre Q4_K y ellos. Lo que dice
es que **no es peor**.

La prueba que vale es usarlo: Qwen 3B recuantizado desde Q4_K con los mismos
formatos por tensor que el Q3_K_M oficial —el mismo tamaño, con 128 bytes de
diferencia— y las 15 preguntas de `compare_models --cuantizador`:

| | oficial | nuestro |
|---|---:|---:|
| aciertos | 11/15 | 10/15 |

Fallan en preguntas distintas: el oficial dijo Auckland y el nuestro Canberra; el
nuestro dijo 35 donde era 9. Y el nuestro contestó "pájaro", que la prueba no
acepta porque solo tiene "pajaro" sin acento: serían 11 a 11. **Con 15 preguntas
no se ve diferencia, y no se puede afirmar más que eso.**

## 29. Chavín: el modelo grande, medido contra esta máquina

Las medidas de `chavin-30b` salen del hardware y no de un modelo ajeno:

| | |
|---|---:|
| parámetros | 29,50 B (72 capas, ancho 6144, FFN 16384) |
| Q2_K / Q3_K / Q8_0 | 9,02 / 11,81 / 29,20 GB |
| caché por token | 288 KB en f32; 144 KB en f16 desde la 0.12.0 |
| escribirlo, en Q2_K | 870 s, 16 MB de memoria de trabajo |
| cargarlo, desde este disco | 240 s, y 124 s más la primera respuesta |
| **generar** | **2,38 tok/s** |
| techo de memoria, `37,5 GB/s ÷ 9,02 GB` | 4,2 tok/s |
| **del techo** | **57%** |

> Corregido en §33: la RAM entrega ~30 GB/s y no 37,5. El techo es 3,3 tok/s, y
> 2,38 es el **71%**.

Q2_K porque es lo que entra: con 15,8 GB de RAM, Q3_K deja 4 GB para todo lo demás
y Q8_0 no entra. Corre, y la máquina se mantuvo estable. Pide que haya memoria
libre: con 6,1 GB, el primer paso tardó 127 s trayendo páginas del disco.

**Lo que no es: un modelo que sepa algo.** Sus pesos son al azar y genera ruido.
Preentrenar 30B desde cero son miles de horas de GPU. Los caminos reales para que
aprenda son los de ROADMAP §8.

## 30. El kernel de Q2_K

Q2_K era el único formato de los que importan sin kernel fusionado: desempaquetaba
cada fila a un buffer y después multiplicaba. Con una fila de 6144 valores, el
ancho de Chavín:

| | GB/s | sobre el buffer |
|---|---:|---:|
| con buffer, antes | 1,4 | — |
| referencia en Rust | 1,5 | 1,05× |
| Zig | 1,7 | 1,14× |
| C | 8,1 | 5,6× |
| ensamblador | 8,9 | 6,2× |
| **Rust con AVX2** | **9,5** | **6,6×** |

Rust gana, el ensamblador queda a un 7% y C a un 15%, así que el despachador usa
Rust. **Zig rinde poco porque está escrito simple**, sumando de a 16 valores: sin
`vpmaddubsw` ni `sdot`, la cuenta se hace a 16 bits. Se probaron dos formas más:
reducir de a pares con `@shuffle` dio 1,08×, y escribir la forma de `vpmaddwd` para
que el compilador la reconociera, 0,75×. Queda la primera, y es el camino de los ARM
sin `sdot`, como la Raspberry Pi 4, donde falta medirlo: en x86 no se elige nunca. El
de C con `sdot` compila, y lo prueba el runner ARM de CI: acá no se pudo ejecutar.

Generando, las dos corridas con el mismo método —calentamiento y mediana de tres—,
con el kernel y sin él (`COSXAMIX_SIN_Q2K_FUSIONADO`):

| | sin | con | |
|---|---:|---:|---:|
| Chavín 30B | 0,83 tok/s | **2,38 tok/s** | 2,9× |
| Qwen 3B Q2_K oficial | 8,56 tok/s | **15,32 tok/s** | 1,8× |

Con temperatura 0, Qwen da **exactamente el mismo texto** con y sin el kernel.
Chavín gana más porque casi todo son matrices en Q2_K, y en el Qwen oficial una
parte va en otros formatos.

## 31. JSON: dónde está y dónde no

Quedó anotado porque se preguntó con razón: convertir millones de números a texto
sería inviable. **Y no se hace**: los pesos son GGUF binario, y los tensores y el
caché de atención son `f32` e `i8` crudos. JSON solo aparecía en el `tokenizer.json`
de Qwen, que es texto, no números, y formato de ellos.

Aun así costaba: 278 ms y 67,7 MB de pico en cada arranque. Primero se compiló a un
binario al lado (`.cosxbin`), que deja 12,7 ms pero igual lee el JSON para comprobar
su hash. Lo mejor fue notar que **los GGUF oficiales ya traen el vocabulario adentro**
(`tokenizer.ggml.tokens`, `merges`, `token_type`): el lector de GGUF ya lee esas
listas, así que el JSON sobra. Da los mismos tokens, y Qwen 3B corre sin ningún JSON
en la carpeta a 13,6 tok/s.

Hace falta para un daiss o un Chavín con vocabulario prestado, que no lo traen:
ahí sigue el JSON, o el BPE propio incrustado.

## 32. Entrenar desde cero, y si hace falta un tokenizador

La pregunta venía de una postura: no limitarse a optimizar lo que existe. Una de las
tres vías propuestas era quitar el tokenizador y leer bytes. Se puede probar: el
mismo bloque de daiss-mini —256 de ancho, 6 capas—, los mismos 10 minutos de CPU, el
Quijote (1,9 MB para entrenar y 211 KB que no ve) y una medida común, **bits por
byte**, que es además lo que mide un compresor.

| | parámetros | en tablas | pasos | bytes/token | **bits/byte** |
|---|---:|---:|---:|---:|---:|
| bytes, sin tokenizador | 4,86 M | 3% | 400 | 1,00 | 2,41 |
| BPE 1.024 | 5,25 M | 10% | 356 | 2,69 | 2,18 |
| **BPE 8.192** | 8,92 M | 47% | 275 | 3,78 | **2,03** |
| *`xz -9` con todo el entrenamiento de contexto* | | | | | *2,15* |
| *Markov de orden 4* | | | | | *2,23* |

**A 10 minutos gana el tokenizador, y no zanja la pregunta.** Las tres curvas seguían
bajando, y la de bytes es la que más rápido bajaba: 1,0 bits en 9 minutos contra 0,5.
Y la comparación no es pareja en dos cosas que favorecen al BPE: con la misma
cantidad de tokens por paso, una ventana de bytes ve 128 caracteres de contexto y una
de BPE 8.192 ve 484; y el BPE arranca con el corpus ya estudiado, en 3,46 bits por
byte antes del primer paso, contra 8,04. También hay una que favorece a los bytes:
tiene casi la mitad de los parámetros. Para generar, además, el de bytes hace 3,8
veces más pasadas por el mismo texto. Lo que dice esto es que **el tokenizador no es
solo deuda técnica: es compresión ya hecha**. Si un modelo de bytes lo alcanza con
más tiempo sigue abierto, y es la medición que falta.

### A 30 minutos, con la medida justa

Se repitió con tres cambios: 30 minutos; el reloj cuenta solo el entrenamiento,
así que medir no le quita pasos a nadie; y la cifra final es sobre **todo** el
texto de prueba, en ventanas sin solapar y sin azar.

| | parámetros | pasos | 10 min | **30 min** |
|---|---:|---:|---:|---:|
| **BPE 8.192**, lote 16 × 128 | 8,92 M | 918 | 2,03 | **1,773** |
| bytes, 16 × 128 | 4,86 M | 1.040 | 2,41 | 1,951 |
| bytes, 4 × 484: el contexto de BPE | 4,86 M | 1.068 | | 2,210 |

**La distancia se achicó de 0,38 a 0,18 y dejó de achicarse** en los últimos
minutos, con el modelo de bytes a la mitad de parámetros. A este tamaño y en esta
CPU, el tokenizador sigue ganando.

**Darle a los bytes el mismo contexto que al BPE no ayudó**: 2,21. Ver más lejos
sirve poco si todavía no aprendió lo cercano. Pero esa corrida no es limpia: otro
proceso ocupó la CPU 18 de sus 30 minutos (2.300 ms por paso contra 1.215), y
hizo unos 1.070 pasos en vez de unos 1.400. La de 128 tuvo lo mismo en sus últimos
9 minutos. No cambia el orden; sí las distancias.

**Lo que escribe no tiene sentido todavía**: Mancha, señor, Sancho, «respondió don
Quijote» y la forma de los diálogos, pero frases que no dicen nada. 275 pasos son muy
pocos. Es el primer modelo creado acá que aprende de un corpus, no uno útil.

### Lo que salió mal, que es lo más valioso

**La primera tanda de 30 minutos no sirvió.** Dio 3,21, 2,33 y 2,23 con la atención
congelada: un test nuevo, que exige gradiente en todos los pesos, encontró que
`attn_q` y `attn_k` no recibían ninguno. `softmax_last_dim` y `rope` de candle son
`apply_op_no_bwd`: cortan el gradiente sin error, sin aviso, y la pérdida igual baja
porque el resto aprende. Con los dos cambiados por `softmax` y `rope_slow`, los tres
modelos mejoraron entre 0,15 y 0,8 bits por byte.

**El LoRA tenía el mismo error desde la 0.3.0**: el adaptador de `q` nunca aprendió.
Se decía que "entrena de verdad: la pérdida baja", y era cierto solo a medias. La
pérdida que baja no prueba que todo esté aprendiendo.

**candle no escala con el lote**: con 6 o con 12 hilos, 16 secuencias tardan 2,5 s y
una, 235 ms. Repartir el lote entre los núcleos y promediar los gradientes lo baja a
1,0 s, 2,5 veces y no 6, con el mismo resultado (hay un test). Lo que queda por debajo
de 6 no está medido, y es donde un kernel de entrenamiento propio tendría sitio.

### Tensor-Train en las tablas de vocabulario: medido, y pierde

Era la otra vía, y §12 pedía un modelo entrenado para medirla. Con BPE 8.192 las
tablas son el 47% de daiss-mini. `examples/measure_tensor_train.rs` toma el de 30
minutos, comprime una tabla por vez y mide bits por byte en todo el texto de prueba.
Tensor-Train es TT-SVD exacta, como TensorGPT, sobre `(8·4)(8·4)(8·4)(16·4)`; la SVD
de rango bajo y la cuantización son las dos cosas que tiene que ganarle.

| | veces más chica | `token_embd` | `output` |
|---|---:|---:|---:|
| Q4_K | 7,1× | +0,0000 | +0,0003 |
| **Q2_K** | 12,2× | **+0,004** | **+0,007** |
| SVD rango 32 | 7,8× | +0,093 | +0,038 |
| SVD rango 16 | 15,5× | +0,259 | +0,121 |
| TT r = 128 | 5,3× | +0,631 | +0,371 |
| TT r = 64 | 10,4× | +0,961 | +0,616 |
| TT r = 32 | 30,6× | +1,247 | +1,018 |

Bits por byte que se pierden sobre 1,7725. Los bytes de SVD y TT están en F32;
cuantizados bajarían, pero no lo suficiente para cerrar dos órdenes de magnitud.

**A un tamaño parecido, Q2_K pierde 0,004 y Tensor-Train, 0,96.** Y desde r = 32 la
tabla de embeddings queda con el 97% de error: es como borrarla, y el modelo se
sostiene en lo que saben las capas, cerca de 3 bits por byte. La cifra de TensorGPT,
39× a 65×, no se reproduce acá sin reentrenar.

Por qué, en lo que se puede ver: Tensor-Train supone que los índices vecinos se
parecen, y los números de un vocabulario BPE son el orden en que se aprendieron las
fusiones, no una cercanía. Y la tabla de embeddings ni siquiera tiene rango bajo: la
SVD de rango 128, la mitad, deja el 52% de error, porque los tokens que casi no
aparecen conservan su inicialización al azar, que es ruido de rango completo.

### Tensor-Train entrenado desde el principio: otra historia

Cortar una tabla ya entrenada no es lo mismo que aprenderla en esa forma. Con
`COSXAMIX_TT`, `ModeloCompleto::con_tensor_train` entrena los cuatro núcleos de
cada tabla, y en cada paso reconstruye la matriz densa, que es diferenciable.
Exporta las tablas densas, así que el motor lo sirve como a cualquier otro. Los
mismos 30 minutos y la misma medida que arriba:

| | parámetros | en tablas | pasos | **bits/byte** |
|---|---:|---:|---:|---:|
| BPE 8.192, tablas densas | 8,92 M | 47% | 918 | **1,773** |
| **BPE 8.192, TT r = 32** | **4,86 M** | 2,8% | 847 | **1,908** |
| BPE 8.192, TT r = 64 | 5,13 M | 7,9% | 715 | 1,918 |
| bytes, sin tokenizador | 4,86 M | 3% | 1.040 | 1,951 |

**Con los mismos 4,86 M parámetros, el vocabulario de 8.192 en Tensor-Train le gana
al modelo sin tokenizador**: 1,908 contra 1,951. Y queda a 0,135 del modelo denso,
que tiene casi el doble. Las tablas son 30,6 veces más chicas, y cortándolas después
ese mismo rango costaba 1,25 bits por byte: acá cuesta 0,135. TensorGPT no se
reproducía porque se lo aplicaba mal: **la forma hay que aprenderla, no imponerla**.

**Rango 64 no mejoró a 32.** Hizo menos pasos —715 contra 847—, en parte porque cada
paso reconstruye más y en parte porque otro proceso ocupó la CPU, y a igual número de
pasos las dos curvas van juntas. Con este corpus, el rango no es lo que falta.

**Lo que no es**: no le gana a Q2_K en calidad. Q2_K achica las tablas densas 12,2×
y pierde 0,004; Tensor-Train, 30,6× y pierde 0,135. Son para cosas distintas: Q2_K
es para servir un modelo que ya existe, y Tensor-Train, para entrenar uno chico con
un vocabulario grande. Y el GGUF todavía guarda las tablas densas (34 MB): guardar
los núcleos y reconstruir al cargar es lo que haría falta para que el archivo también
se achique.

## 33. El techo de verdad, y dónde se pierde

La pregunta era si Cosxamix llega al límite del hardware. La cuenta de siempre,
`37,5 GB/s ÷ tamaño`, decía que el decode estaba al 51-66%. Antes de optimizar se
midió el techo, y estaba mal: **la RAM corre a DDR4-2133** —lo dice Windows, en los
dos módulos—, cuyo máximo teórico es `2133 × 8 bytes × 2 canales = 34,1 GB/s`. El
"37,5 reales" del ROADMAP era imposible en esta máquina.

`examples/measure_ceiling.rs` mide en cuatro escalones, y lo que se pierde entre
dos tiene un solo culpable. Qwen 3B Q4_K_M, 1,92 GB por token, dos corridas:

| hilos | RAM | pesos de un tirón | por grupos (145 sincr.) | forward | tok/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 19,0 | 18,0 | 17,9 | 10,9 | 5,7 |
| 2 | 24,3 | 23,7 | 23,9 | 19,2 | 10,0 |
| 4 | 29,0 | 28,7 | 28,3 | 23,2 | 12,1 |
| **6** | **30,0** | **30,0** | **29,3** | **24,4** | **12,7** |
| 12 | 29,3 | 28,7 | 28,4 | 24,0 | 12,5 |

En GB/s de pesos. Tres cosas que se creían y no eran:

- **El mapeo no cuesta nada**: leer los pesos da lo mismo que leer un búfer.
- **Sincronizar los hilos cuesta el 2%** (30,0 → 29,3), con la misma cantidad de
  pasadas paralelas que el forward. Un pool de hilos persistente con una
  sincronización por capa —la propuesta obvia, y la nuestra— ganaría eso como
  mucho, así que no se hace.
- **"6 núcleos rinden como 2,6" no era un problema de hilos**, como decía "Lo que
  no se pudo explicar": un hilo solo ya lee 19 GB/s y con 4 la RAM se satura.

Lo que se pierde está entre "por grupos" y el forward, 17%, y `measure_decode`
dice que lo que no es multiplicar cuesta ~0%: **está dentro de los kernels**. Con
un hilo se ve mejor: el kernel procesa 10,9 GB/s y el hilo podría leer 18. Mientras
un núcleo calcula deja de pedir datos, y el prefetcher del hardware se detiene en
cada borde de página de 4 KB.

### La precarga de filas

Si es eso, pedir la fila siguiente mientras se calcula la actual tiene que ayudar.
`ops::precargar` emite un `prefetcht0` por línea de la fila que viene `D` filas más
adelante, en los dos caminos del decode. Medirlo costó: con el navegador y un video
abiertos la RAM daba entre 19 y 28 GB/s de una corrida a otra, así que se alternó
seis rondas, cambiando el orden en cada una, y se comparan medianas:

| | sin precarga | 2 filas | 4 filas |
|---|---:|---:|---:|
| Q4_K_M | 11,90 tok/s | 12,15 (+2%) | 12,25 (+3%) |
| Q3_K_M | 13,40 | **14,70 (+10%)** | 14,45 (+8%) |
| Q2_K | 14,20 | **16,25 (+14%)** | 15,70 (+11%) |

Con la máquina quieta, Q4_K_M había dado +7% (24,5 → 26,2 GB/s). **Gana más
donde el kernel calcula más por byte**, que es lo que la hipótesis predice: Q2_K
desempaqueta más por cada byte que trae. Queda en 2 filas, y `COSXAMIX_PRECARGA=0`
la apaga. El prefill no cambia (6,61 contra 6,60 s con 256 tokens) y el texto
generado es el mismo, byte a byte: precargar no toca ningún resultado.

### Dónde queda

Contra el techo medido de ~30 GB/s, el decode del 3B Q4_K_M pasa del ~82% al
~85-87%. Los motores más trabajados quedan en el 75-85%. Chavín, a 2,38 tok/s antes
de la precarga, estaba al 71% de `30 ÷ 9,02 = 3,3 tok/s`, y no al 57%.

Lo que queda es poco y está en los kernels de Q4_K y Q6_K. El 12% del token es la
matriz de salida, en Q6_K. Y con la RAM a 2133, **la mejora más grande no es de
software**: si los módulos admiten 2666 (XMP en la BIOS), el techo sube un 25%.

## 34. El kernel de Q5_K

Después de §33 quedaba ver qué kernel seguía por debajo de la RAM. Medirlo dentro
del forward mezcla todo, así que `measure_ceiling` ganó otra medida: ~1 MB de filas
de cada formato, en caché, con un hilo. Es lo que el kernel procesa cuando la RAM no
lo frena, su techo de cálculo. Con 64 filas, el costo fijo de cada llamada tapaba al
kernel y Q4_K parecía hacer 6,6 GB/s; con 1 MB hace 9,5-11.

| formato | GB/s en caché, 1 hilo |
|---|---:|
| Q6_K | 10,4-14,1 |
| Q4_K | 9,5-11,7 |
| Q3_K | 6,8-8,0 |
| Q2_K | 7,3 |
| **Q5_K** | **3,0** |

**Q5_K no tenía kernel fusionado**: desempaquetaba cada fila a un búfer, que es
justo lo que §30 le había quitado a Q2_K. Con 6 hilos no llegaba a 18 GB/s, lejos de
los 30 de la RAM, así que un modelo Q5_K_M —de los más usados— estaba limitado por
cálculo. En los Qwen que usa el bot casi no aparece (2 matrices en el Q3_K_M), y por
eso no se había visto.

Q5_K es Q4_K con un bit más: el mismo encabezado de 16 bytes, 32 bytes `qh` con el
quinto bit de cada valor y los mismos 128 de nibbles. El kernel es el de Q4_K con
tres operaciones por mitad —`and` contra la máscara del bit, `cmpeq`, `and` con 16—
y un `or` antes de `vpmaddubsw`, más un segundo acumulador. En caché pasa de 3,0 a
**10-11 GB/s**, a la par de Q4_K.

De punta a punta hizo falta un modelo que fuera casi todo Q5_K, y no había: se
recuantizó el Qwen 3B a Q5_K con `requantize`. Sale de un Q4_K_M, así que sirve para
medir velocidad y no calidad. Con el motor propio, 6 hilos y tres rondas alternadas:

| | tok/s |
|---|---:|
| con búfer | 5,15-5,43 |
| **fusionado** | **9,03-9,18** |

**1,71×.** Una medición intermedia no mostró nada, y la causa fue el binario de
`measure_generation`, que no se había recompilado: con y sin la variable corría el
mismo código. Queda anotado porque "no cambia nada" era una conclusión a un paso.

**El texto se separa a la palabra 16, y el que se aparta es el camino viejo.** El
kernel suma en otro orden, y con temperatura 0 un empate casi exacto puede ir para
cualquier lado. Para saber cuál de los dos se equivoca se generó con
`COSXAMIX_MATMUL=f32`, que no cuantiza la entrada: da **exactamente** el texto del
kernel nuevo. El test de los kernels fusionados cubre Q5_K, y una mutación —las
máscaras de los dos bits cruzadas— lo hace fallar.

### En los otros lenguajes

Por la regla 3 se escribió en todos (`src/kernels/q5k.rs`, `COSXAMIX_Q5K`). El
ensamblador (`scripts/gen_q5k_asm.py`) y el C prueban además otra forma de armar el
quinto bit: correr `qh` hasta que el bit `j` quede en la posición 4 y aislarlo con un
solo `and 0x10`, dos instrucciones donde los intrínsecos usan tres. Una fila en caché,
con `examples/measure_q5k.rs`:

| | fila de 11.008 | fila de 2.048 |
|---|---:|---:|
| con búfer, antes | 4,0 GB/s | 3,9 GB/s |
| **Rust con AVX2** | **17,0 (4,27×)** | **16,4 (4,19×)** |
| ensamblador | 16,4 (4,10×) | 14,8 (3,78×) |
| C | 15,8 (3,95×) | 14,7 (3,76×) |
| Zig | 3,2 (0,81×) | 3,2 (0,81×) |
| referencia en Rust | 2,5 | 2,5 |

**Gana Rust, y el truco no**: una instrucción menos por sub-bloque no movió nada,
porque el cuello no es la cantidad de operaciones con enteros. El ensamblador queda a
un 4-10% y C a un 7-10%, que es la misma distancia que en Q2_K. **Zig, escrito simple,
pierde contra el búfer** en x86 —suma a 16 bits con `@reduce`, sin `vpmaddubsw`—, y
como el fusionado de Q5_K solo se usa con AVX2, en ARM hoy tampoco se elige: es el
punto de partida para cuando se mida un ARM sin `sdot`.

Las cinco copias pasan el mismo test, y una mutación en el ensamblador —el corrimiento
de un solo sub-bloque, 3 en vez de 2— lo hace fallar.

## 35. Q3_K por hilo: medido por partes, y no queda más sin perder precisión

Q3_K procesa ~10 GB/s por hilo en caché, contra ~14 de Q4_K, y el decode del
Q3_K_M queda un poco más lejos de la RAM que el de Q4_K_M. Antes de tocar el kernel
se midió por partes, que es la lección de §24: `examples/measure_q3k_parts.rs` copia
el kernel y le quita una cosa por vez (las variantes dan resultados incorrectos a
propósito; solo miden).

| sin... | fila de 11.008 | fila de 2.048 |
|---|---:|---:|
| (completo) | 478 ns, 9,9 GB/s | 90 ns, 9,7 GB/s |
| las escalas | **−40%** | **−33%** |
| el tercer bit | −18% | −19% |
| `f32` por grupo | −17% | −17% |
| todo menos cargar | −81% | −86% |

**Las escalas son lo más caro**, y no por lo que parecía. Son una cadena de unas diez
operaciones de las que dependen los ocho grupos, así que se probaron dos formas de
esconder la espera, las dos con el mismo resultado que el kernel:

| | fila de 11.008 | fila de 2.048 |
|---|---:|---:|
| calcular las del bloque siguiente antes | 0,98× | 0,99-1,00× |
| dos pasadas: primero todas, ya repartidas por grupo | 0,73-0,74× | 0,75-0,76× |

**Adelantarlas no cambia nada**: el procesador ya solapaba la cadena por su cuenta, así
que lo que cuestan es trabajo, no espera. Dos pasadas es peor: escribir y releer la
tabla cuesta más que la permutación que ahorra. Lo que de verdad quitaría trabajo son
las escalas enteras, y §24 ya las descartó: 3 a 7 veces más error.

**Doce hilos tampoco**: con Q3_K y Q2_K, que calculan más por byte, un hilo lógico
podría calcular mientras el otro espera a la RAM. Alternando cinco rondas: +1% en
Q3_K, −7% en Q2_K y +5% en Q4_K, en direcciones opuestas. La máquina tenía 0,6 GB
libres y todas las cifras salieron bajas, así que la conclusión es solo que no hay una
ventaja que se vea; el pool sigue en los núcleos físicos.

Queda como está. Con 6 hilos, ~10 GB/s cada uno ya son el doble de lo que la RAM
entrega: el kernel no es lo que limita el decode, y lo que falta hasta el techo se
gana mejor por otro lado, como hizo la precarga.

## 36. Sin candle: imágenes sobre una GEMM propia y el backward escrito a mano

En la 0.11.0 candle salió de todo: el binario, las imágenes, el entrenamiento y
los tests. Lo que se decidió en cada parte, y lo que se midió:

**Las imágenes: una GEMM, no un grafo.** El UNet, CLIP y TAESD son convoluciones,
lineales y atención, y todo eso es una multiplicación de matrices. Así que en vez
de reescribir un grafo de tensores se escribió una GEMM al estilo BLIS
(`kernels/sgemm.rs`: microkernel AVX2+FMA de 6×16, paneles de 96×256×256) que
convierte el f16 de los pesos al empaquetar, y la convolución 3×3 entra como una
fuente que arma las ventanas al empaquetar, sin la matriz im2col en memoria. Llega a
~300 GFLOPS en las convoluciones grandes del UNet.

| 512×512, i5-10400 | candle | propio |
|---|---:|---:|
| UNet | 12,6 s | 5,4 s |
| total | ~16,5 s | 7,2 s |
| pico de memoria | ~4,2 GB | 2,6 GB |

Comparado antes de quitarlo, el UNet da lo de candle hasta el ruido de f32. CLIP no:
4e-3, y es candle el que se aparta: usa la GELU aproximada con tanh y SD 2 pide la
exacta (cambiando la nuestra a tanh, la diferencia bajó a 1,6e-6, y se dejó la exacta).

**El entrenamiento: backward a mano, no un autograd.** Un autograd general es un
grafo, una cinta y un gradiente por operación; acá hay **una** arquitectura (la de
Qwen2 y daiss), así que su vuelta se escribió entera, operación por operación, y cada
gradiente se comprueba contra diferencias finitas en los tests. A cambio de no ser
general, sabe qué no calcular: con la base congelada no hace `dL/dW` ni el gradiente
de las tablas de vocabulario (545 MB por secuencia en el 0,5B), que candle calculaba
igual: era el quinto de los techos de candle en la tabla del README.

| | candle | propio |
|---|---:|---:|
| LoRA, 0,5B, 256 tokens, un paso | ~5,2 s | 2,8 s |
| daiss-mini, bytes, lote 16 × 128 | ~1.215 ms | ~545 ms |

El forward entrenable da contra el Qwen2 de candle en f32 una diferencia de 4e-5
sobre un rango de 31: el mismo modelo. El lote se reparte entre los núcleos por
secuencia, que es lo que con candle había que hacer a mano (`COSXAMIX_PARTES`).

**Los tests: guardar lo que dijo el oráculo.** Lo que se comparaba contra candle
(RoPE, softmax, atención) compara contra sus resultados guardados una vez, con las
mismas tolerancias. Lo que se pierde es poder regenerarlos; lo que no se pierde es lo
que atrapaban, como la convención de RoPE.

## 37. Qwen3 y el primer kernel en Fortran

**Qwen3.** El forward leía `qwen2.*` a fuego. Qwen3 cambia tres cosas, y las
tres se leen del archivo: q, k y v sin sesgo; una RMSNorm por cabeza sobre q y
k antes de RoPE (`attn_q_norm`, `attn_k_norm`); y el ancho de cabeza de
`qwen3.attention.key_length` —128 en el 4B, cuando 2560/32 daría 80—, que
cambia el ancho de q y de la entrada de `attn_output`. Lo demás, igual: el
tokenizador del GGUF declara `gpt2`/`qwen2`, la plantilla es ChatML.

Medido con `compare_models -- --qwen3`, temperatura 0, la máquina libre (la
primera corrida dio 0,9 tok/s con `gnatprove -j0` de Fabianus usando los 12
hilos; de ahí `machine_load`):

| | disco | decode | 40 tokens | aciertos |
|---|---:|---:|---:|---:|
| Qwen2.5-3B Q3_K_M | 1644 MB | 14,1 tok/s | ~3,8 s | 11/15 |
| **Qwen3-4B-Instruct-2507 Q3_K_M** | 1979 MB | 11,0 tok/s | ~4,8 s | **14/15** |

El decode baja lo que pide el tamaño (1979/1644 = 1,20; 14,1/11,0 = 1,28) y
acierta tres más: los lápices, Canberra y la carrera. Los dos fallan la del
tren. Y es Apache-2.0, cuando el 3B es de uso no comercial.

**Fortran.** `kernels/sgemm_micro.f90` es el microkernel de 6 × 16 de la GEMM
en f32, en `bind(C)` y sin runtime. Cuatro líneas de bucle; gfortran 16.1 con
`-O3 -march=x86-64-v3` saca de ahí lo mismo que `micro_avx2` escribe a mano en
40: 2 cargas, 6 difusiones y 12 `vfmadd231ps` por paso, los 12 acumuladores en
registros. Da lo mismo **bit a bit** (test `el_de_fortran_da_lo_mismo_bit_a_bit`)
porque hace las mismas FMA en el mismo orden.

En velocidad, `measure_sgemm` alternando dos rondas de cada uno: empate. La
primera versión devolvía el bloque en un búfer y Rust lo sumaba en C, y perdía
un 4% en el feed-forward (`k` = 320, donde esa vuelta pesa); sumando directo
en C cuando el bloque está entero, el empate es en todo:

| | Rust (intrínsecos) | Fortran |
|---|---:|---:|
| conv 3×3, 320 canales | 24,3-27,2 ms | 24,9-26,5 ms |
| conv 3×3, 1280 canales | 7,2-7,5 ms | 7,3-7,4 ms |
| lineal de atención | 6,1-6,5 ms | 6,2 ms |
| feed-forward GEGLU | 28,7-29,7 ms | 29,2-29,8 ms |

Por eso en x86-64 sigue por defecto el de Rust (`COSXAMIX_SGEMM_MICRO=fortran`
elige el otro) y en ARM64 va el de Fortran: ahí Rust no tiene versión
vectorizada y cae al escalar. El job ARM64 de CI corre `measure_sgemm` sin y
con la feature, en la misma máquina.

Dos cosas que costaron una compilación: el `gfortran` del PATH de esta máquina
es un MinGW 6.3 de 32 bits —por eso `build.rs` busca primero el de MSYS2 y
comprueba `-dumpmachine` contra el target—, y el de MSYS2 llamado desde fuera
de su consola termina con código 1 sin decir nada, porque no encuentra sus DLL
ni su `as`: `build.rs` pone su carpeta primera en el PATH.

## 38. El prefill, de 47 a 57 tok/s, y un binario un 22% más chico

**Dónde estaba el techo.** La tesela del prefill (`tesela_u8_avx2`, 4 × 2)
hacía, por cada trozo de 32 valores y cada par fila × columna, `maddubs`,
`madd`, la conversión a `f32`, un `mul` y una FMA: cinco instrucciones que en
Skylake van todas a los puertos 0 y 1. Eso son ~6,4 productos por ciclo y
núcleo, ~300 GOPS en los 6 núcleos: lo mismo que medía `measure_response`
(286-299 GFLOP/s). El techo no era la cuenta entera sino lo que la rodea.

**La tesela por grupos** (`tesela_u8_grupos_avx2`) suma los cuatro trozos de
un grupo de 128 valores en enteros con dos niveles de `hadd` —que va casi todo
al puerto 5— y convierte, escala y acumula una vez por grupo. Después del
segundo `hadd`, cada carril tiene la suma de un sub-bloque de 16, así que las
escalas de Q3_K y Q6_K (de 16) y las de Q4_K y Q5_K (de 32, repetidas) entran
igual, preparadas en ese orden (`agrupar_escalas`). Las sumas parciales son
enteras: un redondeo por grupo en vez de cuatro, y el error contra el camino
con buffer sigue en 2e-6 a 2e-5.

La forma de la tesela se midió aparte, porque su cuenta de registros es otra
(cada par lleva el acumulador y las dos mitades del grupo): con 4 × 2 el
compilador usaba la pila 27 veces por cada 32 `maddubs`. Dos capas del 3B con
333 filas, dos rondas alternadas:

| tesela por grupos | 4 × 2 | 2 × 2 | **3 × 2** | 2 × 3 |
|---|---:|---:|---:|---:|
| ms | 296-301 | 284-290 | **277-278** | 287-290 |

**El término del desplazamiento** (los formatos con mínimo, y Q3_K y Q6_K
después de correr los pesos a sin signo) se hacía con un producto punto por
fila y columna, `k / sub` valores sin reusar nada: en `ffn_gate` de Q3_K, ~470
millones de FMA. Es una multiplicación de `m × n_bloques` por `n_bloques × n`,
y ahora la hace la GEMM en f32 de una vez: −5% con 333 filas. Con 18 perdía un
25% —empaquetar cuesta más de lo que ahorra con tan pocas filas— y el búfer de
5,6 MB que se pedía y llenaba de ceros en cada multiplicación también se
notaba; desde 64 filas va por la GEMM, por debajo como antes y sin el búfer.

Las dos capas, de punta a punta: **~331-343 ms → ~264-268 ms (−20%)**. Y la
respuesta del bot (`measure_response`, alternando):

| lectura del prompt, 3B Q3_K_M | antes | ahora |
|---|---:|---:|
| 333 tokens, sin caché | 6,75-7,29 s (~47 tok/s) | **5,52-6,13 s (~57 tok/s)** |
| 286 tokens | 5,62-6,18 s | **4,90-5,02 s** |
| 18 tokens, *system* en caché | ~0,58 s | ~0,58 s |

**En C, lo mismo.** `kernels/tile_groups_avx2.c` es la tesela por grupos de
3 × 2 línea por línea, compilada con `zig cc`; da lo mismo bit a bit que la de
Rust y empata en velocidad (260-272 ms las dos, ganando cada una la mitad de
las rondas): las dos pasan por LLVM. Sigue la de Rust; `COSXAMIX_TESELA=c`
elige la otra y `COSXAMIX_TESELA=vieja` la de antes. Fortran no entra en este
kernel: no tiene cómo pedir `vpmaddubsw`, el producto de u8 por i8 sumado en
16 bits, que es todo el kernel.

**Un bug que destapó la medición.** La primera versión pedía el búfer de
escalas agrupadas con `max(1)` sobre el total y no por fila; con la tesela
vieja, el `zip` en paralelo cortaba la cuantización de la entrada en la primera
fila, y `measure_blocked_matmul` mostró una diferencia relativa de 1,0. El
test de bloques no lo veía porque la elección salía de una variable de entorno
que los tests nunca cambiaban; ahora la elección es un parámetro y el test
recorre las dos teselas, con 4, 37 y 70 filas (la última, por la GEMM del
desplazamiento). Reintroducido el bug a propósito, el test falla.

**Más liviano.** Dos features de más:

- `tokio` con `full` compilaba todo tokio; el servidor usa el runtime
  multihilo, la macro, el socket, los canales y el intervalo;
- `tracing-subscriber` con `env-filter` traía el motor de expresiones
  regulares entero (`regex`, `regex-automata`, `regex-syntax`, `matchers`) para
  leer `RUST_LOG`. Ahora el nivel se lee a mano: `error`, `warn`, `info`,
  `debug` o `trace`, y con la forma de `env-filter` el más detallado que
  aparezca.

El binario sin features pasa de **3.416.064 a 2.670.080 bytes (−22%)** y un
build limpio compila **72 crates en vez de 80**. `num_cpus` se queda: contar
núcleos físicos a mano en cada sistema es más código del que ahorra.

## 39. La memoria del motor: RoPE por tanda y SwiGLU en su sitio

`measure_response` ahora dice la memoria **privada** del proceso —lo que el
motor pidió: activaciones, búferes, caché de atención— aparte de la
residente, que suma las páginas del modelo mapeado (esas son del archivo y el
sistema las suelta si le hace falta). Lo lee `machine_load::memoria()`:
`GetProcessMemoryInfo` en Windows, `/proc/self/status` en Linux.

Dos cosas que ocupaban sin hacer falta:

- **La tabla de RoPE de todo el contexto**: `contexto × dim_cabeza/2 × 2`
  valores, 16,8 MB en el 3B (32.768 posiciones) y **134 MB en Qwen3-4B**, que
  declara 262.144. Ahora cada forward calcula las de sus posiciones
  (`ops::frecuencias_rope_desde`), con el mismo ángulo en f64: los mismos
  valores, comprobado contra la tabla entera, y menos de un milisegundo con 333
  tokens, compartido por las 36 capas.
- **SwiGLU a un búfer nuevo por capa**: `t × ffn`, 14,7 MB con 333 tokens en el
  3B, pedidos 36 veces por forward. Ahora va en su sitio sobre `gate`, de a
  tramos de 1024.

| memoria privada | antes | ahora |
|---|---:|---:|
| 3B, con el modelo abierto | 76 MB | 59 MB |
| 3B, pico del primer mensaje (333 tokens) | 189 MB | 159 MB |
| Qwen3-4B, con el modelo abierto | 194 MB | 60 MB |
| Qwen3-4B, pico del primer mensaje | 381 MB | **237 MB** |

Lo que quedaba grande en Qwen3-4B era la caché de atención: 8 cabezas de
clave y valor de 128 son ~294 KB por token en f32, cuatro veces las del 3B; 98
MB con 333 tokens y ~1,2 GB con 4.000. **Ahora va en f16**, la mitad, como en
llama.cpp.

La primera versión pasaba a f32 la caché entera de cada capa en cada token y
el decode del 3B bajó de 12,7-12,9 a 11,9-12,1 tok/s. Mirándolo apareció algo
más grande: la atención se repartía por token, y en el decode hay uno, así que
corría **en un solo hilo** —con 380 tokens de contexto, ~56 millones de FMA
por token del 3B en un núcleo—. Ahora se reparte por token y cabeza, y en el
decode lee la caché en f16 directo, convirtiendo en registros con F16C
(`ops::atencion_f16`); desde 16 tokens por tanda, donde cada clave se lee
muchas veces, la capa pasa a f32 una vez. Los mismos aciertos (11/15 y 14/15),
y:

| | antes | caché f16, atención por cabeza |
|---|---:|---:|
| decode 3B | 12,7-12,9 tok/s | **13,7-14,1 tok/s** |
| decode Qwen3-4B | 8,4 tok/s | **10,7 tok/s** |
| pico privado Qwen3-4B, primer mensaje | 237 MB | **192 MB** |

## 40. Pesos como fórmulas, primer filtro: E8 a 2 bits empata con Q2_K a 2,63

El primer experimento de la etapa 12 del ROADMAP (`examples/measure_lattice.rs`).
Cada grupo de 8 pesos va al punto más cercano de la red E8 dentro de la bola
de norma² ≤ 10 —56.881 puntos, un índice de 16 bits—, con una escala f16 por
bloque de 256: 2,0625 bits por peso. «Girado» es después de una transformada
de Hadamard de 256 con signos al azar fijos (la idea de QuIP#), que al usar el
modelo se aplica también a la entrada.

Se mide sobre **pesos sin cuantizar** (Qwen2.5-0.5B-Instruct en F16): sobre un
modelo que ya viene en Q3_K, cualquier esquema parecido a Q3_K sale
favorecido. Error relativo `‖W − Ŵ‖² / ‖W‖²` en 12 matrices (q, salida de la
atención, gate y down de las capas 0, 12 y 23):

| | Q4_K | Q3_K | Q2_K | E8 | **E8 girado** |
|---|---:|---:|---:|---:|---:|
| bits por peso | 4,5 | 3,44 | 2,63 | 2,06 | **2,06** |
| error medio | 0,0058 | 0,0260 | 0,0957 | 0,1197 | **0,0965** |
| `blk.0.attn_q` (la de valores extremos) | 0,0094 | 0,0383 | 0,1355 | 0,1853 | **0,0955** |

E8 solo pierde; **girado, iguala el error de Q2_K con un 22% menos de bits**,
y deja todas las matrices en el mismo error (0,095-0,098): girados, los pesos
se parecen a una gaussiana y el error deja de depender de los valores
extremos de cada matriz, que es justo donde Q2_K sufre.

Es el primer filtro, no el veredicto: lo que decide es el modelo entero.

**El modelo entero** —que no lo era: ver la corrección en la §42, solo
entraban las `ffn_down`—. `measure_lattice simular` escribe copias del 0,5B en F16
con las 24 matrices de las capas pasadas por cada esquema y de vuelta (los
embeddings, en F16 en todas): el motor las corre tal cual, sin kernel nuevo.
`measure_lattice kl` compara token por token contra el original sobre un
texto en español de 150 tokens, y `compare_models -- --e8` pasa la batería:

| 0,5B | bits por peso | KL media | mismo token más probable | aciertos |
|---|---:|---:|---:|---:|
| F16 | 16 | — | — | 8/15 |
| Q3_K | 3,44 | 0,084 | 84% | 5/15 |
| Q2_K | 2,63 | 0,384 | 67% | 4/15, y se le escapa el portugués |
| **E8 girado** | **2,06** | 0,433 | 71% | **5/15** |

Con un 22% menos de bits que Q2_K, E8 girado acierta como Q3_K y no se le
mezcla otro idioma, aunque tiene algo más de KL y una respuesta degenerada (un
número de 40 cifras). Con 15 preguntas y un modelo tan chico la diferencia es
ruido: lo que se puede decir es que **E8 no es peor que Q2_K con menos
bits**, y que vale el paso siguiente.

El paso siguiente es caro y por eso queda escrito y no hecho: confirmarlo en
el 3B pide el 3B en F16 (6 GB) y un kernel —girar la entrada de a 256 con
Hadamard, y por cada índice de 16 bits los 8 valores del punto: una tabla de
56.881 puntos (455 KB en `i8`, que no entra en L1) o el truco de QuIP#, una
tabla chica de 256 y los signos aparte—. Si se sostiene, el 3B pasaría de 1,64
GB a ~0,8 y el decode, que va al ritmo de la RAM, iría cerca del doble.

## 41. Ada/SPARK: los límites de cada tensor, demostrados

**El hueco.** El lector de GGUF comprobaba con sumas verificadas que cada
tensor cayera dentro del archivo (`Pesos::de`), pero el tamaño salía de
`InfoTensor::elementos()`, que multiplicaba las dimensiones **sin comprobar**.
Con dimensiones absurdas el producto daba la vuelta en release y quedaba
chico: pasaba el chequeo de límites, y después la cantidad de valores no
coincidía con los bytes. Los valores vienen del archivo, o sea de quien lo
escribió.

**La regla** (`gguf::tramo_de_tensor`): elementos = producto de las
dimensiones, bytes = elementos / valores por bloque × bytes por bloque, todo
dentro del archivo y con el offset alineado; con topes que ningún GGUF real
roza —cada dimensión hasta 2^62, cada bloque hasta 2^16 bytes— y que hacen que
ningún producto pase de 126 bits. `Gguf::abrir` la aplica a cada tensor apenas
lo lee, así que un `Gguf` en memoria ya no puede tener tamaños desbordados.

**SPARK** (`ada/src/gguf_bounds.ads`): la misma regla como procedimiento
exportado a C. GNATprove demuestra las **110 obligaciones**: ausencia de
errores de ejecución, y el contrato `(Ok = 1) = Valido (...)` con los
elementos y bytes exactos, donde `Valido` hace las cuentas en aritmética de
127 bits, sin vuelta. Lo que costó:

- el primer contrato podía desbordarse él mismo (`A(D0) · A(D1)` llega a 2^128
  y el tipo ancho llega a 2^127 − 1);
- la segunda versión, con guardas en forma de división, dejaba obligaciones
  no lineales (`X ≤ Tope / Y ⇒ X · Y ≤ Tope`) que los probadores no cerraban;
- con los topes, cada producto entra en 127 bits sin condiciones y el
  contrato es lineal; la última obligación —que el cociente de 64 bits es el
  de 127— la cerraron dos afirmaciones intermedias;
- en el CI, el índice de Alire solo tenía **gnatprove 14.1.1** para Linux, y
  sus probadores no cerraban la equivalencia `(Ok = 1) = Valido (...)` de una
  vez. Se cerró partiéndola en dos implicaciones y afirmando, antes de cada
  salida, `not V` o cada condición de `Valido` por separado. Con eso son **110
  obligaciones**, demostradas con gnatprove 14.1.1 y con 16.1.

La implementación multiplica en 128 bits, que se compila en línea; no hay
divisiones de 128 bits, que pedirían la libgcc. Paquete `Pure`, sin
elaboración, compilado con `-gnatp`: el objeto enlaza con el linker de MSVC.

Con la feature `ada` la regla la decide SPARK; sin ella, Rust, y
`la_regla_de_spark_y_la_de_rust_coinciden` las compara en casos borde
(productos que dan la vuelta en 64 bits, el último byte justo y uno de más,
alineación, más de 4 dimensiones). `examples/check_models.rs` abre los 24 GGUF
de `modelos/` —oficiales, daiss, Chavín, simulados— con las dos reglas: los 24
pasan. El CI tiene un job que demuestra con GNATprove y corre los tests con la
feature. GNAT no compila para Android: ahí rige siempre la regla en Rust.

## 42. E8 con la Hessiana: un tercio de la KL de Q2_K con menos bits

**Primero, una corrección de la §40.** `simular` solo tomaba las matrices con
filas múltiplo de 256, y en el 0,5B (ancho 896) eso deja afuera q, k, v, la
salida de la atención, gate y up: las «24 matrices» eran solo las 24
`ffn_down`. La comparación fue pareja —los tres esquemas pasaron por las
mismas—, pero no era «el modelo entero». Ahora entran las 168: los k-quants
van por bloques de 256 del tensor entero, y E8 gira y escala por tramos de
cada fila de 256 o, si no divide, de 128 (`lattice::bloque_para`: en el 0,5B,
2,125 bits en las filas de 896 y 2,06 en `ffn_down`).

**La fórmula.** Redondear cada grupo al punto más cercano minimiza
`‖w − ŵ‖²`, pero lo que importa es la salida de la capa, `e·H·eᵀ` con
`e = w − ŵ` y `H = XᵀX` sobre entradas reales. Con el Cholesky `H = M Mᵀ`:

```text
e H eᵀ = ‖e M‖²,      (e M)_j = Σ_{i ≥ j} e_i · M_ij
```

Yendo de la última columna a la primera, cuando le toca al grupo `B` ya se
conocen todos los errores que lo afectan (`acc_B`), y lo mejor que puede
hacer es anularlos: `ŵ_B = E8(w_B + c_B)` con `c_B · M_BB = acc_B`. Es la
idea de GPTQ y del LDLQ de QuIP, escrita con el Cholesky de `H` y no con el de
su inversa: no hace falta invertir nada. Las sumas a `acc` de cada bloque
hecho van de una vez por la sgemm. Todo en `src/lattice.rs`, con un Cholesky
por bloques de 64 en paralelo; `forward_observado` deja ver la entrada de
cada matriz sin tocar el camino normal.

**Calibración.** El 0,5B original sobre 8 trozos de 512 tokens (el Quijote en
seis lugares, el README y código): `XᵀX` de cada entrada, en el espacio
girado. Ningún trozo es el texto de la KL ni la batería.

**Resultados**, con las 168 matrices. La KL se mide sobre dos textos: el de
siempre (fotosíntesis y stickers, 150 tokens, de otro tema que la
calibración) y un tramo del Quijote que la calibración no toca (452 tokens,
mismo estilo que parte de ella, así que favorece un poco a las variantes con
Hessiana):

| 0,5B | bits por peso | error de la salida (calibración) | KL fotosíntesis | KL Quijote aparte | KL de los dos |
|---|---:|---:|---:|---:|---:|
| Q3_K | 3,44 | — | **0,577** | **0,449** | **0,481** |
| Q2_K | 2,63 | — | 2,861 | 2,083 | 2,277 |
| E8 girado | ~2,1 | 0,064 | 3,473 | 2,820 | 2,983 |
| E8 + Hessiana (`e8h`) | ~2,1 | 0,0186 | 1,479 | 0,736 | 0,921 |
| … secuencial (`e8hs`) | ~2,1 | 0,0168 | 1,464 | 0,699 | 0,890 |
| … en la métrica (`e8hm`) | ~2,1 | 0,0172 | 1,192 | 0,691 | 0,816 |
| **… las dos (`e8hsm`)** | **~2,1** | **0,0160** | **1,196** | **0,605** | **0,752** |

Las tres fórmulas, una sobre otra:

1. **La Hessiana** compensa el error de cada grupo en los que faltan. Baja el
   error de la salida entre 50% y 92% según la matriz (más en la salida de
   la atención y en `ffn_down`, menos en gate y up), y la KL de 2,98 a 0,92.
2. **Secuencial**: cada capa se calibra con las anteriores ya cuantizadas
   (`Modelo::sustituir`), así que compensa también el error que le llega.
   Para eso las capas van en orden numérico y no en el del archivo (0, 1, 10,
   11...: antes la capa 10 se calibraba antes de cuantizar la 2). Suma poco
   solo, y más junto con la 3.
3. **La métrica**: después de compensar, lo que queda de un grupo es
   `d·G·dᵀ` con `G = M_BB·M_BBᵀ`, y no `‖d‖²`. Se parte del punto más cercano
   y se pasa a un vecino `q + r` (`r`, una de las 240 raíces de E8) mientras
   baje `−2·r·(G·d) + r·G·r`; `r·G·r` no depende de la fila y se calcula una
   vez por grupo de columnas (`lattice::Metrica`). Es lo que más suma en el
   texto de otro tema: de 1,48 a 1,19.

Juntas, **con un 20% menos de bits que Q2_K, un tercio de su KL** (0,75
contra 2,28). No alcanza a Q3_K (0,48), que tiene 1,3 bits más por peso.

- Más calibración no ayuda: con 9.728 tokens en vez de 4.096, `e8h` da 1,53
  contra 1,48 en el texto de siempre, dentro del ruido. El límite no es la
  calibración.
- La batería no distingue: con todas las matrices a ~2 bits el 0,5B saca 0 o
  1 de 15 con cualquier esquema y repite palabras. A este tamaño lo que mide
  es la KL.
- Lo justo: Q2_K acá va sin matriz de importancia, y llama.cpp con `imatrix`
  también usa estadísticas de las entradas (solo la diagonal de `H`). La
  comparación completa pide los k-quants con la misma Hessiana.

**Lo siguiente.** El 3B en F16 (§43: la batería distingue, y E8 pierde); los
k-quants con la misma Hessiana, para la comparación justa; y el kernel.

## 43. E8 en el 3B: la KL baja y las respuestas no

**El modelo.** Qwen2.5-3B-Instruct en F16, que viene partido en dos con
gguf-split; `examples/merge_gguf.rs` lo une en uno (435 tensores, 6,8 GB) sin
tocar los bytes. Entran 252 matrices (36 capas × 7), todas con bloques de 256.

**Lo que hubo que cambiar para que entrara en 16 GB.**

- **La calibración va de a una capa.** Antes cada capa se calibraba pasando
  los trozos por el modelo entero hasta ella, así que la capa 35 costaba 35
  pasadas. Ahora los estados (el residuo de cada trozo antes de la capa que
  toca) se guardan y se pasan capa por capa con `Modelo::embeber` y
  `Modelo::pasar_capa`. Hay una sola capa cuantizada en memoria a la vez. En
  el 0,5B, el mismo resultado al último decimal (KL 0,7520) en 458 s en vez
  de 982. En el 3B, `e8hsm` tardó 2 h 10 min.
- **La KL va de a un modelo.** `measure_lattice kl` alternaba token por token
  entre el original y el cuantizado. Con dos de 6,8 GB no entran a la par, y
  cada token volvía a leer los dos del disco: 150 tokens en 4 horas. Ahora el
  original corre una vez, sus log-probabilidades quedan en memoria (~360 MB),
  y después cada variante sola. Las tres variantes en 28 minutos.

**Resultados.** Misma calibración que en el 0,5B (8 trozos de 512 tokens), y
el error medio de la salida bajó de 0,061 a 0,0138 con la Hessiana.

| 3B | bits por peso | KL fotosíntesis | KL Quijote aparte | KL de los dos | batería |
|---|---:|---:|---:|---:|---:|
| F16 | 16 | — | — | — | **11/15** |
| Q3_K | 3,44 | **0,172** | **0,214** | **0,204** | 7/15 |
| Q2_K | 2,63 | 0,800 | 0,943 | 0,907 | 7/15 |
| E8 + Hessiana, secuencial, métrica (`e8hsm`) | 2,06 | 1,136 | 0,496 | 0,655 | **1/15** |

**Lo que dice, y lo que no.** La KL de los dos textos dice que `e8hsm` le
gana a Q2_K (0,66 contra 0,91). La batería dice lo contrario: 1 de 15 contra
7, con respuestas que suman mal («17 + 25 = 40»), inventan y se van de tema.
Las dos cosas se explican juntas:

1. **La KL a favor sale del Quijote.** La calibración tiene seis tramos del
   Quijote, y el texto «aparte» es otro tramo del mismo libro, con el mismo
   estilo. Ahí `e8hsm` está a la mitad de Q2_K (0,50 contra 0,94). En el texto
   de otro tema está **peor** que Q2_K (1,14 contra 0,80). La Hessiana
   compensa el error en las direcciones que la calibración usa, y en las que
   no usa lo deja como esté. En el 0,5B la §42 ya avisaba que el Quijote
   «favorece un poco». En el 3B favorece mucho.
2. **La batería es otro reparto.** Preguntas con la plantilla de chat,
   cuentas y respuestas cortas, y nada de eso está en la calibración.
3. **La KL mide un paso.** Cada token se predice con el texto correcto
   delante. Al generar, el error de un token entra en el siguiente, y a 2
   bits eso se acumula.

**Conclusión.** A 2,06 bits, `e8hsm` **no sirve todavía en el 3B**: Q2_K, con
0,6 bits más y sin calibración, sostiene 7 respuestas y E8 una. Lo de la §42
(«un tercio de la KL de Q2_K») vale para el 0,5B y para texto parecido a la
calibración, no en general. Para la KL de acá en adelante cuenta sobre todo el
texto de otro tema, y la batería decide.

**Lo siguiente**, en este orden:

1. **Calibración variada y en formato de chat**: conversaciones con la
   plantilla, cuentas, código y varios idiomas, y ninguna pregunta de la
   batería. Es lo más barato y apunta a la causa 1 y 2.
2. **E8 residual a ~3 bits**: un segundo E8 sobre lo que deja el primero, para
   compararlo con Q3_K, que en el 3B pierde 4 respuestas de 11 (y a veces
   contesta en portugués).
3. **Los k-quants con la misma Hessiana**, para la comparación justa.

## 44. Calibrar con chat: de 1/15 a 5/15

**La idea.** La §43 encontró que la Hessiana compensa el error en las
direcciones que la calibración usa, y que la calibración era prosa (Quijote,
README, código), sin una sola conversación. La batería pregunta con la
plantilla de chat. Así que el modelo arma su propia calibración: el 3B en F16
contesta 48 preguntas variadas (`measure_lattice conversar`, lista en
`CONVERSACIONES`), con la plantilla, a temperatura 0,7 y semilla fija.

- Cuentas, formato pedido (JSON, listas, una línea, mayúsculas), código
  (Python, Rust, SQL), conocimiento, razonamiento, charla, escritura y
  traducción, en español, inglés y portugués.
- **Ninguna pregunta es de la batería ni se le parece de cerca**: si la
  calibración contuviera las preguntas, el acierto no diría nada.
- 6.287 tokens generados, 8.245 con la plantilla, en 47 minutos.
  `modelos/corpus/chat-3b.txt`, que se usa con `COSXAMIX_CHAT`: la mitad de
  los trozos sale de ahí y la otra mitad del texto de antes.

**Resultados**, con 12 trozos de 512 (6 de chat y 6 de texto):

| 3B | bits por peso | KL fotosíntesis | KL Quijote aparte | KL de los dos | batería |
|---|---:|---:|---:|---:|---:|
| F16 | 16 | — | — | — | **11/15** |
| Q3_K | 3,44 | **0,172** | **0,214** | **0,204** | 7/15 |
| Q2_K | 2,63 | 0,800 | 0,943 | 0,907 | 7/15 |
| `e8hsm`, calibrado con prosa (§43) | 2,06 | 1,136 | 0,496 | 0,655 | 1/15 |
| **`e8hsm`, calibrado con chat** | **2,06** | **0,787** | **0,492** | **0,565** | **5/15** |

- **La KL del texto de otro tema baja un 31%** (1,14 a 0,79) y queda, por
  primera vez, por debajo de Q2_K (0,80) con 0,57 bits menos por peso. La del
  Quijote no se mueve (0,50 a 0,49): la mitad de texto que quedó alcanza.
- **La batería sube de 1 a 5 de 15.** Ya suma bien («17 + 25 = 42»), contesta
  sí o no cuando se le pide y razona la carrera. Todavía falla en
  conocimiento (Australia, 1969, 206) y en la negación.
- El error medio de la salida es mayor (0,0163 contra 0,0138), pero no se
  puede comparar: cada uno se mide sobre su propia calibración, y el chat es
  más variado que la prosa, así que cuesta más compensarlo.
- Una salvedad: además del contenido cambió la cantidad (12 trozos contra
  8). En el 0,5B, más trozos del mismo texto no ayudaron (§42), así que la
  mejora se atribuye al chat, pero no quedó aislada.
- Con la máquina libre, `e8hsm` del 3B tarda **58 minutos**. Las 2 h 10 min
  de la §43 fueron con GNATprove de otro proyecto corriendo a la par.

**Dónde queda.** Con la calibración correcta E8 a 2,06 bits ya le gana a
Q2_K en la KL de otro tema, pero no en la batería (5 contra 7). Falta poco y
falta algo que la calibración sola no da.

**Lo siguiente:**

1. **E8 residual a ~3 bits** contra Q3_K: es el formato que usaría el bot, y
   Q3_K pierde 4 de 11 respuestas en el 3B.
2. **Los k-quants con la misma Hessiana**, para saber cuánto de la mejora es
   E8 y cuánto es la calibración.
3. Más conversaciones generadas y más trozos, cuando haya tiempo de máquina.

## 45. Compilar para probar: 5 segundos en vez de 29

El perfil `release` tiene `lto = true` y `codegen-units = 1`: LLVM optimiza
el programa entero de una vez y en un hilo. Es lo que se publica, pero en
cada prueba se pagaba casi medio minuto. El perfil **`probar`** hereda de
`release` sin LTO, con 16 unidades en paralelo y compilación incremental:

```text
cargo build --profile probar --example measure_lattice
```

Recompilar `measure_lattice` tras tocar una línea, con la máquina libre:

| perfil | tras tocar `src/lattice.rs` | tras tocar el ejemplo |
|---|---:|---:|
| `release` | 29,2 s | 29,1 s |
| `probar` | **5,2 s** | **5,2 s** |

Y lo que importa, que corra igual: la KL del 0,5B (602 tokens, dos modelos en
F16), alternando los dos binarios, da el mismo resultado al último decimal en
**88,8 s con `release` y 89,0 s con `probar`**. La primera pasada de
`release` tardó 142 s porque los modelos todavía no estaban en la caché del
disco, y no cuenta.

Lo medido es el camino de F16. Los kernels de los k-quants no pasaron por
esta prueba, y por eso el binario que se publica sigue saliendo de `release`.
Para medir velocidad del motor, también `release`.

Free Pascal compila más rápido todavía porque hace una pasada y optimiza
poco. Rust tiene además que generar una copia por cada tipo concreto y pasar
todo por LLVM. Lo que se puede ganar sin tocar el código ya está ganado. Lo
que sigue, si hace falta, es un enlazador más rápido (`rust-lld`), sin medir
todavía.

## 46. E8 residual: la inteligencia del F16 con 4,125 bits

**La meta cambió.** A 2 bits E8 llega a 5/15 contra 11/15 del F16 (§44).
Ganarle a Q2_K no sirve si el modelo pierde la mitad de lo que sabe: lo que
se busca es **la inteligencia del F16 con la menor cantidad de bits**.

**La fórmula.** Cada grupo de 8 pesos es la suma de dos puntos de E8, cada
uno con su escala por bloque:

```text
ŵ = s₁ · q₁ + s₂ · q₂,      q₁ = E8(t / s₁),   q₂ = E8_bola(t − s₁·q₁) / s₂
```

con `t` el objetivo ya compensado por la Hessiana (§42). Las dos etapas van
en la métrica de la Hessiana, y `s₂` se elige sobre lo que deja la primera
de los objetivos del bloque. Dos tamaños para la segunda etapa
(`lattice::e8_con_hessiana`, argumento `residuo`):

- **En las raíces** (`e8r3hsm`): el cero y las 240 raíces, norma² ≤ 2, 241
  puntos en 8 bits. 16 + 8 bits por grupo más dos escalas f16 por bloque
  de 256: **3,125 bits por peso**. El punto más cercano es exacto y sin
  recorrer las 241: `‖x − r‖² = ‖x‖² − 2·x·r + 2`, gana la raíz de mayor
  `x·r` y solo si pasa de 1 le gana al cero; entre las `±eᵢ ± eⱼ` la mayor
  toma las dos coordenadas de más `|x|`, y entre las `(±½)⁸`, los signos de
  `x` con el de menor `|x|` dado vuelta si los negativos quedan impares
  (`lattice::raiz_mas_cercana`; un test la compara con la búsqueda en 2.000
  casos).
- **Doble** (`e8r4hsm`): la segunda etapa en la bola grande, 16 + 16 bits:
  **4,125 bits por peso**.

**0,5B** (calibración de prosa, 8 trozos):

| 0,5B | bits por peso | error de la salida | KL fotosíntesis | KL Quijote aparte | KL de los dos |
|---|---:|---:|---:|---:|---:|
| Q3_K | 3,44 | — | 0,577 | 0,449 | 0,481 |
| **E8 residual en las raíces** | **3,125** | 0,0051 | **0,318** | **0,174** | **0,210** |
| Q4_K | 4,5 | — | 0,111 | 0,104 | 0,106 |
| **E8 residual doble** | **4,125** | 0,0015 | **0,090** | **0,055** | **0,064** |

**3B** (calibración con chat de la §44, 12 trozos), contra el F16:

| 3B | bits por peso | error de la salida | KL fotosíntesis | KL Quijote aparte | KL de los dos | batería |
|---|---:|---:|---:|---:|---:|---:|
| F16 | 16 | — | — | — | — | **11/15** |
| Q2_K | 2,63 | — | 0,800 | 0,943 | 0,907 | 7/15 |
| E8 en una etapa (§44) | 2,06 | 0,0163 | 0,787 | 0,492 | 0,565 | 5/15 |
| Q3_K | 3,44 | — | 0,172 | 0,214 | 0,204 | 7/15 |
| **E8 residual en las raíces** | **3,125** | 0,0049 | **0,143** | **0,145** | **0,144** | **9/15** |
| Q4_K | 4,5 | — | **0,026** | **0,045** | **0,040** | 10/15 |
| **E8 residual doble** | **4,125** | 0,0015 | 0,036 | 0,046 | 0,043 | **11/15** |

- **A ~3 bits, E8 residual le gana a Q3_K en todo**: 9% menos bits, 29% menos
  KL y **9 respuestas contra 7**.
- **A ~4 bits, E8 residual doble saca lo mismo que el F16, 11/15**, con 8%
  menos bits que Q4_K, que saca 10. En KL empatan (0,043 contra 0,040), y en
  el texto de otro tema Q4_K está algo mejor (0,026 contra 0,036): en el 3B a
  4 bits la ventaja de E8 es de bits, no de KL.
- No son las mismas respuestas del F16: el F16 falla los lápices, el tren,
  la cuenta de 100 − 37 y el animal; E8 doble falla los lápices, el tren, la
  cuenta y el barco, y acierta el animal. 15 preguntas tienen ruido de una o
  dos; «igual al F16» quiere decir que no se ve pérdida con esta batería.
- Los k-quants van **sin** Hessiana ni `imatrix`. Con ella también mejoran, y
  la comparación justa queda pendiente.
- Tiempo, con la máquina libre: `e8r3hsm` 2 h 1 min y `e8r4hsm` 1 h 45 min
  en el 3B (la métrica corre en las dos etapas); 6 a 7 min en el 0,5B.

**Lo que significa.** Q4_K_M, el formato del bot hoy, anda en ~4,8 bits por
peso. E8 residual doble a 4,125 sería un **14% menos de disco y de RAM**, y
como el decode va al ritmo de la RAM, hasta un 14% más rápido, sin perder
respuestas. Para eso falta el kernel: hoy esto es una simulación (los pesos
vuelven a F16), y el kernel de E8 tiene que leer dos índices de 16 bits por
grupo y sumar dos puntos sin perder lo que se gana en bytes.

**Lo siguiente:**

1. **El kernel de E8 residual**, con el formato en el GGUF (dos índices por
   grupo, dos escalas por bloque), y medir velocidad contra Q4_K.
2. **Los k-quants con la misma Hessiana**, para la comparación justa.
3. Una segunda etapa intermedia (la bola de norma² ≤ 4, 2.401 puntos en 12
   bits: 3,625 bits por peso) para ver si llega a 11/15 con menos.

## 47. El kernel de E8: lee a la mitad de velocidad que Q4_K

**La pregunta.** E8 residual doble son 4 bytes por grupo de 8 pesos contra
los 4,5 de Q4_K. Si el decode va al ritmo de la RAM, eso es un 8% más
rápido, pero solo si armar los dos puntos de cada grupo cuesta menos que
leer esos bytes. `examples/measure_e8_kernel.rs` lo mide en la forma más
grande del 3B (2048 → 11008), con pesos al azar del tamaño de verdad, en el
decode (una fila de entrada), con la máquina libre:

Dos mediciones: en caliente (una matriz, 12,7 MB, que se queda casi entera
en los 12 MB de L3) y en frío (`COSXAMIX_FRIO=1`: ocho matrices distintas
seguidas, 100 MB, así que los pesos vienen de la RAM como en el decode de
verdad). La de frío es la que cuenta:

| kernel | caliente, ms | frío, ms | frío, GB/s | contra Q4_K en frío |
|---|---:|---:|---:|---:|
| Q4_K (`matmul_i8_fusionado`, el del motor) | **0,37** | **0,45** | 28,0 | 1 |
| E8 doble en f32, diccionario entero (455 KB) | 1,19 | 1,15 | 10,1 | 0,39x |
| E8 doble en f32, índices al azar | 1,28 | 1,23 | — | 0,37x |
| E8 doble en f32, patrón (9 bits, 4 KB en L1) y signos | 1,05 | 0,92 | — | 0,49x |
| E8 doble en enteros (`vpsignb` + `vpmaddubsw`) | 0,85 | 0,93 | 12,5 | 0,48x |

- **El diccionario no es el problema.** Con todo en L1 (patrón y signos)
  da casi lo mismo que con los 455 KB, que no entran en los 256 KB de L2. Y
  los índices de verdad no se concentran cerca del origen (el 4% cae en los
  241 puntos más cortos), así que tampoco ayudan a la caché.
- **El problema es armar los puntos.** Q4_K saca 32 pesos de 16 bytes
  contiguos con dos instrucciones. E8 tiene que traer, por cada 32 pesos y
  cada etapa, cuatro puntos de 8 bytes de cuatro lugares distintos y
  juntarlos en un registro. En f32 además los convierte uno por uno.
- **En enteros** la entrada girada va en i8 con una escala por bloque de
  256, el signo de la entrada pasa a los pesos con `vpsignb`, y los
  productos suman en i16 todo el bloque (8 tramos de a lo sumo 1.524, entran)
  antes de pasar a f32. Gana 1,24x sobre la de f32 en frío. El error que
  agrega la entrada en i8 es 0,7% de la salida, del orden del de Q4_K, que
  también la pasa a i8.
- Una primera versión de la medición en frío dividía los bytes por las ocho
  matrices pero no los tiempos, y daba Q4_K a 3,3 GB/s. Corregido: 28 GB/s,
  lo que da la RAM (§33).

**Conclusión.** Con el mejor de los dos, E8 residual ganaría un 8% en bytes
y leería a la mitad de velocidad que Q4_K en el decode. No se integra al formato hasta que el
kernel no pierda contra Q4_K. Caminos, del más barato al más caro:

1. ~~El kernel en enteros~~: hecho, 0,48x. No alcanza solo.
2. **Tablas por grupo** (la idea de LUT-GEMM): con la segunda etapa en las
   raíces (`e8r3`), los 241 productos `x·r` de cada grupo de la entrada se
   calculan una vez por matmul y cada fila los lee con un índice. Para la
   primera etapa haría falta un diccionario que se parta en mitades de 4.
3. **Donde el armado se reparte**: el prefill y la decodificación
   especulativa, que verifican varios tokens con los mismos pesos. Ahí cada
   punto armado sirve para muchas filas.

## 48. La especulativa, otra vez: verificar ya es barato, falta un borrador barato

ROADMAP §5 dejó dos condiciones para volver a la especulativa, y pidió
medirlas antes de escribir código. Las dos mitades de la cuenta, con el 3B
en Q3_K_M (el del bot) y la máquina libre:

**Cuánto cuesta verificar** (`examples/measure_verify_cost.rs`: el forward
de K tokens nuevos con 200 en caché, mediana de 9):

| K posiciones | ms | contra 1 | aceptación para empatar con K−1 borradores gratis |
|---:|---:|---:|---:|
| 1 | 69,7 | 1,00x | — |
| 2 | 89,7 | 1,29x | 29% |
| 3 | 111,5 | 1,60x | 42% |
| 4 | 135,5 | 1,94x | 52% |
| 5 | 215,2 | 3,09x | 76% |
| 6 | 242,5 | 3,48x | 77% |
| 8 | 292,4 | 4,20x | 80% |

La estimación de la §5 (verificar 4 cuesta «al menos ~1,5 tokens», y con el
borrador ~2,5-2,7) era pesimista en lo primero y la medición la mejora: 4
posiciones cuestan 1,94. El salto de 4 a 5 es `matmul_auto`: en Q3_K el
kernel fusionado va hasta 4 filas, y de 5 en adelante el camino general.
Falta medir la capa de salida en las K posiciones, que verificar necesita y
`forward` no hace.

**Cuánto acierta un borrador** (`examples/measure_draft_acceptance.rs`, sobre
las 6.380 posiciones de las respuestas de las 48 conversaciones de la §44;
acertar es coincidir con el máximo de los logits del 3B):

| borrador | encuentra | acierta cuando encuentra | acierta en total | costo por token |
|---|---:|---:|---:|---:|
| n-gramas del mismo texto (3 tokens, si no 2) | 29% | 57% | 16% | ~0 |
| Qwen2.5-0.5B Q4_K_M | 100% | 76% | **76%** | 40,3 ms = **0,58** del 3B |

- **El 0,5B acierta mucho más que lo que decía la §10** (28-50%): aquello se
  midió contra el texto muestreado, y lo que importa con verificación voraz
  es el máximo del grande.
- **Pero cuesta demasiado.** Un token del 0,5B son 40 ms contra 70 del 3B: 6
  veces menos parámetros y solo 1,7 veces más rápido. El 0,5B no va al ritmo
  de la RAM (0,4 GB en 40 ms son 10 GB/s): pesan el sincronizar los hilos
  en matrices chicas y la capa de salida de 151.936 tokens, el 27% de sus
  parámetros.

**La cuenta** (aceptación independiente por token, `a`; cada ronda avanza
`(1 − a^(K+1)) / (1 − a)` y cuesta `K · borrador + verificar(K + 1)`):

| borrador | K | avance | costo | velocidad |
|---|---:|---:|---:|---:|
| 0,5B (a = 0,76, 0,58) | 1 | 1,76 | 1,87 | **0,94x** |
| 0,5B | 2 | 2,34 | 2,76 | 0,85x |
| n-gramas, solo cuando encuentran (29%, a = 0,57) | 1 | — | — | ~1,05x en total |
| uno que cueste 0,10 y acierte el 76% | 1 | 1,76 | 1,39 | 1,27x |
| uno que cueste 0,10 y acierte el 76% | 2 | 2,34 | 1,80 | **1,30x** |
| uno que cueste 0,05 y acierte el 60% | 2 | 1,96 | 1,70 | 1,15x |

**Conclusión.** Verificar ya no es el problema. El 0,5B como borrador pierde
(0,94x), los n-gramas solos dan ~5%, y lo que haría ganar 1,3x es un
borrador que cueste **un décimo** del 3B y acierte como el 0,5B. Eso es
crear uno:

1. **Un daiss borrador con el vocabulario de Qwen**, entrenado sobre lo que
   escribe el 3B (destilación: aprender su máximo, no el texto). Chico y
   con pocas capas. El riesgo es la capa de salida: 151.936 × 512 son 78 M
   de parámetros solo ahí. Por eso:
2. **Salida recortada**: el borrador solo propone entre los ~8.000 tokens que
   el 3B usa en las conversaciones (cuando el 3B elige otro, el borrador
   falla y la verificación lo corrige, sin error).
3. Antes, lo barato: **el 0,5B con la salida recortada** a esos tokens, para
   saber cuánto del costo se va ahí; y subir el tope del fusionado de Q3_K de
   4 filas, que haría K = 5 a 8 más baratos.

## 49. Q5_0 y Q8_0 fusionados: el 0,5B al doble, y la salida no se recorta

El paso 3 de la §48 era medir cuánto del token del 0,5B se va en la capa de
salida (`examples/measure_output_cost.rs`). Se va poco: **6,4 de 43,2 ms, el
15%**. Recortada a 8.000 filas, el token quedaba en 0,86x: no alcanzaba.

Lo que sí explicaba el costo apareció al pasar el 0,5B por
`examples/measure_decode.rs`. **Casi todas sus matrices están en Q5_0**: su
ancho, 896, no es múltiplo de 256, así que el Q4_K_M de llama.cpp no puede
usar k-quants y cae a Q5_0. Y Q5_0 no tenía kernel fusionado: iba por el
camino con buffer, que desempaqueta cada fila a `i8` antes de multiplicar.

| formato | matrices | MB | antes | ahora |
|---|---:|---:|---:|---:|
| Q5_0 896→4864 (gate, up) | 48 | 144 | 30,8 ms, 4,7 GB/s | **7,8 ms, 18,4 GB/s** |
| Q5_0 896→896 (q, salida de atención) | 48 | 26 | 7,6 ms, 3,5 GB/s | 2,8 ms, 9,5 GB/s |
| Q8_0 salida | 1 | 145 | 7,1 ms, 20,4 GB/s | 5,7 ms, 25,3 GB/s |
| **un forward de un token** | | | **41,6 ms** | **20,1 ms (2,07x)** |

Los kernels (`kernels::dot_q5_0_i8` y `dot_q8_0_i8`, con referencia escalar
y AVX2) van de a bloques de 32, como la entrada:

- **Q5_0**: los 16 bytes de nibbles a un registro —bajos en la mitad baja,
  altos en la alta, que es el orden de los valores—; los 32 bits de `qh`
  repartidos a un byte por valor con un `vpshufb` y una máscara
  `1, 2, 4… 128`; `vpmaddubsw` sobre `u` de 0 a 31, sin signo, y el −16
  afuera con la suma de la entrada.
- **Q8_0**: `vpmaddubsw` sobre `|w|` con el signo de `w` pasado a la entrada.

Dan lo mismo que el camino con buffer (test con el ancho 896, una y tres
filas). `COSXAMIX_SIN_Q50_FUSIONADO` los apaga para comparar. Valen para
todo lo que esté en Q8_0 o Q5_0: los daiss en Q8_0 también. El 3B, el 1,5B
y Qwen3-4B tienen anchos múltiplos de 256 y no cambian.

**La salida recortada, ahora sí medida del todo.** Con el cuerpo al doble,
la salida pasó a ser el 29% del token, y recortarla baja el costo. Pero
también baja lo que acierta: si el 3B elige un token de afuera, el borrador
falla. Sobre las mismas 6.380 posiciones de la §48:

| filas de la salida | token del 0,5B | contra el 3B | acierta | velocidad, K = 1 | K = 2 |
|---:|---:|---:|---:|---:|---:|
| 8.000 | 15,1 ms | 0,22 | 57,7% | 1,05x | 0,94x |
| 16.000 | 15,3 ms | 0,22 | 62,6% | 1,08x | 0,99x |
| 32.000 | 15,9 ms | 0,23 | 66,7% | 1,10x | 1,03x |
| 64.000 | 17,2 ms | 0,25 | 72,4% | 1,12x | 1,07x |
| 151.936 (entera) | 20,6 ms | 0,30 | 75,5% | **1,11x** | 1,06x |

(Recortar es quedarse con los primeros N ids: en el BPE de Qwen siguen el
orden de las fusiones. Las respuestas del 3B tienen el 29% de sus tokens por
encima de 8.000.) **El recorte no paga**: lo que ahorra en costo lo pierde
en aciertos. Lo que cambió el resultado fue el kernel: **el 0,5B entero
como borrador pasó de 0,94x a 1,11x** en la cuenta.

**Lo que queda.** Ahora el costo de la ronda lo pone la verificación:
verificar 2 posiciones cuesta 1,29 tokens del 3B, y con K = 1 eso es el 81%
de la ronda. Una cuenta no es una medición: falta escribir la especulativa
con K = 1 y el 0,5B, y medirla de punta a punta. Y para pasar de 1,1x, que
verificar 2 cueste menos (el 3B en Q3_K no está limitado por la RAM con 2
filas) o un borrador que acierte como el 0,5B y cueste menos: el daiss
destilado del 3B sigue en pie, sin recortar la salida.

## 50. La especulativa, escrita y medida: exacta, y 1,03x

`Modelo::generar_especulativo` (en voraz): el borrador propone `k` tokens y
el modelo los verifica en **un** forward de `k + 1` posiciones
(`Modelo::forward_ultimos`, que devuelve los logits de las últimas `n`). Se
acepta el prefijo que coincide con su máximo, más el token que él elige
donde deja de coincidir, y las dos cachés se recortan a lo confirmado. El
borrador decide cuántos tokens se confirman por forward, nunca cuáles: la
respuesta tiene que ser la del voraz, token por token.

`examples/measure_speculative.rs`: 12 prompts nuevos (es, en, pt; no los de
la calibración), hasta 128 tokens, el 3B Q3_K_M solo y con el 0,5B Q4_K_M
de borrador, alternados prompt por prompt, con la máquina libre.

**La primera corrida dio 1,00x.** Por partes, con `k = 1`: el borrador 29,9
ms por ronda y verificar 94. Las dos cosas tenían la misma causa: el
fusionado desempaquetaba cada fila de pesos **una vez por fila de entrada**,
así que 2 tokens pagaban el doble de desempaquetado para los mismos bytes.
Medido con `measure_verify_cost` (ahora con `COSXAMIX_TODAS=1`, la capa de
salida en todas las posiciones, que es lo que verificar pide):

| posiciones | 3B antes | 3B con varias filas | 0,5B antes | 0,5B con varias filas |
|---:|---:|---:|---:|---:|
| 2 | 1,34x | **1,20x** | 1,47x | 1,42x |
| 3 | 1,62x | 1,40x | 2,20x | 1,63x |
| 4 | 1,96x | 1,63x | 2,50x | 1,83x |
| 5 | 3,25x | 2,07x | 3,85x | — |
| 8 | 4,41x | 2,96x | — | — |

Los kernels de varias filas (`kernels::dot_varias_i8`: Q3_K, Q6_K, Q5_0 y
Q8_0 en AVX2, de a 4 entradas) desempaquetan cada grupo una vez y lo
multiplican contra todas. Con ellos el fusionado gana hasta 8 filas en esos
formatos (antes, hasta 4): 5 posiciones del 3B bajan de 238 a 145 ms.
`COSXAMIX_SIN_VARIAS_FILAS` los apaga; `COSXAMIX_TOPE_FUSION` mueve el tope.

**Tienen que dar lo mismo bit a bit.** La primera versión sumaba con un
acumulador por fila y el de una fila alterna dos: los logits se movían en la
sexta cifra y, donde los dos primeros casi empatan, la especulativa elegía
otro token que el voraz — **27 de 36 respuestas distintas**, desde el token
12 al 68. Con el mismo orden de sumas, 0 de 36, y el test lo exige con
`assert_eq!`.

**El resultado**, con la salida idéntica en las 36 corridas:

| | tok/s | contra el 3B solo | acepta | borrador por ronda | verificar por ronda |
|---|---:|---:|---:|---:|---:|
| 3B solo | 12,99 | 1,00x | — | — | — |
| k = 1 | 13,39 | **1,03x** | 69,8% | 26,9 ms | 87,0 ms |
| k = 2 | 13,22 | 1,02x | 59,9% | 46,1 ms | 103,5 ms |
| k = 3 | 12,26 | 0,94x | 51,6% | 65,0 ms | 123,0 ms |

(Los tok/s incluyen el prefill, unos 0,86 s por prompt en los dos.)

La cuenta de la §49 daba 1,11x con la aceptación de las conversaciones
(75,5%) y el borrador a 20 ms. En prompts nuevos acierta el 70%, y el
borrador cuesta 26,9 ms por ronda porque cuando acepta todo —el 70% de las
rondas— la siguiente le pasa 2 tokens, y 2 tokens del 0,5B cuestan 1,42x.

**Conclusión.** Ya está escrita y es exacta, pero con el 0,5B el 3% no paga
los ~400 MB de RAM que el borrador ocupa: **no se activa por defecto**. En
esta máquina el 3B ya va cerca del techo de la RAM y verificar 2 posiciones
cuesta 1,20, así que la palanca es el borrador: uno de 0,1 del costo que
acierte el 70% daría 1,70 / 1,30 = **1,31x** con `k = 1`. Es el daiss
destilado del 3B de la §48, ahora con la verificación hecha y medida.

## 51. El borrador de n-gramas: 1,04x sin un byte más

El daiss destilado de la §50 se dejó para después, con la cuenta hecha:
con el vocabulario de Qwen, la capa de salida de entrenamiento son 151.936
logits por posición —unos 500 GFLOP por paso de 16 × 128, del orden de 10 s
en esta CPU—, y etiquetar texto con el 3B va a ~57 tok/s. Con unas horas,
un modelo chico acertaría quizá el 40-50%: ~1,1x.

Antes, lo que no cuesta nada: `Modelo::generar_con_ngramas`. Si el final del
texto (3 tokens, si no 2) ya apareció antes —en el prompt o en lo
generado—, se proponen los que lo siguieron (`forward::proponer_ngrama`) y
se verifican como en la §50; si no, un token del voraz común. Sin otro
modelo y sin RAM extra.

`measure_speculative` con `COSXAMIX_BORRADOR=ngramas`, los 12 prompts de la
§50 y 4 que piden reescribir un texto dado (corregir la ortografía, pasar
código de JavaScript a Python, otro tono, una receta a lista):

| k | tok/s | contra el 3B solo | acepta | rondas con borrador | tokens sin él |
|---:|---:|---:|---:|---:|---:|
| — | 11,38 | 1,00x | — | — | — |
| 1 | 11,87 | **1,04x** | 51,2% | 211 | 1.344 |
| 2 | 11,85 | 1,04x | 38,4% | 181 | 1.344 |
| 3 | 11,69 | 1,03x | 30,3% | 167 | 1.344 |

Por prompt, los de reescribir con `k = 1`: 1,12x, 1,06x, 1,13x y 1,09x (en
una corrida anterior, igual). En las respuestas libres los n-gramas
encuentran poco: el 13% de las posiciones.

**Un borrador de 7 no era exacto.** Con `k = 7` (8 filas), 8 de 16
respuestas se desviaron: las matrices Q5_K del Q3_K_M tienen el tope del
fusionado en 4 filas y desde 5 iban al camino con buffer, que suma en otro
orden. Hasta 4 filas todos los formatos van por el kernel de una fila (o el
de varias, igual bit a bit), así que `forward::MAX_BORRADOR` es **3**, para
los n-gramas y para el modelo borrador. Con 7 tampoco ganaba: 0,95x.

**Lo que falta para el bot.** El motor genera con temperatura
(`engine_own`, `Muestreador::nuevo(42, temperatura, 0.9)`), y esto es en
voraz. La versión con muestreo acepta el token propuesto con su
probabilidad `p` bajo la distribución ya con temperatura y top-p, y si lo
rechaza muestrea del resto renormalizado: la distribución de la respuesta
queda igual. Con un borrador de un token fijo es la regla de la
especulativa con muestreo sin cambios. La ganancia esperada es del orden de
esta, 4-5%, y más al reescribir.

## 52. Los n-gramas en el motor, con muestreo

El motor genera con temperatura y top-p (`engine_own`), y la §51 era en
voraz. `Muestreador::elegir_con_borrador(logits, propuesto)` es la regla de
la especulativa con muestreo para un borrador que propone un token fijo:
sobre el mismo núcleo que usa `elegir`, se acepta el propuesto con su
probabilidad `p`, y si se rechaza se muestrea del resto renormalizado. El
propuesto sale con `p` y cualquier otro `x` con `(1 − p) · p(x) / (1 − p) =
p(x)`: **la distribución de la respuesta es la de siempre**. El test
`con_borrador_la_distribucion_no_cambia` lo comprueba con 40.000 muestras,
proponiendo el más probable, uno del medio y uno fuera del núcleo. Las
respuestas no son las mismas token a token —el azar se usa en otro orden—;
en voraz, sí.

`Modelo::continuar_con_ngramas` es lo de la §51 desde un prefill ya hecho
(el motor lo hace con la caché de la sesión), parando en cualquiera de
varios tokens (`fin_turno` y `eos`), y dejando la caché con lo que de verdad
se devolvió si se corta a mitad de un borrador. El motor lo usa por defecto
con un borrador de 1; `COSXAMIX_SIN_NGRAMAS` vuelve al bucle de a uno, y
`COSXAMIX_VER_NGRAMAS` imprime cómo le fue al borrador en cada respuesta.

**Con temperatura 0,7 y top-p 0,9** (`measure_speculative`,
`COSXAMIX_TEMPERATURA=0.7`), los 16 prompts:

| | tok/s | contra el 3B solo | acepta |
|---|---:|---:|---:|
| 3B solo | 11,83 | 1,00x | — |
| k = 1 | 12,17 | **1,03x** | 53,5% |
| k = 2 | 12,26 | 1,04x | 40,1% |

En otra corrida sin el filtro de abajo, 1,04x con `k = 1`. **La batería del
3B da las mismas 15 respuestas con y sin n-gramas** (11/15, en voraz).

**Un 6% «más lento» que era la medición.** `measure_generation` dio 12,9
tok/s con n-gramas contra 14,0 sin, tres veces alternado. Pero medía con
«Hola.» —no con el prompt que se le pasaba— y restaba un pedido de 1 token a
uno de 19 que termina solo: el bucle de a uno hacía un forward de más al
parar por el máximo (el de 1 token) y el de n-gramas no, así que la resta no
se cancelaba. Por token, 71,0 ms con n-gramas y 71,4 sin. Con el prompt de
verdad («Explica la gravedad.», 96 tokens, los dos parando por el máximo;
`COSXAMIX_PROMPT_VELOCIDAD`), 7,10 s con n-gramas contra 7,73 sin, en la
mediana de tres.

**Ese forward de más se sacó de todos lados.** `Modelo::generar` y el bucle
del motor pasaban el último token por `forward` aunque sus logits no se
usaran: ~70 ms por respuesta que llega al máximo, en el 3B. Ya no.

**Un filtro, por si acaso.** Verificar cuesta ~1,25 tokens, así que un
borrador que acierta menos del ~25% pierde. Cada propuesta se compara con el
token que de verdad salió —se haya verificado o no: medir no cuesta nada, y
con muestreo tiene la misma esperanza que la aceptación— y con un promedio
móvil por respuesta bajo 0,35 (`forward::UMBRAL_NGRAMAS`) no se verifica.
Por qué largo de n-grama no: en las 6.380 posiciones de la §48, el de 4
acierta el 64%, el de 3 el 55% y el de 2 el 53%; cortar por largo tiraba
propuestas buenas. El filtro no cambió el promedio (1,03x contra 1,04x,
dentro del ruido) y cierra las respuestas sin repeticiones.

## 53. El caché de claves y valores en Q8_0

El caché iba en f16: 36 KB por token en el 3B (36 capas, 2 cabezas de kv de
128), 144 en Qwen3-4B. Con muchas sesiones abiertas es lo que crece. Ahora
puede ir en **Q8_0**, el formato de GGML que el proyecto ya lee y escribe:
cada fila de una cabeza en bloques de 32 valores en `i8` con una escala en
f16, 34 bytes contra 64. El decode lo lee directo a registros
(`ops::atencion_kv`, con claves y valores cada uno en su formato); el
prefill lo descuantiza a f32 una vez por capa, como hacía con f16.
`COSXAMIX_KV` elige: `f16`, `q8v` (solo los valores) o `q8`.

`examples/measure_kv_cache.rs`: tres cachés avanzan juntas sobre las
conversaciones de la §44 —64 tokens de una vez, como el prefill de un
system, y después de a 8, el camino del decode— y en cada posición se mide
la KL contra la de f16.

**Las claves, no los valores.** Primera medición, sin nada más:

| modelo (cabezas de kv) | valores en Q8_0 | claves y valores en Q8_0 |
|---|---:|---:|
| 0,5B (2 de 64) | KL 0,0011 | **0,0255**, máximo igual en el 95,5% |
| 1,5B (2 de 128) | 0,0006 | 0,0079 |
| 3B (2 de 128) | 0,0012 | 0,0021 |
| Qwen3-4B (8 de 128) | 0,0008 | 0,0020 |

Los valores van bien en todos; las claves, según el modelo, y no por el
tamaño de la cabeza (el 1,5B tiene las de 128 y pierde). Lo conocido: unos
pocos **canales** de las claves son mucho más grandes que el resto, y en un
bloque de 32 le quitan precisión a los otros.

**La fórmula: equilibrar las claves por canal.** Para cualquier escala por
canal `s`, `q · k = (q ⊙ s) · (k / s)`. El caché guarda `k / s` —con los
canales en el mismo rango antes de cuantizar— y la atención multiplica `q`
por `s` antes de leerlo: el producto es el mismo, solo cambia dónde cae el
error de redondear. `s` es el máximo de cada canal en el primer prefill, y
queda fijo; RoPE gira juntos los canales `j` y `j + mitad`, así que el par
comparte el mayor de los dos. Sobre 512 tokens (KL media):

| modelo, primer prefill | sin equilibrar | **el máximo** | con piso en la mediana |
|---|---:|---:|---:|
| 0,5B, 16 tokens | 0,0376 | **0,0026** | 0,0043 |
| 0,5B, 64 | 0,0355 | **0,0031** | 0,0056 |
| 1,5B, 16 | 0,0092 | **0,0025** | 0,0059 |
| 1,5B, 64 | **0,0083** | 0,0104 | 0,0091 |
| 3B, 16 | 0,0023 | **0,0018** | 0,0021 |
| 3B, 64 | 0,0027 | **0,0018** | 0,0023 |

El máximo gana en 5 de 6. También se probó la raíz de la media de los
cuadrados como escala, peor (0,0047 en el 0,5B y 0,018 en el 1,5B).
`COSXAMIX_KV_SIN_EQUILIBRIO` lo apaga.

**Lo que dijo la batería.** Con las claves en Q8_0 sin equilibrar, las 15
respuestas del 3B fueron idénticas a f16. Con el equilibrio —el máximo y
también el piso en la mediana— dio 11/15 igual, pero una respuesta cambió a
peor redacción: «porque el peso del agua flota suyo más que el del barco»,
donde f16 dice «flota porque su peso específico es menor que el de la
densidad del agua». Las dos variantes la cambian igual: ahí el 3B tiene dos
tokens casi empatados y cualquier perturbación lo da vuelta. Se eligió por
la KL, que mide miles de posiciones, y no por una respuesta de 15; queda
anotado por si en el uso aparece otra cosa.

**El caché final** (`COSXAMIX_KV` sin poner), en el 3B con 1.024 tokens:
**19,1 KB por token en vez de 36,0** (−47%), KL 0,0015, el máximo igual en
el 99,2%, y el decode a 81,1 ms contra 82,1 en f16. La primera versión era
un 5% más lenta: la escala de cada bloque se convertía con `leer_f16`, por
software y con ramas; con `vcvtph2ps` (`kernels::x86::f16_en`) se
igualó, y lo mismo se cambió en los kernels de Q5_0 y Q8_0 de la §49.

Lo encontró la medición: `Cache::truncar` recortaba las dos mitades con el
ancho de las claves, y con las claves en f16 y los valores en Q8_0 las
claves en Q8_0 están vacías y borraba los valores (test
`truncar_respeta_el_formato_de_cada_mitad`). El préstamo de prefijo entre
sesiones lleva la escala con él (`measure_shared_prefix`: 130 de 220
tokens de otra sesión, la respuesta bien).

## 54. Unigram con Viterbi: aprende antes, no llega más lejos

El punto del plan después del caché. El BPE propio (§19) parte cada palabra
aplicando sus fusiones en el orden en que las aprendió: una codicia. Unigram
(Kudo, 2018; el de SentencePiece) le da a cada pieza una probabilidad y parte
cada palabra por **Viterbi**, la partición de mayor `Σ log p` entre todas.
`src/unigram.rs` lo entrena entero: semillas (las subcadenas de 2 a 16 bytes,
en bordes de carácter, de más frecuencia × largo), EM con forward-backward
sobre el retículo de cada palabra, y poda del cuarto de piezas que menos
empeora el corpus al sacarlas, hasta el tamaño pedido. Los 256 bytes están
siempre: no hay token desconocido. Tests: Viterbi contra probar todas las
particiones, entrenar dos veces da lo mismo, bytes al azar ida y vuelta.

**Comprimir: igual.** `examples/measure_unigram.rs`, sobre texto que el
entrenamiento no vio (tokens; menos es mejor):

| vocabulario | corpus | BPE | BPE + Viterbi | la cota: menos tokens | unigram |
|---:|---|---:|---:|---:|---:|
| 1.024 | Quijote | 80.570 | 79.916 | 79.792 | 80.237 |
| 8.192 | Quijote | 57.395 | 57.198 | 57.111 | 58.116 |
| 8.192 | documentos | 32.675 | 32.949 | 32.441 | 33.198 |

«BPE + Viterbi» es el vocabulario del BPE con probabilidades por EM: separa
partir mejor de tener otras piezas. «La cota» es la partición con menos
tokens que admite ese vocabulario. Todo cae dentro del 1%: **por menos tokens
—y por lo tanto por velocidad— no hay nada que sacar.**

**Aprender: antes, y después igual.** daiss-mini con cada uno, el Quijote,
bits por byte:

| | BPE 8.192 | unigram 8.192 |
|---|---:|---:|
| 10 minutos (575 pasos los dos), todo el texto de prueba | 1,833 | **1,780** |
| 10 minutos, la muestra de 16 K tokens | 1,848 | **1,759** |
| **1.500 pasos**, todo el texto de prueba | **1,670** | 1,686 |
| 1.500 pasos, la muestra | 1,687 | **1,665** |

A los 10 minutos el unigram iba adelante en toda la curva. A 1.500 pasos las
dos medidas se contradicen —0,02 para cada lado—, y eso es empate: es el
tamaño del ruido entre la muestra y el texto entero. Lo que tiene a favor
unigram es que la partición más probable es más regular, y el modelo la
aprende antes; con más pasos el BPE la alcanza. La cifra que vale, la de todo
el texto, da al BPE, así que **el BPE sigue** y el unigram queda como opción
(`COSXAMIX_VOCAB=unigram8192`); el GGUF de daiss todavía no lo guarda.

**La regularización de subpalabras empeora** a esta escala. Es la otra mitad
de Kudo: entrenar con particiones sorteadas, `∝ Π p(x)^α`
(`Unigram::codificar_muestreando`, `COSXAMIX_REGULARIZAR=α,copias`). A 10
minutos con 4 copias: α = 0,3 da 1,904 y α = 0,6, 1,798, contra 1,780 sin
ella. Es una defensa contra el sobreajuste y estos modelos todavía no
sobreajustan; con un corpus chico y muchas más horas, puede cambiar.

**La medición por pasos.** La primera comparación a 30 minutos no sirvió:
mientras corría el unigram, otro programa ocupó la CPU (1.810 ms por paso
contra 1.150) e hizo 1.019 pasos contra 1.563. `train_daiss` ahora acepta
`COSXAMIX_PASOS`: el calendario del lr va por pasos y la carga de la máquina
cambia cuánto tarda, no el resultado.

## 55. Muestrear según la entropía: min-p ya lo hace

El último punto del plan. La idea: si el modelo está seguro —la entropía de
su distribución es baja— elegir el máximo, como en voraz, y si duda, sortear
con min-p. Que el bot conteste los datos como el modelo en voraz y varíe en
lo abierto. `src/sampler.rs` tiene ahora una `Regla`: `TopP` (la de
siempre), `MinP(m)` —quedan los tokens con probabilidad de al menos `m`
veces la del más probable—, `Entropia { umbral, min_p }`, la compuerta, y
`EntropiaContinua { h0, min_p }`, una fórmula propia: la temperatura
proporcional a la entropía, `T · min(1, H / h0)`, sin el salto. Las cuatro
pasan por el mismo camino, así que la especulativa con n-gramas (§52) sigue
dando la misma distribución con cualquiera (hay test).

`examples/measure_sampling.rs`: la batería de 15 del 3B a temperatura 0,7,
con varias semillas por regla, y cuatro pedidos abiertos —un saludo, un
nombre, un chiste, un regalo— para medir cuánto varía: respuestas distintas
entre las semillas y distinct-2 (pares de tokens distintos sobre el total).

| regla | sobre 15, 6 semillas | 12 semillas | respuestas distintas | distinct-2 |
|---|---:|---:|---:|---:|
| voraz | 11,00 | | 4/4 | |
| top-p 0,9 (hasta ahora) | 9,00 | 9,42 | 46/48 | 0,74 |
| **min-p 0,05** | | **9,92** | 44/48 | 0,71 |
| min-p 0,1 | 9,83 | 9,83 | 44/48 | 0,70 |
| min-p 0,2 | | 9,75 | 44/48 | 0,66 |
| compuerta, umbral 0,5 y 1,0 | 9,83 | 9,83 | 44/48 | 0,70 |
| compuerta, umbral 2,0 | 10,00 | | 17/24 | 0,60 |
| continua, h0 = 2,0 | 9,83 | | 21/24 | 0,75 |

**La compuerta no agrega nada sobre min-p**: con umbral 0,5 y 1,0 da los
mismos aciertos pregunta por pregunta, y en lo abierto casi lo mismo
(distinct-2 de 0,82 contra 0,84 en una tanda, igual en la otra). Cuando el modelo está seguro, min-p ya
deja un solo candidato —nada llega a una fracción del máximo— y la compuerta
elige lo mismo. min-p es un recorte que se adapta a la entropía. Con umbral
2,0 sí cambia algo, y cambia lo que no se quería: sube a 10,00 y pierde la
variedad (17 de 24 respuestas distintas). La fórmula continua cae en el
medio y no gana en ninguna de las dos.

**Lo que sí sirve es min-p en vez de top-p**: +0,5 sobre 15 con 12
semillas, y un poco menos de variedad (44 contra 46 respuestas distintas). Lo
que top-p pierde está en «100 − 37, dividido por 7» (10/12 contra 12/12), el
kilo de plomo y el barco: preguntas donde la cola de tokens raros, que top-p
deja entrar y min-p no, a veces se lleva la respuesta. El motor pasa a
**min-p 0,05** (`sampler::MIN_P_POR_DEFECTO`); `COSXAMIX_MUESTREO` elige
otra regla con la misma sintaxis (`top-p`, `min-p:0.1`, `entropia:1.0:0.1`,
`entropia-continua:2.0:0.1`). A temperatura 0 todo sigue siendo voraz y la
batería no cambia. El costo: una pasada lineal sobre los logits; entre las
reglas no hay diferencia de tiempo que se vea por encima del ruido.

Con 15 preguntas y 12 semillas, medio punto es poco más que el ruido entre
las dos tandas (top-p dio 9,00 y 9,42). Se cambia porque no cuesta nada,
no empeora en ninguna de las dos tandas, y es lo que ya usan llama.cpp y
otros por defecto; si la variedad que se pierde se nota en el bot, top-p
vuelve con una variable.

## 56. Q5_0 y Q8_0 en cinco lenguajes: C encontró un error de Rust

Las §49 a §55 se escribieron solo en Rust, y la idea del proyecto es otra:
cada kernel en los lenguajes de la frontera, medido contra los demás. Los
kernels de Q5_0 y Q8_0 de la §49 —la mayoría de las matrices del 0,5B, y el
formato del caché de la §53— están ahora en seis copias
(`src/kernels/blocks32.rs`, `COSXAMIX_BLOQUES32` elige):

- **Rust con intrínsecos**, los de la §49;
- **C** (`kernels/blocks32_avx2.c`), el mismo algoritmo traducido;
- **ensamblador** (`kernels/blocks32_avx2_*.s`, generado por
  `scripts/gen_blocks32_asm.py`), con dos ideas propias: en Q5_0 el quinto
  bit sale de `pdep` de BMI2 —ocho bits de `qh` al bit 4 de ocho bytes, en
  una instrucción— y el valor se arma con su signo (`u − 16`) para usar el
  truco de signos de Q8_0, sin la corrección con la suma de la entrada; en
  Q8_0, dos bloques por vuelta con dos acumuladores;
- **Zig** (`kernels/blocks32.zig`), `@Vector` escrito simple;
- **Fortran** (`kernels/blocks32.f90`), bucles comunes, y la escala f16
  decodificada a mano porque Fortran no tiene ese tipo;
- la referencia escalar.

Un test compara las seis contra la referencia, con los extremos de la
entrada y bytes de pesos cualesquiera. `examples/measure_blocks32.rs`, una
fila, ns:

| | Q5_0, 896 | Q5_0, 4.864 | Q8_0, 896 | Q8_0, 4.864 |
|---|---:|---:|---:|---:|
| Rust, **antes** | 115 | 664 | 64 | 395 |
| **Rust, ahora** | **64** | **320** | 40 | 197 |
| C | 67 | 343 | 42 | 199 |
| ensamblador | 84 | 445 | **39** | **182** |
| Zig, primera versión | 176 | 939 | 110 | 592 |
| **Zig, segunda** | 80 | 392 | 47 | 215 |
| Fortran, primera versión | 561 | 3.006 | 156 | 877 |
| **Fortran, segunda** | 237 | 1.240 | 95 | 504 |
| escalar | 963 | 5.180 | 107 | 572 |

**C iba al doble que Rust con el mismo algoritmo**, y eso no podía ser el
lenguaje. El ensamblador que genera Rust lo mostró: la escala de cada bloque
se cargaba con `vpinsrw $0, mem, %xmm0, %xmm2`, y **xmm0 era el
acumulador**. `vpinsrw` mezcla con el registro de origen, así que la
conversión de la escala esperaba a la FMA del bloque anterior: una cadena de
unos 17 ciclos por bloque en vez de 4. LLVM ve que `vcvtph2ps` solo usa el
carril 0, deja el resto del registro «sin definir» y el asignador eligió el
acumulador; en C, con el mismo intrínseco y el mismo LLVM, tocó otro.
Ni `_mm_set1_epi16` ni insertar sobre un vector en cero lo evitan —LLVM los
simplifica al mismo `vpinsrw`—, así que `kernels::x86::f16_en` es ahora un
`asm!` de dos instrucciones, `vmovd` y `vcvtph2ps`: `vmovd` escribe el
registro entero. **Rust queda al doble y empata con C**, y lo mismo vale
para los kernels de varias filas de la §50, que dan igual bit a bit.

**En el forward no se ve**: el 0,5B da 19,3 a 19,7 ms por token con
cualquiera de las copias —contra 20,1 en la §49— y Q5_0 va a unos 19 GB/s
en las tres. Con seis hilos el decode lo limita la RAM, y un kernel el doble
de rápido por núcleo solo se nota donde hay menos núcleos que ancho de
memoria: el hardware débil al que apunta el proyecto. La atención con el
caché en Q8_0 tampoco cambió de forma que se distinga del ruido.

**Lo que dijo cada lenguaje.** El `pdep` del ensamblador pierde en Q5_0
(445 contra 320): cuatro `pdep` y cuatro inserciones cuestan más que un
`vpshufb` y una máscara. Los dos acumuladores de Q8_0 ganan un 8% sobre
Rust.

**Zig, de un tercio a 0,8-0,93 de Rust.** La primera versión multiplicaba a
16 bits y reducía cada bloque con `@reduce`. Escribir la suma de a pares
con `@Vector` no alcanzó: LLVM achica la multiplicación a 16 bits
(`vpmullw`, porque sabe que los productos de dos `i8` entran) y después
arma las sumas con mezclas, y así iba a la mitad que la primera. Lo que
funcionó es llamar a las instrucciones por su nombre de LLVM —Zig deja
declarar `extern fn @"llvm.x86.avx2.pmadd.ub.sw"`— cuando el objetivo
tiene AVX2, decidido al compilar; la copia baseline y la de ARM siguen con
`@Vector`, y un `test` de Zig comprueba las dos (`zig test
kernels/blocks32.zig -mcpu=baseline` y `-mcpu=x86_64_v3`). Q5_0 reparte el
quinto bit como Rust, con un `@shuffle` de los bytes de `qh` y una máscara.

**Fortran, 2,4 veces en Q5_0 y 1,7 en Q8_0, y todavía a 0,25-0,4.**
`-fopt-info-vec` dijo qué no vectorizaba. El quinto bit con `ishft` o
`shiftr` de un corrimiento variable, o con `merge`: «unsupported control
flow», porque gfortran protege los corrimientos de 32 o más; con una máscara
constante por valor y `ior(m, -m)` corrido 31, sin ramas, sí. La escala f16
era una potencia por bloque, y la segunda forma —re-sesgar el exponente y
calcular aparte el subnormal— eran tres conversiones de entero a real; la
que quedó es el truco de 2¹¹²: el f16 corrido 13 bits es un f32 que vale el
f16 por 2⁻¹¹², exacto también con subnormales y cero. Q5_0 rinde con 8
sumas parciales y un acumulador de 8, como los intrínsecos; Q8_0, con la
suma simple de productos, que gcc reconoce como producto punto. Armar los
valores en enteros de 8 bits fue peor (3.860 ns: no vectoriza), y pasar
arreglos calculados a una función hizo que gfortran llamara a
`_gfortran_internal_pack`, del runtime que el proyecto no enlaza. Lo que
falta está en cómo gfortran arma cada bloque: no llega a `vpmaddubsw`.
Por defecto siguen
los intrínsecos: los kernels de varias filas son de Rust y la especulativa
pide que una fila y varias den lo mismo bit a bit.

## 57. El Viterbi del unigram, sobre un trie y en cuatro lenguajes

El Viterbi de la §54 buscaba cada subcadena de hasta 16 bytes en un
`HashMap`: 16 hashes por posición, encuentre o no. Para escribirlo en otros
lenguajes hacía falta un vocabulario que cualquiera pueda leer por la ABI de
C, y la forma natural es un **trie en arreglos planos** (`src/viterbi.rs`):
una tabla de 256 para el primer byte y, por nodo, sus hijos ordenados por
byte. Desde cada posición se baja byte a byte y se corta en cuanto no hay
hijo. Es el mismo Viterbi —sumas en f64, `>` estricto, los finales en el
mismo orden—, en Rust, C (`kernels/viterbi.c`, portable) y Zig
(`kernels/viterbi.zig`); un test exige los mismos tokens que el de hash, con
texto no visto y con bytes al azar.

`examples/measure_viterbi.rs`, un unigram de 8.192 (23.691 nodos, 3,5 ms en
armarse) sobre los 213 KB del Quijote que no vio, palabra por palabra sin
recordar ninguna:

| | ms | MB/s |
|---|---:|---:|
| `HashMap` (el de la §54) | 23,6 | 9,3 |
| trie, Rust | 11,3 | 19,4 |
| trie, C | 11,3 | 19,3 |
| trie, Zig | **10,7** | 20,4 |
| trie, Ada/SPARK | 11,0-11,5 | 19,5 |

**El algoritmo da 2,1 veces; el lenguaje, nada.** Seguir punteros por un
trie no es aritmética que un compilador pueda acomodar distinto: los tres
quedan dentro del 5%. `Unigram::codificar` usa ahora el trie (en Rust por
defecto; `COSXAMIX_VITERBI` elige `hash`, `rust`, `c` o `zig`), armado la
primera vez que se codifica y vaciado en cada paso de EM. Con la memoria de
palabras ya vistas, que es el camino de un texto largo, casi no se nota (9,4
contra 10,2 ms): pesa en textos cortos y con vocabulario nuevo. El
entrenamiento sigue con el de hash, que sabe excluir una pieza.

**La copia en Ada/SPARK** (`ada/src/viterbi_trie.adb`, feature `ada`,
`COSXAMIX_VITERBI=ada`) es la que trae una prueba. Las otras confían en que
el trie lo armó `Trie::nuevo`: un índice roto en `hnodo` o `desde` las hace
leer fuera. Esta recibe el largo de cada arreglo (van al final de `TrieC`,
donde C y Zig no miran), corta cada uno a su largo real y comprueba cada
índice que sale de los datos antes de usarlo. GNATprove demuestra, con
`--level=4` y las 244 comprobaciones del proyecto, con gnatprove 14, 15 y 16:

- que ninguna lectura ni escritura cae fuera de su arreglo, ninguna cuenta
  de enteros se desborda y ninguna suma de f64 da infinito, **sea cual sea
  el trie**;
- que si devuelve K tokens, K está entre 1 y el largo del texto y cada token
  es menor que la cantidad de piezas: se puede indexar el vocabulario con
  ellos sin mirar.

Si el trie está roto devuelve `u64::MAX` y Rust usa su copia; un test rompe
el trie de cuatro maneras (hijos a nodos que no existen, rangos fuera de
`hbyte`, piezas fuera del vocabulario, la raíz) y exige que lo detecte. Lo
que queda fuera de la prueba es la frontera: que los punteros apunten a
arreglos de esos largos, y eso lo da Rust, que los arma de sus `Vec`. Como
SPARK no admite infinitos, "no alcanzada" es el f64 más negativo y no −inf,
y una posición con puntaje fuera de ±1e300 se salta; los tokens son los
mismos (el test de las copias la incluye). Con gnatprove 16 se demostró en
el primer intento; el CI, que en Linux toma una versión más vieja, encontró
que con la 14 no cerraban las dos postcondiciones: hizo falta afirmar que el
recorrido hacia atrás termina en 0, poner la salida del bucle que da vuelta
los tokens después de su invariante (con un solo token no daba ninguna vuelta
y el invariante no valía) y pasar del corte al arreglo entero en un paso
explícito. Ahora se prueba con las tres versiones antes de subir. Las
comprobaciones **no cuestan nada**: 11,0-11,5 ms en la
misma corrida en que Rust y C dieron 11,3-11,5. Con 21-34% de CPU ocupada
por el navegador; las cifras sirven para comparar entre sí.

## 58. La entropía de los logits, con una exponencial propia

La compuerta por entropía de la §55 recorre los 151.936 logits de un Qwen
por token, y costaba **934 µs**: una `exp` de f64 por logit. En el 0,5B,
que da un token cada 19 ms, eran 5 puntos. `examples/measure_sampling_cost.rs`
mide cada regla y cada copia.

Las copias (`src/kernels/entropy.rs`, `COSXAMIX_ENTROPIA`) dan el máximo,
`S = Σ e^d` y `D = Σ d·e^d`, y `H = ln S − D / S` se calcula una vez en
Rust. Todas usan la misma **exponencial propia en f32**, sin libm —los
kernels no enlazan la biblioteca de C ni el runtime de Fortran—: 2^t con
`t = d · log₂e`, el entero de t redondeado con el número mágico 1,5·2²³ y
2^f, con f en [−0,5, 0,5], por un polinomio de grado 6 (los coeficientes de
Taylor de 2^f, error relativo ~1e-7; lejos del máximo crece con |d| por el
redondeo de t, 5e-6 en d = −64, términos que no pesan). d se recorta a −87.

| | µs por token | |
|---|---:|---:|
| referencia, f64 y `exp` | 934 | 1,0x |
| **Rust con intrínsecos** | **85** | 11x |
| C (clang vectoriza los 8 carriles) | 122 | 7,7x |
| Zig, `@Vector(8, f32)` | 140 | 6,7x |
| Fortran, elemental y de a 8 | 212 | 4,4x |

**Rust escrito en 8 carriles con arreglos no se vectorizó**: LLVM dejó ocho
registros escalares y fue a 683 µs, mientras que clang, con el mismo patrón
en C, sí. Primero se sospechó de `r as i32` —en Rust satura y mira NaN—, y
sacar el entero de los bits de `t + 1,5·2²³` no alcanzó; con intrínsecos
AVX2 fue a 85 y quedó primero, con FMA (C compila con
`-ffp-contract=off` y no fusiona). La compuerta completa pasa de 1.026 a
170 µs por token. La regla por defecto, min-p, no calcula la entropía:
cuesta 100 µs, el máximo y una pasada.

Lo que mostró la medición de las reglas, y vale para la §55: con logits
planos —los de esta prueba son normales de desvío 2— **top-p 0,9 cuesta 7,4
ms**, porque los 1.024 candidatos no juntan la masa y ordena el vocabulario
entero. Con logits reales pasa menos, pero es otra razón para min-p.

## 59. El kernel de E8, otra vez: lo que frena es la caché

La §47 concluyó que el diccionario no era el problema, porque con el patrón
y los signos en L1 la versión **en f32** daba casi lo mismo que con los 455
KB. En la versión **en enteros**, que es la que sirve, no se había probado.
`examples/measure_e8_kernel.rs` ahora la mide con los mismos índices
llevados a los primeros 512 puntos (4 KB, en L1), con la máquina libre:

| 3B, 2048 → 11008, decode | caliente, ms | frío, ms | contra Q4_K en frío |
|---|---:|---:|---:|
| Q4_K, el del motor | 0,27-0,35 | 0,45-0,51 | 1 |
| E8 doble en enteros, diccionario de 455 KB (la §47) | 0,80-0,98 | 0,97-1,22 | 0,40-0,49x |
| el mismo, índices en L1 (4 KB) | 0,37-0,54 | 0,54-0,60 | 0,79-0,88x |
| el mismo, recolección con `vpgatherdq` | 1,78 | 1,57 | 0,31x |
| **dos etapas de 4.096 puntos (32 KB)** | 0,56 | **0,50-0,61** | **0,74-1,02x** |
| tres etapas, 12 + 12 + 8 bits | 0,78 | 0,85 | 0,57x |

- **El diccionario sí era el problema en enteros**: con todo en L1 va 2,2
  veces más rápido. Cada punto es una carga que depende de otra (el índice),
  y con 455 KB casi todas fallan en L2.
- **La recolección de AVX2 es peor**: `vpgatherdq` cuesta más en esta CPU
  que cuatro cargas y tres inserciones. Descartada.
- **Dos etapas de 4.096 (12 + 12 bits)** caben en L1 y L2, y en frío leen
  entre 0,74 y 1,02 de Q4_K según la corrida. Son 3 bits por peso más las
  escalas, **3,125**, los mismos que E8 residual en las raíces (16 + 8, que
  sacó 9/15 en el 3B, §46). Tres etapas suman cargas y no ganan.

Lo que falta para que entre al formato es la calidad: cuantizar con dos
etapas en la bola de 4.096 —con la Hessiana, como en la §46— y medir KL en el
0,5B y la batería en el 3B contra 16 + 8. Si da lo mismo o mejor, es un
formato de 3,125 bits que lee a la velocidad de Q4_K. Se midió en la §60.

## 60. Dos etapas de 4.096 puntos: menos error en los pesos, más KL

Los 4.096 puntos de cada etapa no salen de las capas de E8 (1 + 240 + 2.160
= 2.401, y la siguiente tiene 6.720), así que se probaron armados y
**aprendidos**. `src/codebook.rs` guarda un diccionario como lista de puntos
y busca el más cercano exacto, `‖x − c‖² = ‖x‖² − 2·x·c + ‖c‖²`, con los
puntos por coordenada para que vaya en vectores; en la métrica de la
Hessiana es la misma cuenta con `G·x` y `c·G·c / 2`, también exacta. Lloyd
(k-medias) los entrena sobre un millón de grupos gaussianos.
`lattice::cuantizar_con_hessiana` acepta etapas de E8 o de diccionario, y
`e8_con_hessiana` es el caso de E8.

**La criba** (`examples/measure_codebook.rs`): 24 bits por grupo, escalas
f16 por bloque, sin la Hessiana. Error relativo de los pesos:

| esquema | gaussianas | 5 matrices del 0,5B, giradas |
|---|---:|---:|
| E8 residual en las raíces (16 + 8, §46) | 0,0324 | 0,0311-0,0323 |
| E8 con norma² ≤ 4 (2.401 puntos), dos etapas | 0,0376 | 0,0367-0,0376 |
| los primeros 4.096 de E8, dos etapas | 0,0320 | 0,0308-0,0319 |
| E8 + ¼, los 4.096 más cercanos al origen | 0,0301 | 0,0292-0,0302 |
| Lloyd desde gaussianas, el mismo en las dos | 0,0296 | 0,0288-0,0297 |
| **Lloyd desde E8 + ¼, y la segunda sobre su residuo** | **0,0290** | **0,0282-0,0291** |
| lo mismo con los puntos en i8, como los leería el kernel | 0,0294 | 0,0286-0,0294 |

Una etapa sola en gaussianas: 0,169, contra 0,125 de la cota de Shannon a
1,5 bits por número. Llevar los puntos a i8 no pierde nada.

**El modelo entero** (`measure_lattice -- simular ... v12hsm`, el par de
`codebook::par_12`, en secuencia y en la métrica, la calibración de la §46),
con el caché en f16 como en la §46:

| 0,5B | bits por peso | error de la salida | KL fotosíntesis | KL Quijote | KL de los dos |
|---|---:|---:|---:|---:|---:|
| **E8 residual en las raíces** | 3,125 | 0,0051 | **0,318** | **0,174** | **0,210** |
| dos diccionarios de 12 bits | 3,125 | 0,0050 | 0,361 | 0,202 | 0,241 |
| Q3_K | 3,44 | — | 0,577 | 0,449 | 0,481 |

- **Menos error en los pesos no fue menos KL.** Con la Hessiana el error de
  la salida casi empata (0,0050 contra 0,0051), y la KL sale un 15% peor. La
  primera etapa de E8 tiene 16 bits y llega a norma² 10; el diccionario
  aprendido sobre gaussianas cubre peor las colas, que son pocos pesos y
  pesan en la KL más que en el error medio. Es una hipótesis: no se midió.
- Las dos le ganan de lejos a Q3_K con menos bits.
- **Queda como la opción rápida, no la fiel**: E8 residual lee a 0,40-0,49x
  de Q4_K (§59); los diccionarios de 12 bits, a 0,74-1,02x, con 15% más KL.
  No entra al formato todavía.

(La §62 lo vuelve a medir con la Hessiana más amortiguada: 0,214 contra
0,190, la misma conclusión.)

Lo que sigue para cerrarle la diferencia, a probar: entrenar los
diccionarios sobre los objetivos reales ya compensados por la Hessiana y no
sobre gaussianas; darle a la primera etapa más puntos lejos del origen
(colas); y entrenar las dos etapas juntas, alternando. (La §64 lo midió: los
diccionarios no pierden en las colas, y ninguna de las tres ayuda.)

## 61. El caché en Q8_0 y el primer prefill de un token

Midiendo la §60, todas las KL del 0,5B salieron de 3 a 6 veces más altas
que en la §46 (Q4_K: 1,27 en vez de 0,106, y el token más probable igual
solo en el 29-36%). Con `COSXAMIX_KV=f16` volvió a 0,1059: era **el caché
en Q8_0 de la 0.13.0**.

La §53 equilibra las claves por canal con el máximo de cada canal **en el
primer prefill**, y esa escala queda fija. La §53 lo midió con primeros
prefills de 16 y 64 tokens. `measure_lattice -- kl` pasa los textos de a un
token: el máximo sale de un solo token, un canal que ahí valía casi cero
queda con escala ínfima, y en los tokens siguientes `k / s` se dispara en
ese canal y se come la precisión de su bloque de 32.

**El arreglo** (`forward::TOKENS_PARA_EQUILIBRAR`): si el primer prefill
trae menos de 16 tokens, la escala de ese caché queda en 1 —sin equilibrar—
y no cambia después, porque lo ya guardado está dividido por ella. Un test
(`un_prefill_corto_no_equilibra_las_claves`) lo fija.

| 0,5B, Q4_K contra el F16, de a un token | KL de los dos textos |
|---|---:|
| caché en f16 | 0,1059 |
| Q8_0, equilibrio con el primer token (0.13.0) | 1,2729 |
| Q8_0 sin equilibrar (`COSXAMIX_KV_SIN_EQUILIBRIO`) | 0,1091 |
| **Q8_0 con el arreglo** | **0,1091** |

En el bot el primer prefill es el system y la plantilla, mucho más de 16
tokens, así que el uso normal no lo tocaba; sí cualquier caché que arranque
de a un token.

## 62. La Hessiana amortiguada, y una fila rota

Los diccionarios de 12 bits **sin** la métrica de la Hessiana (`v12hs`) dieron
KL 0,995 en el 0,5B, cuando su error medio de la salida era el más bajo. Para
encontrar qué fallaba, `measure_lattice -- mezclar base otro destino trozos`
copia un modelo y le cambia solo las matrices cuyo nombre contiene alguno de
los trozos. Sobre E8 residual, cambiando de a un tipo: solo `ffn_up` subía la
KL (1,18; las demás, 0,205-0,236); de a capa, solo **`blk.11.ffn_up`**
(1,23). Ahí, una sola fila de 4.864, la 4052, tenía error 19,6 veces su
norma: su primer bloque reconstruido valía 54 veces el original.

**La causa: la compensación sobreajusta.** La compensación de cada grupo
resuelve `c · M_BB = acc`, con `H + λ·media(diag)·I = M Mᵀ`. Con 8 trozos de
calibración, en las columnas donde la activación casi no aparece `H` es casi
cero, y la compensación que pide es grande. Sobre esos 8 trozos el error
queda chico; en cualquier otro texto, no. El bloque 0 es el último que se
cuantiza y el que más compensación acumula.

**Primer intento, un tope** (`lattice::TOPE_COMPENSACION`): que el objetivo
compensado de un peso no se aleje del original más de tantos RMS de su fila.
Con 3 la fila se arregla, pero también recorta 13 compensaciones legítimas
de E8 en `blk.0/10.attn_output` y `blk.5.ffn_down`, y su KL sube de 0,2305 a
0,2595; con 10, E8 no recorta nada y la fila sigue rota: sus compensaciones
quedaban entre 3 y 10 RMS, pero se iban sumando. Queda en 10, como red de
seguridad.

**El arreglo: amortiguar más** (`lattice::AMORTIGUADO`). GPTQ usa λ = 0,01.
El 0,5B, con la misma calibración y el caché en f16:

| E8 residual en las raíces (3,125 bits) | error de la salida en la calibración | KL de los dos textos |
|---|---:|---:|
| λ = 0,01 | 0,0051 | 0,2305 |
| λ = 0,03 | 0,0056 | 0,2037 |
| **λ = 0,1** | 0,0071 | **0,1898** |
| λ = 0,3 | 0,0100 | 0,2065 |
| λ = 1 | 0,0153 | 0,2147 |

El error sobre la calibración sube con λ y la KL en texto nuevo baja hasta
0,1: es el sobreajuste. Con λ = 0,1, los tres esquemas:

| 0,5B, 3,125 bits por peso | λ = 0,01 | λ = 0,1 |
|---|---:|---:|
| **E8 residual en las raíces** | 0,2305 | **0,1898** |
| dos diccionarios de 12 bits, sin la métrica | 0,9951 | 0,2119 |
| dos diccionarios de 12 bits, en la métrica | 0,2414 | 0,2139 |

- **E8 residual sigue siendo el más fiel**, ahora con un 13% menos de KL
  que los diccionarios; la §60 queda igual, con cifras nuevas.
- **La KL de 602 tokens es sensible a pocos pesos**: los 12-13 recortes del
  tope en 3 la movieron 0,02-0,03, para arriba en E8 y para abajo en los
  diccionarios. Diferencias de ese tamaño entre esquemas no alcanzan para
  decidir.
- **La calibración ahora es fija.** Leía los primeros 8.000 bytes de
  `README.es.md` y 5.000 de `src/forward.rs`, que cambian con cada edición:
  el mismo E8 residual dio 0,2098 el 27/11 y 0,2305 el 30/11. Desde ahora
  salen de copias en `modelos/corpus/calibration-readme.txt` y
  `calibration-code.txt`, que se escriben la primera vez y no cambian más.
- Falta volver a medir el 3B con λ = 0,1 (la §46 es con 0,01).

## 63. Cuantizar con menos CPU, y la búsqueda en diccionario en siete copias

Cuantizar el 0,5B con la Hessiana usaba toda la CPU varios minutos (E8
residual) o media hora (los diccionarios de 12 bits). La meta es la misma
calidad con menos trabajo, no solo menos reloj. `measure_lattice -- simular`
ahora imprime los segundos de cada fase, y la CPU total se midió con el
tiempo de proceso de Windows, con prioridad baja.

**1. El diagnóstico era casi tanto como cuantizar.** Por cada matriz se
cuantizaba también con E8 sin la Hessiana y se medían dos errores de la
salida, cada uno con dos sgemm de `n × k × k` (la energía de `w` se calculaba
dos veces). Ahora la energía de `w` se calcula una vez
(`lattice::energia_en_salida`, `error_contra`) y lo de E8 sin la Hessiana
solo con `COSXAMIX_DIAGNOSTICO=1`: de 131 a 13 s.

**2. La escala de cada bloque, con muchas menos búsquedas.** Era casi toda la
CPU: 15 búsquedas por grupo y etapa en los diccionarios (5 escalas de
partida × 2 vueltas de cuadrados mínimos + el error al final) y 56
decodificaciones en E8 residual (una grilla de 24 escalas en la primera
etapa y 32 en la segunda). Ahora cada búsqueda, con la escala ya en f16,
da a la vez el error de esa escala y la siguiente (`Σ x·q / Σ q·q`, con las
mismas asignaciones), y gana la de menor error de todas las probadas
(`Diccionario::escala_con`, `lattice::escala_e8_als`). Error relativo de los
pesos, dos etapas, en `blk.3.attn_v` y `blk.20.ffn_up` del 0,5B:

| escala | búsquedas por grupo | `attn_v` | `ffn_up` |
|---|---:|---:|---:|
| diccionarios, la de antes | 15 | 0,02826 | 0,02840 |
| diccionarios, desde 1 escala, hasta 4 vueltas | ≤ 4 | 0,02837 | 0,02850 |
| E8 residual, la grilla de antes | 56 | 0,03130 | 0,03162 |
| **E8 residual, desde 2 escalas, 3 vueltas por etapa** | 12 | **0,03121** | **0,03159** |

En E8 empata o gana con un quinto de las decodificaciones; en los
diccionarios pierde un 0,35% con un cuarto de las búsquedas.

**3. La búsqueda en el diccionario, por lotes y en siete copias**
(`src/kernels/codebook.rs`). Los grupos de un bloque se buscan juntos. El
contrato fija el orden de las cuentas —`s = −medio`, después una FMA por
coordenada de la 0 a la 7, y en empate el índice menor—, así que todas las
copias dan **los mismos índices**, no parecidos (un test lo comprueba). Va de
a 64 puntos: 8 acumuladores independientes con las coordenadas por fuera,
para que las cadenas de FMA no se esperen, y el máximo de cada carril en dos
cadenas. Un hilo, 4.096 puntos, máquina libre:

| copia | µs por consulta | contra la de antes |
|---|---:|---:|
| Rust portable, la de antes | 4,92 | 1x |
| **ensamblador** (`kernels/codebook_avx2_*.s`, generado) | **1,47** | **3,34x** |
| Zig (`@Vector`, `@mulAdd`) | 1,57 | 3,14x |
| C (intrínsecos) | 1,62 | 3,04x |
| Rust (intrínsecos) | 1,87 | 2,63x |
| Fortran | 2,36 | 2,09x |
| Ada | 2,91 | 1,69x |

- El ensamblador lleva `t = −s` con `vfnmadd` (el redondeo es simétrico, así
  que da exactamente lo mismo) y no niega `medio`; difunde `y` desde la
  memoria en cada coordenada y deja los 16 registros para los acumuladores
  y los mínimos.
- **Fortran y Ada** comparten el compilador de fondo (GCC 16) y los dos
  empezaron escalares (21-23 µs): dentro del bucle de las consultas GCC
  desarmaba los bucles de 64 y después no los vectorizaba ("complicated
  access pattern"). Separados en subrutinas sin inline vectorizan; el máximo
  vectoriza con las dos cadenas en arreglos separados (y en Ada con
  `pragma Loop_Optimize (No_Unroll, Vector)`). Ada no va en SPARK: el
  contrato rellena el diccionario con puntos de `medio = +∞`, y SPARK no
  admite infinitos.
- La búsqueda de E8 en la métrica (los 240 vecinos) hace los 240 productos a
  la vez, con las raíces por coordenada y las mismas sumas en el mismo
  orden: el modelo sale idéntico byte a byte.

**El modelo entero** (0,5B, caché en f16):

| | CPU total | KL de los dos textos |
|---|---:|---:|
| E8 residual (`e8r3hsm`), al empezar | 3.310 s | 0,1898 |
| sin el diagnóstico completo y con las raíces vectorizadas | 2.291 s | idéntico byte a byte |
| **con la escala nueva de E8** | **1.538 s** | 0,1963 |
| diccionarios de 12 bits (`v12hsm`), al empezar | 1.515 s de reloj | 0,2139 |
| **con el kernel y la escala nueva** | **588 s de reloj** | 0,2170 |

Las KL se mueven dentro de lo que mueven 12 pesos (±0,03, §62). Lo que queda
pesa parecido entre juntar las Hessianas, factorizarlas, cuantizar y pasar
la capa.

## 64. Los diccionarios de 12 bits no pierden en las colas

La §60 dejó una hipótesis sin medir: con la Hessiana, dos diccionarios de
4.096 puntos dejan el mismo error medio de la salida que E8 residual en las
raíces y aun así más KL (0,217 contra 0,196 en el 0,5B, §63), quizás porque
cubren peor los grupos grandes. Si se cerraba esa diferencia, saldría un
formato de 3,125 bits a la velocidad de Q4_K (§59) con la calidad de E8.

`examples/measure_codebook_tails.rs` mide, sin la Hessiana y con los mismos
24 bits por grupo, el error relativo de los pesos en todos los grupos y
**solo en el 1% de norma más grande**. Prueba además tres formas nuevas de
entrenar (`src/codebook.rs`): Lloyd con cada muestra pesando `‖x‖²`
(`lloyd_con_peso`), las dos etapas entrenadas juntas con las escalas fijas
(`par_conjunto`, 10 vueltas), y sobre un millón de grupos de pesos reales
del 0,5B sin las capas de prueba. Todos los grupos / el 1% más grande:

| esquema | gaussianas | `blk.3.attn_v` | `blk.10.ffn_down` | `blk.20.ffn_up` |
|---|---:|---:|---:|---:|
| E8 residual en las raíces (16 + 8) | 0,0324 / 0,0850 | 0,0312 / 0,0581 | 0,0323 / 0,0712 | 0,0316 / 0,0569 |
| **el par de hoy** (`par_12`, gaussianas) | **0,0290 / 0,0541** | **0,0284 / 0,0404** | **0,0291 / 0,0485** | **0,0285 / 0,0422** |
| pesado con `‖x‖²` | 0,0294 / 0,0537 | 0,0287 / 0,0413 | 0,0295 / 0,0474 | 0,0289 / 0,0424 |
| las dos etapas juntas | 0,0291 / 0,0553 | 0,0284 / 0,0411 | 0,0292 / 0,0491 | 0,0286 / 0,0432 |
| sobre pesos reales | 0,0291 / 0,0571 | 0,0286 / 0,0446 | 0,0292 / 0,0513 | 0,0286 / 0,0443 |
| sobre pesos reales, juntas | 0,0291 / 0,0585 | 0,0287 / 0,0447 | 0,0292 / 0,0521 | 0,0286 / 0,0448 |

(`blk.10.attn_q` y `blk.10.ffn_gate` dicen lo mismo.)

- **La hipótesis era falsa.** En las colas los diccionarios dejan entre un
  20 y un 35% **menos** error que E8 residual, no más. E8 pierde ahí porque
  su segunda etapa son las 240 raíces: corrige poco lo que la primera deja
  grande.
- **Ninguna forma nueva de entrenar mejora al par de hoy**, ni en el total
  ni en las colas. Pesar con `‖x‖²` baja un poco las colas de algunas
  matrices y sube el total; entrenar juntas, con escalas fijas, no gana
  porque al cuantizar cada bloque busca la suya; los pesos reales del 0,5B,
  ya girados, se parecen tanto a gaussianas (es lo que hace el giro) que no
  enseñan nada nuevo.
- **Lo que queda**: la diferencia de KL (0,217 contra 0,196) es del tamaño
  de lo que mueven 12 pesos (±0,03, §62). Con 602 tokens no se puede
  decidir entre los dos esquemas; hace falta una medida de calidad que no
  dependa de pocos pesos: más texto, varias calibraciones, o la batería del
  3B.

Las tres formas de entrenar quedan en `src/codebook.rs` con sus tests: no
cambian `par_12` (`lloyd` es `lloyd_con_peso` con potencia 0, y da los mismos
puntos).

## 65. Qwen3-4B en 3,125 bits: más inteligencia con los mismos MB

La pregunta: WinsiBot usa el Qwen2.5-3B en Q3_K_M (1.644 MB, 11/15 en la
batería). El Qwen3-4B-Instruct-2507 en Q3_K_M saca 14/15 pero pesa 1.979 MB.
En los formatos propios de 3,125 bits (§59-§64) el 4B pesaría unos 1.600 MB,
lo mismo que el 3B de hoy. Si conserva la calidad, es más inteligencia por
MB sin cambiar nada más.

Se cuantizó el 4B (F16 de unsloth, Apache-2.0) con la Hessiana, λ = 0,1 y la
calibración con chat (§44), en los dos formatos: dos diccionarios de 4.096
puntos (v12hsm) y E8 residual en las raíces (e8r3hsm). Con la máquina
ocupada por Bforthen y prioridad baja: 62 y 49 minutos de reloj. Los
archivos que salen son copias en F16 para medir calidad, no el formato
empaquetado, así que su velocidad no dice nada.

**La batería de 15 no alcanzaba.** El F16 sacó 13/15 y su propio Q3_K_M
14/15: con 15 preguntas, 1 o 2 aciertos de diferencia son azar.
`compare_models --grande` suma 60 preguntas verificables (aritmética,
formato, conocimiento, trampas, comprensión, negación) sin tocar las 15, y
`--sin-velocidad` se saltea los tok/s. Las claves que empiezan con `^` tienen
que ir al principio de la respuesta (SI/NO y números cortos). Con 75:

| modelo | MB | aciertos /75 | las 15 de siempre |
|---|---:|---:|---:|
| Qwen2.5-3B Q3_K_M (el de hoy) | 1.644 | 59 | 11 |
| Qwen3-4B F16 | 7.678 | 68 | 13 |
| Qwen3-4B Q3_K_M oficial | 1.979 | **70** | 14 |
| Qwen3-4B dos diccionarios de 12 bits | ~1.600 | **66** | 13 |
| Qwen3-4B E8 residual en las raíces | ~1.600 | 63 | 12 |

(La clave de «un animal que NO sea mamífero» aceptaba «pajaro» y no
«pájaro»; los diccionarios contestaron «pájaro» y se les contaba mal, también
en la corrida de 15. Corregido; la tabla ya lo cuenta.)

Pregunta por pregunta, contando solo las que uno acierta y el otro no:

- **Los diccionarios contra el F16**: fallan 3 que el F16 acierta y
  aciertan 1 que el F16 falla. Dentro del azar: con tan pocas
  discordancias, 3 a 1 sale tirando una moneda más de una vez de cada tres.
- **Q3_K_M contra el F16**: acierta 3 que el F16 falla y falla 1. Una
  cuantización no sabe más que el original: a temperatura 0, cualquier
  cambio en los pesos da vuelta algunas respuestas en los dos sentidos, y
  por eso 70 contra 66 tampoco separa a Q3_K_M de los diccionarios (4
  discordancias a 0: por azar sale una de cada ocho veces, sospechoso pero
  no concluyente).
- **Los diccionarios contra E8 residual**: E8 falla 5 que el F16 acierta y
  no acierta ninguna que el F16 falle. Junto con la KL, E8 queda por debajo.
- **Las 4 que fallan todos los 4B** son las mismas: el tren de las 14:30
  (dicen 17:30), «28 días», «si ayer fue lunes» (martes) y «una fruta que NO
  sea roja» (manzana). Son del modelo, no de la cuantización.

La KL en 602 tokens contra el F16 (más baja es mejor): Q3_K_M 0,129, E8
residual 0,119, diccionarios **0,107**, con el siguiente token más probable
igual al del F16 en el 81% del Quijote contra el 75% de los otros dos.

Pero 602 tokens tienen ±0,03 de ruido (§62). `measure_lattice kl --largo`
mide en los seis huecos que la calibración deja en el Quijote (2.871 tokens)
y da cada diferencia sobre los mismos tokens, con dos errores estándar
sacados de bloques de 64 tokens (los vecinos se parecen, y contar tokens
sueltos subestimaría el error). 218 minutos de reloj, 50.099 s de CPU:

| contra el F16 | KL media | ± 2 e.e. | hueco peor |
|---|---:|---:|---:|
| Q3_K_M oficial (1.979 MB) | 0,1365 | 0,0147 | 0,170 |
| E8 residual (~1.600 MB) | 0,1227 | 0,0132 | 0,157 |
| **dos diccionarios de 12 bits** (~1.600 MB) | **0,1189** | 0,0135 | 0,157 |

| diferencia sobre los mismos tokens | | |
|---|---:|---|
| Q3_K_M − diccionarios | +0,0176 ± 0,0172 | **distinta**, por poco |
| Q3_K_M − E8 residual | +0,0138 ± 0,0147 | dentro del ruido |
| E8 residual − diccionarios | +0,0038 ± 0,0072 | dentro del ruido |

- **Los diccionarios se apartan del F16 menos que Q3_K_M, con un 19% menos
  de MB.** Es la única diferencia que la medida separa, y justo. Los
  diccionarios ganan en 5 de los 7 textos; Q3_K_M gana en el hueco 5.
- **Comparar sobre los mismos tokens ayudó menos de lo esperado**: el margen
  de la diferencia (0,017) es casi el de cada media (0,014). Los formatos se
  equivocan en tokens distintos, no en los mismos pasajes difíciles.
- **E8 residual contra los diccionarios no se separa en KL**, y en la
  batería E8 queda abajo (63 contra 66, y 5 fallos propios contra el F16).

**La decisión**: los diccionarios de 12 bits son el formato para el motor.
Con los mismos MB que el 3B de hoy dan 66/75 contra 59/75, se apartan del
original menos que el Q3_K_M oficial del 4B, y de los dos formatos propios
son el que lee a la velocidad de Q4_K (§59). Lo que falta para usarlo es
el formato empaquetado (24 bits de índices por grupo de 8, dos escalas por
bloque, el giro de Hadamard en la entrada) y su kernel; los 4 aciertos que
Q3_K_M saca de más en la batería se vuelven a mirar con el formato real.

## 66. Los diccionarios de 12 bits dentro del motor

**El formato.** Tipo GGUF propio `V12` (200). Un bloque son 256 pesos en
100 bytes: 32 grupos de 8 con sus dos índices de 12 bits en 3 bytes
(`i1 | i2 << 12`, little endian) y después las dos escalas en f16. Los pesos
se guardan girados por bloque, `Hadamard(signos · w)`, y la entrada se gira
igual dentro del producto, que así no cambia. Los dos diccionarios (4.096
puntos en i8 y su paso) van en el mismo archivo, como tensores F32
`cosxamix.v12.diccionario.0/1`, y `Modelo::abrir` los registra.
`measure_lattice empaquetar f16 base destino` cuantiza las matrices de las
capas como en la §65 (Hessiana, en secuencia, en la métrica, λ = 0,1,
calibración con chat) y copia lo demás de `base`, el Q3_K_M oficial.

**La cuenta es la misma en todos los lenguajes.** Por bloque, los dos
productos enteros d1 y d2 son exactos en i32 (|d| < 2²³); `c = (s · paso) ·
xe` en f32, con ese orden; el total suma `d1 · c1` y `d2 · c2` en f64, donde
los productos son exactos, y al final pasa a f32. Así no queda lugar para
que un compilador junte una suma con un producto (FMA) ni cambie el orden,
y las siete copias del kernel dan **lo mismo bit a bit**: la referencia
escalar, Rust (AVX2), ensamblador escrito a mano (Win64 y System V), C, Zig,
Fortran y Ada. Cada una lee por su cuenta los índices de 24 bits y las
escalas f16, así que se verifican entre ellas el formato y no solo la
cuenta (`v12::todas_las_copias_dan_lo_mismo`). `COSXAMIX_V12` elige la
copia.

**La de Ada está demostrada con SPARK**: GNATprove, nivel 4, prueba las
341 comprobaciones de `ada/src/v12_kernel.adb`. Con la precondición (hasta
65.536 bloques, pasos en [0, 1], escalas de la entrada en [0, 10⁶], que
Rust verifica antes de llamar), ningún índice de 12 bits se sale de los
4.096 puntos, ningún byte se lee fuera de la fila o de la entrada, ninguna
suma entera se desborda y el total en f64 entra en f32. El f16 se decodifica
con cuentas exactas en vez de reinterpretar bits, para que el demostrador
pueda acotarlo.

**La calidad, con el archivo real.** El Qwen3-4B empaquetado pesa **1.664
MB** (el Q3_K_M oficial, 1.979; el 3B de hoy, 1.644), con un error medio de
la salida de 0,0065 en las 252 matrices. 2 h 43 min de reloj, con la
máquina compartida.

| Qwen3-4B | MB | aciertos /75 | las 15 | KL en 2.871 tokens |
|---|---:|---:|---:|---:|
| Q3_K_M oficial | 1.979 | 70 | 14 | 0,1368 ± 0,0144 |
| dos diccionarios, simulados en F16 (§65) | ~1.600 | 66 | 13 | 0,1189 ± 0,0135 |
| **V12 empaquetado** | **1.664** | **69** | **14** | **0,1264 ± 0,0140** |

- **Contra el Q3_K_M oficial no se separa**: −0,0105 ± 0,0128 de KL sobre
  los mismos tokens, y 69 contra 70 en la batería, con un 16% menos de MB.
  Los 4 aciertos de diferencia de la §65 quedaron en 1.
- **La KL sube de 0,119 a 0,126 respecto de la simulación** porque el
  empaquetado copia `token_embd` del Q3_K_M, en Q6_K, y en la simulación
  estaba en F16; el Qwen3-4B la usa también como capa de salida. Las
  matrices de las capas dan el mismo error que en la simulación.

**La velocidad.** Con la máquina libre (`compare_models --qwen3-cuant`):

| Qwen3-4B | decode, tok/s | prefill | lee |
|---|---:|---:|---:|
| Q3_K_M oficial | 10,2 | 1.172 ms | 20,2 GB/s |
| V12 | **7,0** | 3.265 ms | 11,6 GB/s |

Por matriz (`examples/measure_v12.rs`, capa 18, 12 hilos, en caliente):

| | ffn_up | ffn_down | attn_q |
|---|---:|---:|---:|
| V12 en Rust | 0,57-0,58 ms | 0,63-0,68 | 0,26-0,32 |
| V12 en C | 0,58-0,71 | 0,63-0,71 | 0,26-0,34 |
| V12 en ensamblador | 0,68-0,78 | 0,69-0,70 | 0,28-0,32 |
| V12 en Zig | 1,07 | 1,36 | 0,47 |
| V12 en Fortran / Ada (escalares) | 3,0-3,4 | 3,0 | 1,25 |
| Q4_K | 0,28-0,29 | 0,37-0,44 | 0,12-0,14 |
| Q3_K | 0,28-0,33 | 0,36-0,45 | 0,14-0,15 |

- **El kernel espera a las tablas.** Cada tramo de 32 pesos lee 8 puntos
  al azar de dos tablas de 32 KB; juntas son 64 KB, el doble de la L1 de
  datos, que además comparten los dos hilos de cada núcleo. Con un hilo por
  núcleo va más lento (0,90 ms en vez de 0,57), señal de que el segundo
  hilo esconde latencia, no de que falte cálculo. Armar el registro con
  `vpbroadcastq` + `vpblendd` en vez de `vpinsrq` (sin el puerto de
  mezclas) dio lo mismo y se volvió atrás.
- **El prefill no reaprovecha nada**: cada columna de la entrada vuelve a
  leer los puntos. Q4_K y Q3_K tienen kernels de varias columnas; V12
  todavía no.
- Fortran y Ada no se vectorizan solos con las tablas; están para verificar
  (y la de Ada, para demostrar), no para correr.

**La decisión**: el formato queda en el motor, porque da la calidad del
Q3_K_M oficial con los MB del 3B de hoy. Pero a 7 tok/s no reemplaza al
3B en WinsiBot. Lo siguiente es la velocidad, sin cambiar el archivo: un
kernel de varias columnas para el prefill. Para la generación, que las
tablas quepan en L1: puntos de 4 bits (16 KB por tabla, las dos en 32 KB)
cambian el formato, y se miden antes con la batería y la KL.

## 67. V12 de a cuatro entradas, y las tablas no eran todo

**El kernel de varias entradas.** `v12::filas_con` toma las entradas
contiguas (la `r` en `xq + r · 256 · bloques`, sus escalas en
`xe + r · bloques`) y, por cada tramo de 32 pesos, busca los 8 puntos una
sola vez y los usa para 4 entradas (`ENTRADAS_POR_PASADA`); las que sobran
van de a una por `fila_con`. Está en las mismas siete copias —Rust
(`avx2::filas::<4>`), ensamblador Win64 y System V (ymm6-13 para los ocho
acumuladores, ymm15 con los cuatro totales en f64), C, Zig, Fortran y Ada—
con la cuenta canónica de la §66, así que dan **lo mismo bit a bit** que la
referencia de a una entrada, también con escalas subnormales o en cero
(`v12::varias_entradas_dan_lo_mismo_que_una_por_una`, con 1, 4, 7 y 9
entradas). La de Ada sigue demostrada: GNATprove prueba ahora **477**
comprobaciones (eran 341), con `Filas4` incluida; hubo que escribir las
precondiciones con `and then` y acotar el total a ±5·10²² antes de pasar a
f32. `Fila` suma ahora cada bloque con `Acumular`, como `Filas4`: el
GNATprove 16.1 de la máquina deducía solo que la suma escrita a mano cabe en
f32, pero el 14.1 de CI no, y el primer push de la 0.15.0 falló ahí. Las
operaciones y su orden son los mismos, así que el resultado no cambia.

**La velocidad**, con la máquina libre (7% de CPU ajena durante la corrida,
y el Q3_K_M da los mismos 10,2 tok/s que en la §66). Por matriz, 64
entradas, capa 18:

| | ffn_up | ffn_down | attn_q |
|---|---:|---:|---:|
| V12 de a una (64 × la de una entrada) | 36,9 ms | 45,2 | 20,0 |
| **V12 de a cuatro, Rust** | **17,6** | **18,4** | **9,0** |
| V12 de a cuatro, ensamblador / C | 20,1 / 18,5 | 17,9 / 19,7 | 9,5 / 8,9 |
| V12 de a cuatro, Zig / Ada / Fortran | 39 / 58 / 180 | 38 / 59 / 181 | 16 / 25 / 79 |
| Q4_K | 9,7 | 11,5 | 4,4 |
| Q3_K | 10,6 | 10,9 | 5,1 |

- **El prefill por matriz va 2,1-2,5 veces más rápido**, pero sigue 1,7-1,8
  veces por detrás de Q3_K.
- En el modelo entero el prefill baja de 3.265 a **2.466 ms** (−24%; el
  Q3_K_M, 1.051). Que baje mucho menos que las matrices no está explicado.
  El decode no cambia, porque el kernel de una entrada es el mismo: dio
  6,0 tok/s, con corridas de 4,6 a 6,4.
- La de Ada, de a cuatro, va casi 4 veces más rápido que de a una; la de
  Fortran casi no gana. Las dos siguen para verificar, no para correr.

**¿Cuánto frenan las tablas?** Antes de cambiar el formato se probó con el
mismo kernel y los índices recortados a los primeros 2.048 o 1.024 puntos.
Con 2.048 puntos, las dos tablas ocupan 32 KB en total, lo mismo que
ocuparían con puntos de 4 bits. Una entrada, en Rust:

| | ffn_up | ffn_down | attn_q |
|---|---:|---:|---:|
| 4.096 puntos (64 KB) | 0,577 ms | 0,706 | 0,312 |
| 2.048 puntos (32 KB) | 0,551 (−5%) | 0,614 (−13%) | 0,240 (−23%) |
| 1.024 puntos (16 KB) | 0,542 (−6%) | 0,592 (−16%) | 0,238 (−24%) |
| Q3_K | 0,321 | 0,319 | 0,139 |

La L1 explica entre un 5% y un 23% del tiempo, no la mitad. Aun con las
tablas en L1, V12 queda 1,7-1,9 veces por detrás de Q3_K. Lo que más pesa
es **armar los puntos**: por cada tramo de 32 pesos, ocho lecturas sueltas
y sus inserciones en el registro, contra un desempaquetado de bits en Q3_K.
La §66 lo había atribuido a la caché, y lo reforzaba con que, con un solo
hilo por núcleo, iba más lento. Pero eso indica latencia, sin decir de
dónde viene.

**Los puntos en menos bits**, por si después sirven
(`examples/measure_v12_points.rs`): las mismas dos tablas llevadas a grillas
de 4, 5 y 6 bits por coordenada, con el error de la criba de la §60 (sin la
Hessiana), en gaussianas y en tres matrices giradas del 0,5B:

| puntos | gaussianas | matrices reales |
|---|---:|---:|
| i8 (el formato de hoy) | 0,0290 | 0,0284-0,0291 |
| 6 bits, recorte 0,75 | 0,0291 | 0,0284-0,0292 |
| 5 bits, recorte 0,75 | 0,0292 | 0,0285-0,0293 |
| 4 bits, recorte 0,75 | 0,0298 | 0,0290-0,0298 |
| 4 bits, recorte 1 | 0,0303 | 0,0298-0,0304 |

Ningún punto se junta con otro: quedan los 4.096 + 4.096 en todos los
casos. Con 4 bits el error de los pesos sube un 3%.

**La decisión**:
- El kernel de varias entradas queda.
- **El formato no cambia a puntos de 4 bits.** Ganaría como mucho un 23% en
  una matriz y un 5% en otra, a cambio de un 3% más de error y de volver a
  empaquetar el modelo (2 h 43 min).
- Lo siguiente es abaratar cómo se arman los puntos. Primero hay que medir
  con un perfilador en qué instrucciones se va el tiempo, y después probar
  alternativas: `vpgatherqq`, o dos tramos intercalados para esconder la
  latencia.

## 68. Dónde se va el tiempo del kernel de V12: todavía no se sabe

`examples/measure_v12_kernel.rs` corre variantes del producto de una fila
sobre las mismas tres matrices de la capa 18, con un hilo, para contar
nanosegundos por tramo de 32 pesos sin que el otro hilo del núcleo esconda
nada. Las variantes que dan el resultado de verdad se comparan bit a bit
con la referencia, y todas pasan. Con 12 hilos la máquina no estuvo lo
bastante quieta y esos números variaron mucho de una corrida a otra; los de
un hilo se repitieron en dos corridas.

| ns por tramo, 1 hilo | ffn_up | ffn_down | attn_q |
|---|---:|---:|---:|
| V12 del motor | 4,52 | 4,53 | 4,43 |
| los puntos de una tabla de 64 (siempre en L1) | 4,12 | 4,42 | 4,01 |
| sin leer tablas (el punto es el índice) | 3,98 | 4,01 | 4,02 |
| `vpgatherdq` | 15,5 | 15,6 | 19,4 |
| escalas con F16C dentro del bucle | 4,41 | 4,38 | 4,41 |
| + índices leídos como u16 | 4,41 | 4,31 | 4,64 |
| + el valor absoluto de x calculado una vez por entrada | 4,53 | 4,56 | 4,42 |
| + puntos con `vpbroadcastq` y `vpblendd` | 4,70 | 4,58 | 4,42 |
| Q4_K | 1,76 | 2,84 | 1,79 |
| Q3_K | 1,86 | 2,06 | 1,80 |

- **`vpgatherdq` va 3,5 veces más lento.** Lo más probable es la mitigación
  de Downfall (GDS) del microcódigo de Comet Lake, que vuelve lentas las
  instrucciones gather, aunque no se comprobó. Queda descartado en esta
  máquina.
- **Las tablas pesan un 10%, como mucho.** Si los puntos siempre están en
  L1, el kernel gana entre un 2% y un 10%, y sin leer ninguna tabla gana
  entre un 9% y un 12%. Confirma la §67.
- **Los recortes no ganan.** Dar menos vueltas para decodificar los
  índices, no recalcular |x| y no usar el puerto de mezclas dan lo mismo o
  un poco menos.
- **Lo que no cierra.** El bucle tiene unas 48 instrucciones por tramo
  (contadas en el ensamblador que sale de Rust): 13 lecturas, unas 20 de
  enteros para los índices, 6 mezclas y 9 cuentas vectoriales. A 4 por
  ciclo, eso da unos 12 ciclos; lo medido son unos 18 a 4 GHz. Q3_K hace el
  mismo tramo en unos 7,5. Ni las tablas, ni el decodificado de los
  índices, ni el puerto de mezclas explican la diferencia por separado.
  Hace falta leer los contadores del procesador (VTune), en vez de seguir
  probando a ciegas.

**La decisión**: el kernel del motor no cambia. Ninguna variante ganó, y
`measure_v12_kernel` queda para repetir la prueba.

## 69. Los contadores del procesador: V12 hace tres veces más instrucciones

La §68 pedía un perfilador con contadores. VTune no se instaló: Windows ya
trae `wpr` y `tracerpt`, que leen los contadores del procesador sin nada de
terceros. `scripts/pmc.wprp` pide cinco contadores: instrucciones
terminadas, ciclos de núcleo, ciclos de referencia, fallos de la caché de
último nivel (LLC) y saltos mal predichos. Cada contador deja una muestra
cada cierta cantidad de eventos: un millón para los tres primeros y diez
mil para los otros dos. `scripts/measure_pmc.ps1` hace lo siguiente con
cada variante:

1. Corre `measure_v12_kernel --solo=<variante>` con un hilo sobre ffn_up.
2. Espera a que termine de preparar.
3. Graba ocho segundos de cálculo.
4. Pasa la grabación a CSV con `tracerpt`.

Solo cuentan las muestras cuyo puntero de instrucción cae dentro del exe
del banco. Las de todos los hilos del proceso dan lo mismo, con menos del
1% de diferencia. Hay que correrlo como administrador.

| por tramo de 32 pesos, 1 hilo | ns | GHz | ciclos | instrucciones | por ciclo | fallos de LLC | saltos mal predichos |
|---|---:|---:|---:|---:|---:|---:|---:|
| V12 del motor | 4,88 | 3,98 | 19,4 | 61,0 | 3,14 | 0,155 | 0,015 |
| puntos de una tabla de 64 | 4,53 | 4,03 | 18,3 | 59,6 | 3,26 | 0,237 | 0,014 |
| sin leer tablas | 4,36 | 4,02 | 17,5 | 35,4 | 2,02 | 0,262 | 0,001 |
| Q3_K | 1,95 | 4,00 | 7,8 | 21,1 | 2,70 | 0,163 | 0,001 |
| Q4_K | 1,88 | 3,99 | 7,5 | 19,9 | 2,65 | 0,225 | 0,002 |

Otros programas ocupaban entre el 28% y el 60% de la CPU (lo avisó el
banco), así que los nanosegundos salieron un 0-8% más altos que en la §68.
Los cocientes (instrucciones por tramo, instrucciones por ciclo y fallos
por tramo) dependen poco de eso.

- **No es la frecuencia.** Todas las variantes corren a 4,0 GHz, el turbo
  de todos los núcleos del i5-10400.
- **No es la memoria.** V12 falla en LLC 0,16 veces por tramo, lo mismo
  que Q3_K. Es el flujo de los pesos, que la precarga ya trae a tiempo.
- **No son los saltos.** Hay uno mal predicho cada 70 tramos.
- **Son las instrucciones.** V12 ejecuta 61 por tramo y Q3_K 21. Las 48
  de la §68 eran solo las del bucle interior: faltaban las de cada entrada
  y cada fila. Y no se ejecutan a 4 por ciclo, como suponía la §68, sino a
  3,1. Ese ritmo ya es alto para Comet Lake, porque las lecturas, las
  mezclas y las cuentas vectoriales compiten por los mismos puertos. Con
  61 instrucciones a 3,1 por ciclo salen los 19,4 ciclos medidos, así que
  la diferencia que «no cerraba» queda explicada.
- **Sin tablas, el decodificado sigue costando.** Sin leer ninguna tabla,
  el tramo baja a 35 instrucciones, pero el ritmo cae a 2,0 por ciclo:
  queda una cadena de dependencias en el decodificado de los índices. Por
  eso quitar las tablas ganó solo un 12%.

**La decisión**: el formato no cambia (§67). Para acercar V12 a Q3_K hay
que bajar las instrucciones por tramo, y lo primero es el decodificado de
los índices de 12 bits. Hoy son unas 20 operaciones de enteros por tramo;
se puede probar a desempacar ocho índices a la vez en registros
vectoriales, con `vpshufb` y desplazamientos. La meta es unas 35
instrucciones por tramo, cerca de 11 ciclos, en vez de 19. Como todo
kernel nuevo, se escribirá también en Zig, C, ASM, Fortran y Ada, y se
medirá contra Rust con la máquina libre.

## 70. Menos instrucciones no alcanzó; dos filas a la vez, sí

La §69 proponía bajar instrucciones por tramo. Se probó en
`measure_v12_kernel`, con variantes que dan lo mismo bit a bit que la
referencia:

| tiempo contra el motor, 1 hilo | ffn_up | ffn_down | attn_q |
|---|---:|---:|---:|
| puntos y entrada en i16 (`vpmaddwd`, unas 41 instrucciones en vez de 47) | 0,91-1,02 | 0,91-0,94 | 0,95-1,06 |
| los puntos buscados 1, 2 o 4 tramos antes | 1,09-1,32 | 1,09-1,37 | 1,09-1,41 |
| **2 filas a la vez, misma entrada** | **0,85-0,86** | **0,84-0,85** | **0,83-0,84** |
| 3 filas a la vez | 0,83-0,91 | 0,82-0,83 | 0,82-0,84 |
| 4 filas a la vez | 0,87-0,92 | 0,85-0,87 | 0,86-1,06 |
| 2 y 3 filas en i16 | 0,90-1,02 | 0,90-0,94 | 0,93-1,06 |

Son tres corridas. Una tuvo un 22% de la CPU ocupada por otros programas y
dos tuvieron la CPU al 100%, por gnatprove y por Bforthen. Los nanosegundos
de cada corrida no sirven para compararse entre sí, pero el cociente contra
el motor, medido en la misma corrida, se repitió.

- **Las instrucciones no eran el límite.** La versión en i16 ahorra
  `vpsignb` y `vpmaddubsw`, y junta los puntos con `vinserti128` desde
  memoria, que no usa el puerto de mezclas. Hace unas 41 instrucciones en
  vez de 47 y tarda lo mismo. Los saltos alineados contra el «JCC erratum»
  de Intel (`-x86-branches-within-32B-boundaries`) tampoco cambian nada.
- **El perfil no tiene un pico.** El banco tiene ahora un perfilador propio
  (`--perfil`): otro hilo frena al que calcula cada milisegundo y anota con
  `GetThreadContext` en qué instrucción quedó. No hace falta ser
  administrador. Las muestras se reparten casi parejo por las 48
  instrucciones del bucle, con picos chicos en los `vpmaddubsw`, que son los
  que esperan los puntos. `dumpbin /disasm`, que viene con las herramientas
  de MSVC que Rust ya usa, traduce las direcciones.
- **Lo que gana es solapar filas.** Cada tramo encadena el índice, la tabla,
  el armado y las dos cuentas, unos 25-30 ciclos. Con una fila, el
  procesador solapa pocos tramos. Con dos filas, las cadenas son
  independientes y una avanza mientras la otra espera; además, `x` y `|x|`
  se leen una vez. Gana un 14-17%. Con cuatro filas faltan registros y gana
  menos. Adelantar los puntos dentro de una misma fila tendría que hacer lo
  mismo, pero LLVM guarda la cola en la pila y pierde.
- **La «tabla de 64» y «sin tablas» de la §68 no eran buenas referencias.**
  «Sin tablas» arma los registros desde registros de enteros (`vmovq` y
  `vpinsrq`), unas 14 operaciones en el puerto de mezclas, así que se traba
  por otro lado.

**La decisión**: el decode de V12 pasa a dos filas por llamada. Es un
kernel nuevo, así que va en las siete copias. Se hará con la máquina libre,
para medir también los tok/s del modelo entero. La entrada en i16 queda
descartada.

## Cifras que hubo que corregir

Se listan porque una cifra mal medida dirige el trabajo hacia el lado
equivocado, y todas estas lo hicieron un rato.

| se dijo | era | por qué |
|---|---|---|
| el bucle de V12 tiene 48 instrucciones por tramo y debería tardar 12 ciclos | ejecuta 61, a 3,1 por ciclo: 19,4 ciclos | se contaron solo las del bucle interior en el ensamblador y se supuso un ritmo de 4 por ciclo; los contadores de `wpr` dieron las dos cifras (§69) |
| el kernel de V12 espera a las tablas, que no caben en L1 | con las tablas en 32 o 16 KB gana entre un 5% y un 23%; sigue 1,7-1,9 veces por detrás de Q3_K | que un hilo por núcleo fuera más lento indicaba latencia, no de dónde venía; casi todo el tiempo se va en armar los puntos (§66, §67) |
| los dos diccionarios de 12 bits leen a la velocidad de Q4_K (0,74-1,02x) | en el modelo entero, 7,0 tok/s contra 10,2 del Q3_K_M; el kernel va a la mitad de Q4_K | se comparó una matriz sola «en frío», donde Q4_K también esperaba a la RAM; en caliente ya daba 0,56 ms contra 0,27-0,35 (§59, §66) |
| Qwen3-4B con los diccionarios de 12 bits: 12/15 | **13/15** | la clave aceptaba «pajaro» y no «pájaro» (§65) |
| los diccionarios de 12 bits sin la métrica rompen el modelo (KL 0,995) | una sola fila rota por la compensación; con λ = 0,1 dan 0,212 | el amortiguado de GPTQ, 0,01, sobreajusta a los 8 trozos de calibración (§62) |
| E8 residual en el 0,5B: KL 0,210 | 0,2305 con la calibración de hoy, y 0,1898 con λ = 0,1 | la calibración leía archivos del repo que cambian con cada edición (§62) |
| KL del 0,5B de 1,23 a 1,69 en las cuantizaciones de 3 y 4 bits | 0,11 a 0,48, las de la §46 | el caché en Q8_0 fijaba el equilibrio de las claves con un solo token (§61) |
| el diccionario de E8 no frena el kernel: en L1 da casi lo mismo | en enteros, con el diccionario en L1 va 2,2 veces más rápido | se probó en la versión en f32, donde manda la conversión, y no en la de enteros (§59) |
| los kernels de Q5_0 y Q8_0 de la §49 están al límite: 18,4 GB/s en el forward | por núcleo iban a la mitad de lo que podían, por una dependencia falsa que puso LLVM; en el forward no se veía porque manda la RAM | solo había una copia, en Rust; la de C, con el mismo algoritmo, fue al doble (§56) |
| el unigram hace que daiss aprenda mejor: 1,759 contra 1,848 bits por byte | a 10 minutos sí; a 1.500 pasos empata (1,686 contra 1,670 en todo el texto de prueba) | se midió temprano en la curva, donde el unigram va adelante (§54) |
| las claves en Q8_0 fallan con cabezas de 64 y van bien con las de 128 | el 1,5B tiene cabezas de 128 y perdía (KL 0,0079); lo que manda son los canales atípicos, y equilibrarlos lo arregla | la regla salía de tres modelos; el cuarto la tiró (§53) |
| el equilibrio por el máximo falla con prompts cortos | con 16 tokens de prefill da igual que con 64 (0,0026 contra 0,0031 en el 0,5B) | era la explicación de una respuesta de la batería; se midió y no era (§53) |
| los n-gramas hacen el motor un 6% más lento en una explicación libre | **más rápido**: 7,10 s contra 7,73 para 96 tokens | `measure_generation` medía con «Hola.» y restaba un pedido que paraba por el máximo a uno que terminaba solo; el bucle viejo hacía un forward de más en uno y no en el otro (§52) |
| el 0,5B como borrador da 1,11x | **1,03x** medido de punta a punta | la cuenta usaba la aceptación de las conversaciones (75,5%; en prompts nuevos, 70%) y el borrador a 20 ms (por ronda cuesta 26,9, porque a veces procesa 2 tokens) (§50) |
| el 0,5B no va al ritmo de la RAM por sincronizar hilos en matrices chicas y por la capa de salida | la salida es el 15%; lo demás era **Q5_0 sin kernel fusionado**, a 4,7 GB/s | se supuso sin pasar el 0,5B por `measure_decode`, que lo mostró en una línea (§49) |
| el 0,5B como borrador acierta el 28-50% | **76%** contra el máximo del 3B | se comparó contra el texto muestreado, y con verificación voraz cuenta el máximo del grande (§48) |
| verificar 4 posiciones cuesta ~1,5 tokens y la ronda ~2,5-2,7 | 4 posiciones cuestan **1,94** tokens en el motor propio | era una estimación desde el prefill; se midió (§48) |
| E8 con la Hessiana: un tercio de la KL de Q2_K | en el 3B, KL 0,66 contra 0,91, pero **peor** en el texto de otro tema (1,14 contra 0,80) y 1/15 contra 7/15 en la batería | el texto «aparte» era del Quijote, como la calibración (§43) |
| E8 simulado en el 0,5B entero: 5/15, KL 0,43 | eran solo las 24 `ffn_down`; con las 168 matrices, E8 da KL 3,47 y con la Hessiana, secuencial y en su métrica, 1,20 | `simular` pedía filas múltiplo de 256 y el 0,5B tiene 896 (§42) |
| 6,1 tok/s de generación | ~25 tok/s | se dividían tokens por el tiempo **total**, con respuestas de 1-2 tokens donde el prefill domina |
| al 30% del techo de memoria | el 3B está al **51%** | el 30% era del 0,5B |
| el techo es 37,5 GB/s y el 3B está al 51-66% | la RAM es DDR4-2133: **~30 GB/s medidos**, y el 3B está al ~82% | el 37,5 nunca se midió en esta máquina; el máximo teórico de la RAM instalada es 34,1 (§33) |
| la brecha del decode es sincronizar los hilos | **2%** | era la sospecha de todos; se midió con las mismas 145 pasadas paralelas del forward, sin cálculo (§33) |
| el 1,5B es el punto dulce | no lo es | la prueba de 6 preguntas no tenía resolución |
| la capa de salida explica la especulativa lenta | es el 15% | la causa es el coste de descuantizar cada k-quant, que se paga por fila |
| el motor está limitado por cálculo | **sigue siendo cierto**, y se confirmó midiendo | la "corrección" que lo negaba duró medio día: dos kernels la desmintieron (§10) |
| el escalado de hilos no tiene explicación | sí la tiene, para el decode | las matrices que no entran en L3 no escalan, y son el 89% de los pesos (§10) |
| candle comparte los pesos entre instancias | **931 MB cada una** | el parseo de `tasklist` estaba roto y daba 0,0 MB |
| la matmul propia le gana 2,10x a candle a 8 filas | **1,19x a 1,30x** sobre Q4_K, 1,05x a 1,12x sobre Q3_K | la cifra salió de una pasada cuya columna de candle marcó 7,717 ms donde el mismo código sin tocar marca hoy 2,5 a 4,3; no es reproducible y la causa no quedó establecida (§15) |
| el camino de enteros le gana siempre al de `f32` | **depende del formato**: en Q3_K gana el de enteros, en Q4_K gana `f32` desde 2 filas | quitar la comprobación de límites le aprovechó más al de `f32` (§15) |
| el sub-bloque de 16 encarece el kernel | lo **abarata**: 1,07 contra 1,52 ms | era una conjetura sobre el coste de `setr_ps`, nunca medida (§15) |
| escribir modelos es lento por el generador | es **el disco**: F: hace 41 MB/s y escribíamos a 35 | dos hipótesis seguidas sobre el código, ninguna medida; el disco no se midió hasta el final (§17) |
| el mapeo pierde 1,4x al releer el mismo tensor | **no hay diferencia**: 1,17x, 0,93x, 1,04x | se comparó entre procesos distintos, que es lo que §15 prohíbe (§18) |
| escribir el kernel fusionado no vale la pena porque candle ya lo tiene | **1,16x a 1,44x** sobre nuestro camino, y el caso de una fila de 0,55x a 0,85x contra candle | era un pronóstico y no una medición; Q4_K no necesita el rodeo del signo, que es lo que el pronóstico no vio (§11) |
| el microkernel con bloqueo de registros es la primera oportunidad del ensamblador | **es 20% más lento**, y por el patrón de acceso, no por los registros | se escribió y se midió: 12 de 16 registros, cero volcados, y cuatro flujos entrelazados donde antes había uno contiguo (§5) |
| adelantar el cálculo de las escalas fuera del bucle no sirve, LLVM ya lo hace | cierto, pero la conclusión era otra: **vectorizarlo da 1,90x** | adelantar las mueve, no las quita; se midió lo primero y se dio por cerrado lo segundo sin probarlo (§11) |
| los umbrales de `matmul_auto` | **los tres cambiaron** al duplicarse la velocidad del kernel | eran correctos para el kernel de entonces; un umbral medido hay que volver a medirlo cuando cambia lo que mide (§11) |

---

## Lo que no se pudo explicar

> **Explicado en §33**: no es sincronización (cuesta el 2%). Un hilo solo ya lee
> 19 GB/s de los ~30 que da la RAM, y con 4 hilos se satura. Lo que de verdad se
> perdía estaba en los kernels, y la precarga de filas recuperó parte.

**El escalado de hilos.** De 1 a 6 núcleos se obtienen 2,6x, no 6x:

| hilos | decode | núcleos efectivos | CPU consumida |
|---:|---:|---:|---:|
| 1 | 9,86 tok/s | 0,98 | 32,9 s |
| 6 | 25,58 | 4,06 | 53,2 s |
| 12 | 26,08 | 6,23 | 81,8 s |

Se encontró un factor —`with_min_len(128)` en el reparto de candle impide
partir las proyecciones K y V, de 256 columnas, en más de 2 trozos— pero K+V
son ~1,4% de los parámetros y eso explica ~3%, no la brecha.

Diagnosticarlo pide un perfilador de verdad. Con el 3B al 51% del techo, el
margen restante es menos de 2x.

De 6 a 12 hilos se gana **2%** y se gasta **54% más de CPU**: los dos hilos de
un núcleo compiten por la misma unidad vectorial. Por eso el pool se fija a los
núcleos físicos.

---

## Apéndice: las investigaciones recibidas, una por una

Cuatro análisis entraron al proyecto desde fuera. Esto es qué se tomó de cada
uno y qué no, para que no haya que releerlos para saberlo.

### A. Políglota: Zig, D, C/C++, ASM, código máquina

**Lo que proponía**: un dueño por responsabilidad, en el lenguaje que mejor la
sirva, con una frontera única y estable entre ellos.

**Lo que se tomó**: la arquitectura entera. `src/kernels/mod.rs` es esa
frontera: una firma, tres implementaciones, elección en tiempo de ejecución y
`COSXAMIX_KERNEL` para forzar una. Rust manda y es el dueño de la memoria; nadie
más asigna ni libera.

**Lo que no**: D (punto 4) y ASM por ahora (punto 5). La afirmación de que Zig
ganaría en velocidad **no se cumplió** — pierde 3-8% en x86 — pero se queda por
cobertura, que es un argumento mejor que el original.

**Lo que corrigió una cifra del análisis**: decía que cruzar la FFI cuesta
"menos de 1,5 ns" sin respaldo. Medido con funciones vacías: ~0,8 ns. Acertaba.

### B. Arquitectura de un runtime de IA

**Lo que proponía**: tener el modelo cargado y caliente en vez de arrancarlo por
petición; caché de atención reutilizable entre turnos; procesar peticiones por
lotes; un gestor que decida qué modelo vive en RAM.

| pieza | estado |
|---|---|
| modelo caliente entre peticiones | **hecho** — `MotorCandle` lo mantiene cargado |
| caché de atención por conversación | **hecho** — punto 7, con LRU y prefijo común |
| procesar el delta por lotes | **hecho** — vino de arreglar la máscara causal, 5422 → 4772 ms |
| gestor de varios modelos en RAM | **pendiente** — hoy carga uno ([ROADMAP](ROADMAP.md) §4) |
| lotes entre peticiones distintas | **pendiente** — las sesiones se intercalan, no se agrupan |

El diagnóstico de fondo era correcto y es el que más rindió: el caché de sesión
hizo que intercalar conversaciones pase de costar +76% a costar nada.

### C. Modelos pequeños, cuantizado agresivo, especulativa

**Lo que proponía**: bajar a un modelo pequeño, cuantizar fuerte, y recuperar
velocidad con decodificación especulativa.

**Lo que se tomó**: el cuantizado agresivo, sí — Q3_K_M acierta lo mismo que Q4
con 363 MB menos (punto 9).

**Lo que se dio vuelta**: la dirección del tamaño. La propuesta empujaba hacia
abajo; medido, el 3B acierta 10/15 contra 7/15 del 0,5B, y el proyecto se queda
con el grande. Lo que hay que hacer chico es el **runtime**, no el modelo.

**Lo que se midió y se borró**: la especulativa, 1,91x más lenta (punto 10). Y
el kernel fusionado propio, que no se escribió porque candle ya lo tiene (punto
11). Las dos promesas más grandes del análisis fueron las dos que no sobrevivieron.

### D. QNLP, DisCoCat y redes de tensores

**Lo que se tomó**: el diagnóstico de los tokenizadores y el desmontaje del
"token cuántico", que son correctos y están resumidos en el punto 13. Y la idea
de comprimir por rango bajo, acotada al único sitio donde hoy rinde: la matriz
de salida ([ROADMAP](ROADMAP.md) §2).

**Lo que no**: la ruta cuántica, por fuera de alcance, y la cifra de cinco
órdenes de magnitud, que no está medida a escala real. Las redes de tensores
quedan aplazadas por una razón concreta y no por desconfianza: atacan la memoria,
y el motor está limitado por cálculo.
