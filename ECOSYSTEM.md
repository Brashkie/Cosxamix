# Los proyectos hermanos

Cosxamix no está solo. Es una pieza de una familia de proyectos con la misma
filosofía: **crear fórmulas propias y medirlas, en vez de aceptar lo que ya
existe como límite**. Todo corre en hardware común sin tarjeta gráfica, ocupa
lo menos posible en disco, RAM y CPU, y se escribe en varios lenguajes de
sistemas (Rust, ensamblador, C, Zig, Fortran y Ada/SPARK). Todos son software
libre, GPL-3.0-or-later.

Cada proyecto vive en su propio repositorio, y ninguno depende del código de
otro: se conectan por formatos y protocolos.

| proyecto | qué es | estado |
|---|---|---|
| **WinsiBot** | el bot de WhatsApp que usa Cosxamix para responder | en marcha |
| **Cosxamix** | este repositorio: el runtime de IA sin GPU | en marcha |
| **[Bforthen](https://github.com/Brashkie/Bforthen)** | el motor que descubre fórmulas y algoritmos | en marcha |
| **QCML** | el formato de modelos que quiere superar a GGUF | planeado |
| **Mosculs** | el modelo que crea 3D, 2D, animaciones y efectos | planeado |
| **Fragaml** | el motor de videojuegos hecho de fórmulas, sin GPU | planeado |

```
                 Bforthen ── busca fórmulas ──┬──────────────┐
                                              ▼              ▼
 WinsiBot ── pide respuestas ──▶ Cosxamix ◀── QCML     Fragaml (motor)
                                    │      (comprime         ▲
                                    │       los modelos)     │ dibuja
                                    └── corre ──▶ Mosculs ───┘
                                                  (escribe la escena)
```

---

## Bforthen

**[github.com/Brashkie/Bforthen](https://github.com/Brashkie/Bforthen)**: un
motor autónomo que **crea matemática nueva**. Genera millones de fórmulas y
algoritmos candidatos, los evalúa a gran velocidad, descarta los equivalentes
y conserva solo lo que resiste la verificación. Cada resultado queda como
`DEMOSTRADO`, `CONJETURA` o `DESCARTADO`, sin excepciones: la búsqueda
propone y la verificación decide.

Ya redescubre por sí solo lo conocido, que es la prueba de que se le puede
creer cuando dice que algo es nuevo:

- la multiplicación de matrices 2×2 con 7 productos (Strassen) y la de 3×3
  con 23 (Laderman);
- las redes de ordenación de tamaño óptimo;
- las fracciones continuas de Euler, Brouncker y Apéry;
- fórmulas de sucesiones (Motzkin, desarreglos, Pell) demostradas para todo
  `n` con el método de Zeilberger.

Y ya pasó de redescubrir a igualar los mejores resultados conocidos. En
multiplicación de matrices llega a 26 productos en 2×4·4×4, 29 en 3×3·3×4,
49 en 4×4·4×4, 38 en 3×4·4×4, 36 en 3×3·3×5 (con coeficientes enteros) y
**93 en 5×5·5×5**. Esa última la logra en 87 s, buscando solo algoritmos con
simetría cíclica. En 4×4·4×5 (62) y 4×5·5×5 (78) queda a uno y dos productos
del récord. Cada algoritmo se comprueba con las ecuaciones de Brent en Rust y
otra vez en Fortran. Completó una corrida autónoma de 24 h con 56 hallazgos,
0 errores y 0 discrepancias contra su referencia en SPARK (169/169
comprobaciones).

**Qué puede darle a Cosxamix.** Cosxamix busca fórmulas para guardar pesos
con menos bits (ROADMAP §12), y la §59 de [DECISIONES](DECISIONES.md) midió
que lo que frena al formato más fiel, E8 residual, es su diccionario de 455
KB, que no entra en la caché. Una idea para más adelante: que Bforthen busque
reglas cortas `índice → punto` que se acerquen a E8 **sin tabla**, y que
Cosxamix las mida con su kernel. Para el formato de hoy, V12, la idea rinde
menos: sus tablas caben en L2 y la §69 midió que sacarlas gana un 12% como
mucho, porque lo que lo frena es la cadena de instrucciones de cada tramo. Lo
que Bforthen no puede hacer es encontrar una fórmula para los pesos mismos:
después del giro de Hadamard son casi ruido gaussiano.

Los algoritmos de matrices tampoco sirven, por ahora. En el decode se
multiplica una matriz por un vector, donde no hay productos que ahorrar. En
el prefill sí hay matriz por matriz, pero lo caro no es multiplicar sino
armar los puntos de los pesos, y un algoritmo tipo Strassen arma más.

## QCML

*Quantum Compression for Machine Learning*: un formato propio de modelos
(`.qcml`) que quiere **superar a GGUF en todos los aspectos**, medido aspecto
por aspecto. Guarda las matrices como redes de tensores —la matemática de los
estados cuánticos, sin cómputo cuántico— y lleva al archivo lo que Cosxamix
aprenda a comprimir. El plan está en [ROADMAP](ROADMAP.md) §11.

## Mosculs

Un modelo de IA que **crea** escenas 3D, dibujos 2D, animaciones y efectos a
partir de un pedido en lenguaje natural. Hay modelos grandes que ya lo hacen
escribiendo scripts de Python para Blender y renderizando con GPUs en la
nube. Mosculs quiere lo mismo con otras tres condiciones: **gratis** para
quien lo use, **sin Python** y **sin GPU**.

```
pedido ──▶ Mosculs: escribe la receta ──▶ verificador ──▶ conversor ──▶ .glb / .svg
                                                                      ├─▶ Blender lo importa
                                                                      └─▶ Fragaml lo dibuja
```

- **Solo crea, no ejecuta.** Mosculs escribe una receta declarativa —qué
  objetos, dónde, con qué material, cómo se mueven, qué hace la cámara—, no
  código. Una receta mala da una escena fea; nunca un programa que haga algo
  en la máquina de nadie. Y se puede verificar antes de dibujarla.
- **Formatos abiertos.** Un conversor propio, en un lenguaje de sistemas,
  pasa la receta a **glTF 2.0** (3D con materiales, huesos, animación y
  cámaras) o a **SVG** (2D). Blender los importa sin una línea de Python, y
  cualquier otro programa también.
- **Chico.** El modelo solo aprende su propio formato, no un lenguaje de
  programación ni la API entera de un programa. Eso es lo que permite un
  modelo de pocos millones de parámetros que corra en la CPU del usuario,
  servido por Cosxamix y comprimido con QCML.
- **Alto nivel.** Escribir vértices de a uno sale mal; la receta habla de
  formas, posiciones y movimientos, y el detalle lo ponen fórmulas en el
  conversor.

Lo difícil, dicho desde el principio: los datos de entrenamiento (muchos
pares de «pedido → receta», que pueden salir de un generador procedural
propio), y que un modelo especializado no va a tener la amplitud de uno
general enorme. Va a hacer muy bien lo que entre en su receta, y la receta
puede crecer.

## Fragaml

Un motor de videojuegos que **no copia el camino tradicional**. Los motores
conocidos son pesados porque guardan y mueven píxeles, texturas y millones de
triángulos, y para eso necesitan una tarjeta gráfica. Fragaml busca
reemplazar esos datos por **fórmulas**, con el mismo método que Cosxamix:
proponer, medir y quedarse con lo que gana.

Por dónde empezar, todo en CPU:

- **Geometría como fórmula.** Funciones de distancia con signo (SDF): un
  objeto es la función que da la distancia a su superficie. Se combinan con
  uniones, cortes y mezclas suaves, y un mundo entero puede pesar KB.
- **Texturas como fórmula.** Ruido procedural, patrones y materiales
  calculados en vez de imágenes guardadas. Bforthen puede buscar fórmulas
  nuevas para esto.
- **No recalcular lo que ya se sabe.** Reusar el fotograma anterior, calcular
  a menos resolución y reconstruir, y gastar donde hay movimiento: la misma
  idea que el caché de atención y el borrador de n-gramas de Cosxamix.
- **Luz con fórmulas cerradas** en vez de trazar rayos por fuerza bruta.
- **Kernels en varios lenguajes**, medidos contra Rust, como en Cosxamix.

El límite, también dicho desde el principio: el realismo fotográfico en
tiempo real es justo lo que más pide una GPU. Fragaml apunta a un estilo
propio —2D, pixel art, low-poly, estilizado— donde las fórmulas en CPU pueden
llegar muy lejos.

El formato de escena que escribe Mosculs vive en Fragaml, que es quien lo
entiende y lo verifica.

---

QCML, Mosculs y Fragaml son planes y todavía no tienen código. Lo que diga
este documento sobre ellos es la intención, no algo medido.
