# Simulador RV32I

Implementación en Python 3 de un simulador de RISC-V RV32I para binarios crudos.

## Ejecutar

```bash
python3 rvsim.py programa.bin
```

Algunos ejemplos de ejecución de comandos:

```text
help
pc
step
step 5
regs all
regs x5 a0 ra sp
mem                 # muestra todas las direcciones escritas por stores
mem 0x1000 32
words 0x1000 7
run 100000
exit
```

## Qué implementa

- Memoria byte-addressable en formato little-endian.
- Carga de programa binario crudo en `0x00000000`.
- PC de 32 bits y 32 registros `x0..x31`; `x0` siempre vale cero.
- Ejecución paso por paso mediante `step`.
- Inspección de PC, registros y memoria.
- `mem` sin argumentos muestra las direcciones de memoria que fueron escritas por instrucciones `sb`, `sh` o `sw` durante la ejecución.
- Instrucciones obligatorias del anexo: loads, stores, OP-IMM, OP, branches, `lui`, `auipc`, `jal`, `jalr`.
- `ecall` y `ebreak` se tratan como parada limpia para facilitar pruebas.

## Ejemplos recomendados por el PDF

También se incluyen binarios crudos para los tres programas recomendados en el enunciado

Se pueden probar así:

### riscvtest

```bash
python3 rvsim.py pdf_examples/riscvtest.bin
```

Dentro del simulador:

```text
run 100
words 0x64 1
exit
```

Resultado esperado: la palabra en `0x64` debe ser `25` (`0x19`).

### Árbol simétrico

```bash
python3 rvsim.py pdf_examples/symmetric_tree.bin
```

Dentro del simulador:

```text
run 1000
regs a0
words 0x1000 7
exit
```

Resultado esperado: `a0 = 1`, porque el árbol `{6, 4, 4, 1, 2, 2, 1}` es simétrico.

### Quicksort

```bash
python3 rvsim.py pdf_examples/quicksort.bin
```

Dentro del simulador:

```text
run 10000
words 0x1000 7
exit
```

Resultado esperado: el arreglo queda ordenado en `0x1000` como `1, 2, 3, 4, 6, 8, 9`.
