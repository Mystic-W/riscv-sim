#!/usr/bin/env python3
"""
RV32I raw-binary simulator for CS3051 HW#6.

Implements the obligatory subset listed in the assignment:
- RV32I 32-bit base integer instructions from the appendix
- little-endian, byte-addressable memory
- raw binary loading at address 0x00000000
- step-by-step execution
- inspection of PC, registers and memory

Usage:
    python3 rvsim.py program.bin

Inside the prompt, type: help
"""

from __future__ import annotations

import shlex
import sys
from dataclasses import dataclass

MASK32 = 0xFFFFFFFF

ABI_NAMES = {
    "zero": 0, "ra": 1, "sp": 2, "gp": 3, "tp": 4,
    "t0": 5, "t1": 6, "t2": 7,
    "s0": 8, "fp": 8, "s1": 9,
    "a0": 10, "a1": 11, "a2": 12, "a3": 13, "a4": 14, "a5": 15, "a6": 16, "a7": 17,
    "s2": 18, "s3": 19, "s4": 20, "s5": 21, "s6": 22, "s7": 23, "s8": 24, "s9": 25, "s10": 26, "s11": 27,
    "t3": 28, "t4": 29, "t5": 30, "t6": 31,
}

REG_ABI = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2",
    "s0/fp", "s1", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7",
    "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
    "t3", "t4", "t5", "t6",
]


def u32(value: int) -> int:
    return value & MASK32


def i32(value: int) -> int:
    value &= MASK32
    if value & 0x80000000:
        return value - 0x100000000
    return value


def sign_extend(value: int, bits: int) -> int:
    value &= (1 << bits) - 1
    sign_bit = 1 << (bits - 1)
    return value - (1 << bits) if (value & sign_bit) else value


def parse_int(text: str) -> int:
    return int(text.replace("_", ""), 0)


def parse_reg(text: str) -> int:
    t = text.lower().strip()
    if t.startswith("x") and t[1:].isdigit():
        n = int(t[1:])
        if 0 <= n < 32:
            return n
    if t in ABI_NAMES:
        return ABI_NAMES[t]
    raise ValueError(f"Registro inválido: {text}")


class SimError(Exception):
    pass


class SparseMemory:
    """Sparse byte-addressable memory with 32-bit addresses.

    _data stores non-zero bytes currently present in memory.
    _written stores addresses written by STORE instructions during simulation.
    Program loading does not count as a runtime write, so mem with no args
    shows data produced/modified by the program, not the original code bytes.
    """

    def __init__(self) -> None:
        self._data: dict[int, int] = {}
        self._written: set[int] = set()

    def load_bytes(self, raw: bytes, start: int = 0) -> None:
        start = u32(start)
        for i, b in enumerate(raw):
            addr = u32(start + i)
            if b == 0:
                self._data.pop(addr, None)
            else:
                self._data[addr] = b
        self._written.clear()

    def read8(self, addr: int) -> int:
        return self._data.get(u32(addr), 0)

    def write8(self, addr: int, value: int) -> None:
        addr = u32(addr)
        value &= 0xFF
        self._written.add(addr)
        if value == 0:
            self._data.pop(addr, None)
        else:
            self._data[addr] = value

    def read16(self, addr: int) -> int:
        addr = u32(addr)
        return self.read8(addr) | (self.read8(addr + 1) << 8)

    def write16(self, addr: int, value: int) -> None:
        addr = u32(addr)
        self.write8(addr, value)
        self.write8(addr + 1, value >> 8)

    def read32(self, addr: int) -> int:
        addr = u32(addr)
        return (
            self.read8(addr)
            | (self.read8(addr + 1) << 8)
            | (self.read8(addr + 2) << 16)
            | (self.read8(addr + 3) << 24)
        )

    def write32(self, addr: int, value: int) -> None:
        addr = u32(addr)
        self.write8(addr, value)
        self.write8(addr + 1, value >> 8)
        self.write8(addr + 2, value >> 16)
        self.write8(addr + 3, value >> 24)

    def dump_bytes(self, addr: int, length: int) -> list[int]:
        return [self.read8(addr + i) for i in range(length)]

    def written_ranges(self) -> list[tuple[int, int]]:
        """Return contiguous ranges [start, end] of runtime-written byte addresses."""
        if not self._written:
            return []
        ranges: list[tuple[int, int]] = []
        ordered = sorted(self._written)
        start = prev = ordered[0]
        for addr in ordered[1:]:
            if addr == prev + 1:
                prev = addr
            else:
                ranges.append((start, prev))
                start = prev = addr
        ranges.append((start, prev))
        return ranges


@dataclass
class StepResult:
    old_pc: int
    instr: int
    text: str


class Simulator:
    def __init__(self) -> None:
        self.pc = 0
        self.regs = [0] * 32
        self.mem = SparseMemory()
        self.halted = False
        self.steps = 0

    def load_raw_file(self, filename: str) -> int:
        with open(filename, "rb") as f:
            raw = f.read()
        self.mem.load_bytes(raw, 0)
        self.pc = 0
        self.regs = [0] * 32
        self.halted = False
        self.steps = 0
        return len(raw)

    def _write_reg(self, rd: int, value: int) -> None:
        if rd != 0:
            self.regs[rd] = u32(value)
        self.regs[0] = 0

    @staticmethod
    def _check_aligned(addr: int, align: int, what: str) -> None:
        if addr % align != 0:
            raise SimError(f"Acceso no alineado para {what}: 0x{addr:08x}")

    def step(self) -> StepResult:
        if self.halted:
            return StepResult(self.pc, 0, "halted")

        if self.pc % 4 != 0:
            raise SimError(f"PC no alineado: 0x{self.pc:08x}")

        pc0 = self.pc
        instr = self.mem.read32(pc0)
        text = self.disasm(instr, pc0)

        # Common fields
        opcode = instr & 0x7F
        rd = (instr >> 7) & 0x1F
        funct3 = (instr >> 12) & 0x7
        rs1 = (instr >> 15) & 0x1F
        rs2 = (instr >> 20) & 0x1F
        funct7 = (instr >> 25) & 0x7F

        next_pc = u32(pc0 + 4)

        # EBREAK/ECALL are not part of the obligatory appendix, but treating them
        # as a clean stop makes small test programs easier to use.
        if instr == 0x00100073:
            self.halted = True
            self.steps += 1
            return StepResult(pc0, instr, "ebreak/halt")
        if instr == 0x00000073:
            self.halted = True
            self.steps += 1
            return StepResult(pc0, instr, "ecall/halt")

        if opcode == 0x03:  # LOAD: lb/lh/lw/lbu/lhu
            imm = sign_extend(instr >> 20, 12)
            addr = u32(self.regs[rs1] + imm)
            if funct3 == 0x0:      # lb
                self._write_reg(rd, sign_extend(self.mem.read8(addr), 8))
            elif funct3 == 0x1:    # lh
                self._check_aligned(addr, 2, "lh")
                self._write_reg(rd, sign_extend(self.mem.read16(addr), 16))
            elif funct3 == 0x2:    # lw
                self._check_aligned(addr, 4, "lw")
                self._write_reg(rd, self.mem.read32(addr))
            elif funct3 == 0x4:    # lbu
                self._write_reg(rd, self.mem.read8(addr))
            elif funct3 == 0x5:    # lhu
                self._check_aligned(addr, 2, "lhu")
                self._write_reg(rd, self.mem.read16(addr))
            else:
                raise SimError(f"LOAD inválido funct3={funct3} en 0x{pc0:08x}")

        elif opcode == 0x13:  # OP-IMM
            imm = sign_extend(instr >> 20, 12)
            shamt = (instr >> 20) & 0x1F
            if funct3 == 0x0:      # addi
                self._write_reg(rd, self.regs[rs1] + imm)
            elif funct3 == 0x1 and funct7 == 0x00:  # slli
                self._write_reg(rd, self.regs[rs1] << shamt)
            elif funct3 == 0x2:    # slti
                self._write_reg(rd, 1 if i32(self.regs[rs1]) < imm else 0)
            elif funct3 == 0x3:    # sltiu
                self._write_reg(rd, 1 if self.regs[rs1] < u32(imm) else 0)
            elif funct3 == 0x4:    # xori
                self._write_reg(rd, self.regs[rs1] ^ u32(imm))
            elif funct3 == 0x5 and funct7 == 0x00:  # srli
                self._write_reg(rd, self.regs[rs1] >> shamt)
            elif funct3 == 0x5 and funct7 == 0x20:  # srai
                self._write_reg(rd, i32(self.regs[rs1]) >> shamt)
            elif funct3 == 0x6:    # ori
                self._write_reg(rd, self.regs[rs1] | u32(imm))
            elif funct3 == 0x7:    # andi
                self._write_reg(rd, self.regs[rs1] & u32(imm))
            else:
                raise SimError(f"OP-IMM inválido en 0x{pc0:08x}")

        elif opcode == 0x17:  # auipc
            imm = instr & 0xFFFFF000
            self._write_reg(rd, pc0 + imm)

        elif opcode == 0x23:  # STORE: sb/sh/sw
            imm = ((instr >> 7) & 0x1F) | (((instr >> 25) & 0x7F) << 5)
            imm = sign_extend(imm, 12)
            addr = u32(self.regs[rs1] + imm)
            if funct3 == 0x0:      # sb
                self.mem.write8(addr, self.regs[rs2])
            elif funct3 == 0x1:    # sh
                self._check_aligned(addr, 2, "sh")
                self.mem.write16(addr, self.regs[rs2])
            elif funct3 == 0x2:    # sw
                self._check_aligned(addr, 4, "sw")
                self.mem.write32(addr, self.regs[rs2])
            else:
                raise SimError(f"STORE inválido funct3={funct3} en 0x{pc0:08x}")

        elif opcode == 0x33:  # OP: register-register ALU
            if funct3 == 0x0 and funct7 == 0x00:      # add
                self._write_reg(rd, self.regs[rs1] + self.regs[rs2])
            elif funct3 == 0x0 and funct7 == 0x20:    # sub
                self._write_reg(rd, self.regs[rs1] - self.regs[rs2])
            elif funct3 == 0x1 and funct7 == 0x00:    # sll
                self._write_reg(rd, self.regs[rs1] << (self.regs[rs2] & 0x1F))
            elif funct3 == 0x2 and funct7 == 0x00:    # slt
                self._write_reg(rd, 1 if i32(self.regs[rs1]) < i32(self.regs[rs2]) else 0)
            elif funct3 == 0x3 and funct7 == 0x00:    # sltu
                self._write_reg(rd, 1 if self.regs[rs1] < self.regs[rs2] else 0)
            elif funct3 == 0x4 and funct7 == 0x00:    # xor
                self._write_reg(rd, self.regs[rs1] ^ self.regs[rs2])
            elif funct3 == 0x5 and funct7 == 0x00:    # srl
                self._write_reg(rd, self.regs[rs1] >> (self.regs[rs2] & 0x1F))
            elif funct3 == 0x5 and funct7 == 0x20:    # sra
                self._write_reg(rd, i32(self.regs[rs1]) >> (self.regs[rs2] & 0x1F))
            elif funct3 == 0x6 and funct7 == 0x00:    # or
                self._write_reg(rd, self.regs[rs1] | self.regs[rs2])
            elif funct3 == 0x7 and funct7 == 0x00:    # and
                self._write_reg(rd, self.regs[rs1] & self.regs[rs2])
            else:
                raise SimError(f"OP inválido en 0x{pc0:08x}")

        elif opcode == 0x37:  # lui
            imm = instr & 0xFFFFF000
            self._write_reg(rd, imm)

        elif opcode == 0x63:  # BRANCH
            imm = (
                (((instr >> 31) & 0x1) << 12)
                | (((instr >> 7) & 0x1) << 11)
                | (((instr >> 25) & 0x3F) << 5)
                | (((instr >> 8) & 0xF) << 1)
            )
            imm = sign_extend(imm, 13)
            take = False
            if funct3 == 0x0:      # beq
                take = self.regs[rs1] == self.regs[rs2]
            elif funct3 == 0x1:    # bne
                take = self.regs[rs1] != self.regs[rs2]
            elif funct3 == 0x4:    # blt
                take = i32(self.regs[rs1]) < i32(self.regs[rs2])
            elif funct3 == 0x5:    # bge
                take = i32(self.regs[rs1]) >= i32(self.regs[rs2])
            elif funct3 == 0x6:    # bltu
                take = self.regs[rs1] < self.regs[rs2]
            elif funct3 == 0x7:    # bgeu
                take = self.regs[rs1] >= self.regs[rs2]
            else:
                raise SimError(f"BRANCH inválido funct3={funct3} en 0x{pc0:08x}")
            if take:
                next_pc = u32(pc0 + imm)

        elif opcode == 0x67:  # jalr
            if funct3 != 0x0:
                raise SimError(f"JALR inválido funct3={funct3} en 0x{pc0:08x}")
            imm = sign_extend(instr >> 20, 12)
            target = u32((self.regs[rs1] + imm) & ~1)
            self._write_reg(rd, pc0 + 4)
            next_pc = target

        elif opcode == 0x6F:  # jal
            imm = (
                (((instr >> 31) & 0x1) << 20)
                | (((instr >> 12) & 0xFF) << 12)
                | (((instr >> 20) & 0x1) << 11)
                | (((instr >> 21) & 0x3FF) << 1)
            )
            imm = sign_extend(imm, 21)
            self._write_reg(rd, pc0 + 4)
            next_pc = u32(pc0 + imm)

        else:
            raise SimError(f"Instrucción inválida 0x{instr:08x} en PC=0x{pc0:08x}")

        self.pc = next_pc
        self.regs[0] = 0
        self.steps += 1
        return StepResult(pc0, instr, text)

    def disasm(self, instr: int, pc: int = 0) -> str:
        opcode = instr & 0x7F
        rd = (instr >> 7) & 0x1F
        funct3 = (instr >> 12) & 0x7
        rs1 = (instr >> 15) & 0x1F
        rs2 = (instr >> 20) & 0x1F
        funct7 = (instr >> 25) & 0x7F

        def r(n: int) -> str:
            return f"x{n}"

        if instr == 0x00100073:
            return "ebreak"
        if instr == 0x00000073:
            return "ecall"

        try:
            if opcode == 0x03:
                imm = sign_extend(instr >> 20, 12)
                names = {0: "lb", 1: "lh", 2: "lw", 4: "lbu", 5: "lhu"}
                return f"{names.get(funct3, 'load?')} {r(rd)}, {imm}({r(rs1)})"
            if opcode == 0x13:
                imm = sign_extend(instr >> 20, 12)
                shamt = (instr >> 20) & 0x1F
                if funct3 == 0: return f"addi {r(rd)}, {r(rs1)}, {imm}"
                if funct3 == 1 and funct7 == 0x00: return f"slli {r(rd)}, {r(rs1)}, {shamt}"
                if funct3 == 2: return f"slti {r(rd)}, {r(rs1)}, {imm}"
                if funct3 == 3: return f"sltiu {r(rd)}, {r(rs1)}, {imm}"
                if funct3 == 4: return f"xori {r(rd)}, {r(rs1)}, {imm}"
                if funct3 == 5 and funct7 == 0x00: return f"srli {r(rd)}, {r(rs1)}, {shamt}"
                if funct3 == 5 and funct7 == 0x20: return f"srai {r(rd)}, {r(rs1)}, {shamt}"
                if funct3 == 6: return f"ori {r(rd)}, {r(rs1)}, {imm}"
                if funct3 == 7: return f"andi {r(rd)}, {r(rs1)}, {imm}"
            if opcode == 0x17:
                return f"auipc {r(rd)}, 0x{(instr & 0xfffff000):08x}"
            if opcode == 0x23:
                imm = ((instr >> 7) & 0x1F) | (((instr >> 25) & 0x7F) << 5)
                imm = sign_extend(imm, 12)
                names = {0: "sb", 1: "sh", 2: "sw"}
                return f"{names.get(funct3, 'store?')} {r(rs2)}, {imm}({r(rs1)})"
            if opcode == 0x33:
                names = {
                    (0, 0x00): "add", (0, 0x20): "sub", (1, 0x00): "sll",
                    (2, 0x00): "slt", (3, 0x00): "sltu", (4, 0x00): "xor",
                    (5, 0x00): "srl", (5, 0x20): "sra", (6, 0x00): "or", (7, 0x00): "and",
                }
                return f"{names.get((funct3, funct7), 'op?')} {r(rd)}, {r(rs1)}, {r(rs2)}"
            if opcode == 0x37:
                return f"lui {r(rd)}, 0x{(instr & 0xfffff000):08x}"
            if opcode == 0x63:
                imm = ((((instr >> 31) & 1) << 12) | (((instr >> 7) & 1) << 11) |
                       (((instr >> 25) & 0x3f) << 5) | (((instr >> 8) & 0xf) << 1))
                imm = sign_extend(imm, 13)
                names = {0: "beq", 1: "bne", 4: "blt", 5: "bge", 6: "bltu", 7: "bgeu"}
                return f"{names.get(funct3, 'branch?')} {r(rs1)}, {r(rs2)}, {imm}  # -> 0x{u32(pc + imm):08x}"
            if opcode == 0x67:
                imm = sign_extend(instr >> 20, 12)
                return f"jalr {r(rd)}, {imm}({r(rs1)})"
            if opcode == 0x6F:
                imm = ((((instr >> 31) & 1) << 20) | (((instr >> 12) & 0xff) << 12) |
                       (((instr >> 20) & 1) << 11) | (((instr >> 21) & 0x3ff) << 1))
                imm = sign_extend(imm, 21)
                return f"jal {r(rd)}, {imm}  # -> 0x{u32(pc + imm):08x}"
        except Exception:
            pass
        return f"unknown 0x{instr:08x}"


HELP = """
Comandos:
  help                       muestra esta ayuda
  pc                         imprime el program counter
  step [n] | s [n]           ejecuta n instrucciones, por defecto 1
  run [limite]               ejecuta hasta halt/error o hasta el límite; por defecto 100000
  regs [all|xN|abi ...]      imprime registros. Ej: regs all / regs x5 a0 ra
  mem                        imprime rangos de memoria escritos por stores
  mem written                igual que mem
  mem <addr> [len]           imprime bytes desde addr; len por defecto 16
  words <addr> [count]       imprime palabras de 32 bits little-endian; count por defecto 4
  disasm <addr> [count]      muestra instrucciones desde memoria; count por defecto 8
  trace on|off               activa/desactiva impresión de cada step
  quit | exit                salir

Números: acepta decimal o hexadecimal, por ejemplo 100 o 0x64.
Registros: acepta x0..x31 y alias ABI como a0, sp, ra, t0, s0.
""".strip()


def print_regs(sim: Simulator, args: list[str]) -> None:
    if not args:
        args = ["all"]

    if len(args) == 1 and args[0].lower() == "all":
        for base in range(0, 32, 4):
            parts = []
            for i in range(base, base + 4):
                parts.append(f"x{i:<2}({REG_ABI[i]:>5})=0x{sim.regs[i]:08x}")
            print("  ".join(parts))
        return

    for name in args:
        idx = parse_reg(name)
        print(f"x{idx} ({REG_ABI[idx]}) = 0x{sim.regs[idx]:08x} ({i32(sim.regs[idx])})")


def print_mem(sim: Simulator, addr: int, length: int) -> None:
    if length < 0:
        raise ValueError("La longitud no puede ser negativa")
    data = sim.mem.dump_bytes(addr, length)
    for offset in range(0, length, 16):
        chunk = data[offset:offset + 16]
        hexs = " ".join(f"{b:02x}" for b in chunk)
        print(f"0x{u32(addr + offset):08x}: {hexs}")


def print_written_mem(sim: Simulator) -> None:
    ranges = sim.mem.written_ranges()
    if not ranges:
        print("No hay direcciones escritas por instrucciones store todavía.")
        return

    print("Memoria escrita por el programa:")
    for start, end in ranges:
        length = end - start + 1
        print(f"Rango 0x{start:08x}-0x{end:08x} ({length} bytes):")
        print_mem(sim, start, length)


def print_words(sim: Simulator, addr: int, count: int) -> None:
    if count < 0:
        raise ValueError("El conteo no puede ser negativo")
    for i in range(count):
        a = u32(addr + 4 * i)
        print(f"0x{a:08x}: 0x{sim.mem.read32(a):08x} ({i32(sim.mem.read32(a))})")


def repl(sim: Simulator) -> None:
    trace = False
    print('Escribe "help" para ver comandos.')
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print("\nInterrumpido. Usa exit para salir.")
            continue

        if not line:
            continue

        try:
            parts = shlex.split(line)
            cmd = parts[0].lower()
            args = parts[1:]

            if cmd in {"quit", "exit", "q"}:
                print("See you next time...")
                break
            if cmd == "help":
                print(HELP)
            elif cmd == "pc":
                print(f"pc = 0x{sim.pc:08x}")
            elif cmd in {"step", "s"}:
                n = parse_int(args[0]) if args else 1
                for _ in range(n):
                    result = sim.step()
                    print(f"0x{result.old_pc:08x}: 0x{result.instr:08x}    {result.text}")
                    if sim.halted:
                        print("Simulador detenido.")
                        break
            elif cmd == "run":
                limit = parse_int(args[0]) if args else 100000
                executed = 0
                while not sim.halted and executed < limit:
                    result = sim.step()
                    executed += 1
                    if trace:
                        print(f"0x{result.old_pc:08x}: 0x{result.instr:08x}    {result.text}")
                print(f"Ejecutadas {executed} instrucciones. pc=0x{sim.pc:08x}. halted={sim.halted}")
                if executed >= limit and not sim.halted:
                    print("Límite alcanzado. Usa run con un límite mayor si quieres continuar.")
            elif cmd == "regs":
                print_regs(sim, args)
            elif cmd == "mem":
                if not args or (len(args) == 1 and args[0].lower() == "written"):
                    print_written_mem(sim)
                else:
                    addr = parse_int(args[0])
                    length = parse_int(args[1]) if len(args) >= 2 else 16
                    print_mem(sim, addr, length)
            elif cmd == "words":
                if not args:
                    print("Uso: words <addr> [count]")
                else:
                    addr = parse_int(args[0])
                    count = parse_int(args[1]) if len(args) >= 2 else 4
                    print_words(sim, addr, count)
            elif cmd == "disasm":
                if not args:
                    print("Uso: disasm <addr> [count]")
                else:
                    addr = parse_int(args[0])
                    count = parse_int(args[1]) if len(args) >= 2 else 8
                    for i in range(count):
                        a = u32(addr + 4 * i)
                        instr = sim.mem.read32(a)
                        print(f"0x{a:08x}: 0x{instr:08x}    {sim.disasm(instr, a)}")
            elif cmd == "trace":
                if len(args) != 1 or args[0].lower() not in {"on", "off"}:
                    print("Uso: trace on|off")
                else:
                    trace = args[0].lower() == "on"
                    print(f"trace={trace}")
            else:
                print(f"Comando desconocido: {cmd}")
        except (ValueError, SimError) as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"Error inesperado: {type(e).__name__}: {e}")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("Uso: python3 rvsim.py programa.bin", file=sys.stderr)
        return 1

    sim = Simulator()
    try:
        size = sim.load_raw_file(argv[1])
    except OSError as e:
        print(f"No se pudo cargar el archivo: {e}", file=sys.stderr)
        return 1

    print(f'"{argv[1]}" cargado a memoria en 0x00000000 ({size} bytes).')
    repl(sim)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
