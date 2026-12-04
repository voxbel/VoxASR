"""The FP8 kernels' machine code from two layer.cu sources: each compiled by
NVRTC to a cubin for each architecture at each lookahead's shape (the
header src/shape.rs puts in front), and each FP8 kernel's .text section
compared byte for byte. The fp16 kernels share layer.cu with the FP8
ones; this holds the FP8 ones to main's code.

    python3 -I tools/cuda/fp8_code.py OLD.cu NEW.cu [--arch sm_89 sm_120] [--nvrtc LIB] [--include DIR]

LIB and DIR default to $CUDA_HOME's (the CUDA the backend compiles with).
Exits 1 if any FP8 kernel's code differs.
"""

import argparse
import ctypes
import os
import struct
import sys

FP8 = ["ln_in", "swish_q", "res_ln_ff1", "res_ln_att", "res_ln_conv", "res_ln_ff2", "kv_write", "kv_write16",
       "attn_core8", "attn_core16", "conv_module", "advance", "q8_check"]
CACHED, CONV_CACHE = 70, 8
# The backend's NVRTC options but the include path (src/nvrtc.rs; its guard test holds the two the same).
OPTIONS = ["--std=c++17", "-default-device", "--diag-suppress=1444"]
# Each lookahead's frames a step (its right context plus one).
T = {80: 1, 160: 2, 560: 7, 1120: 14}


def header(t: int) -> str:
    return f"#define FRAMES {CACHED + t}\n#define CACHED {CACHED}\n#define T {t}\n#define CONV_SLOTS {CONV_CACHE + t}\n#line 1\n"


def cubin(lib, src: str, arch: str, include: str) -> bytes:
    prog = ctypes.c_void_p()
    assert lib.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"layer.cu", 0, None, None) == 0
    opts = [f"--gpu-architecture={arch}", *OPTIONS, f"--include-path={include}"]
    opts = [o.encode() for o in opts]
    if lib.nvrtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts)):
        n = ctypes.c_size_t()
        lib.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
        log = ctypes.create_string_buffer(n.value)
        lib.nvrtcGetProgramLog(prog, log)
        raise SystemExit(log.value.decode()[:2000])
    n = ctypes.c_size_t()
    assert lib.nvrtcGetCUBINSize(prog, ctypes.byref(n)) == 0
    b = ctypes.create_string_buffer(n.value)
    assert lib.nvrtcGetCUBIN(prog, b) == 0
    return b.raw


def sections(elf: bytes) -> dict[str, bytes]:
    """An ELF64's sections by name."""
    (shoff,) = struct.unpack_from("<Q", elf, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x3A)
    heads = [struct.unpack_from("<IIQQQQIIQQ", elf, shoff + i * shentsize) for i in range(shnum)]
    strtab = heads[shstrndx]
    names = elf[strtab[4]:strtab[4] + strtab[5]]
    return {names[h[0]:names.index(b"\0", h[0])].decode(): (elf[h[4]:h[4] + h[5]] if h[1] != 8 else b"")
            for h in heads}


def main() -> None:
    cuda = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--arch", nargs="+", default=["sm_89", "sm_120"])
    ap.add_argument("--nvrtc", default=os.path.join(cuda, "lib", "libnvrtc.so"))
    ap.add_argument("--include", default=os.path.join(cuda, "include"))
    a = ap.parse_args()
    lib = ctypes.CDLL(a.nvrtc)
    old, new = open(a.old).read(), open(a.new).read()
    bad = 0
    for arch in a.arch:
        for ms, t in T.items():
            x = sections(cubin(lib, header(t) + old, arch, a.include))
            y = sections(cubin(lib, header(t) + new, arch, a.include))
            differ = [fn for fn in FP8 if x.get(f".text.{fn}") != y.get(f".text.{fn}")]
            bad += len(differ)
            print(f"{arch}, {ms} ms: {len(FP8) - len(differ)} of {len(FP8)} FP8 kernels the same code"
                  + (f"; differ: {differ}" if differ else ""))
    print("FP8 kernels' code: " + ("the same at every architecture and lookahead" if not bad else f"{bad} differ"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
