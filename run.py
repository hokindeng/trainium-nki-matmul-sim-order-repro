#!/usr/bin/env python3
"""nc_matmul in float32: neither nki.simulate nor the compiler's simulation reproduces the
device's summation order, so neither predicts the device's bits (hundreds of ULP on dot
products that cancel). Every other instruction tested is bit-exact in the compiled simulation.

    python run.py            # needs a trn2 instance (one NeuronCore)
"""
import sys
import numpy as np
import trn
import nki
import nki.isa as nisa
import nki.language as nl

K, M, N = 10, 128, 512


@nki.jit
def matmul(a, b):                       # a [K, M], b [K, N] -> a^T b  [M, N]
    sa = nl.ndarray(a.shape, nl.float32, buffer=nl.sbuf)
    sb = nl.ndarray(b.shape, nl.float32, buffer=nl.sbuf)
    ps = nl.ndarray((M, N), nl.float32, buffer=nl.psum)
    so = nl.ndarray((M, N), nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sa, src=a)
    nisa.dma_copy(dst=sb, src=b)
    nisa.nc_matmul(dst=ps, stationary=sa, moving=sb)
    nisa.tensor_copy(dst=so, src=ps)
    out = nl.ndarray((M, N), nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=so)
    return out


def main():
    trn.header("nc_matmul float32: device vs nki.simulate vs compiled-program simulation")
    rng = np.random.default_rng(7)
    a = rng.standard_normal((K, M)).astype(np.float32)
    b = rng.standard_normal((K, N)).astype(np.float32)
    exact = (a.astype(np.float64).T @ b.astype(np.float64)).astype(np.float32)
    sim = np.asarray(trn.simulate(matmul, a, b))
    neff, comp = trn.compile_trn2(matmul, a, b, simulate_compiled=True)
    comp = np.asarray(comp)
    dev = trn.Device(0).run(neff, {"a": a, "b": b})["output_0"]
    for name, v in (("nki.simulate", sim), ("compiled-program simulation", comp), ("float64 then rounded", exact)):
        u = trn.ulp_diff(dev, v)
        print(f"device vs {name:28s}: {int((u > 0).sum()):6d} of {dev.size} differ, max {int(u.max())} ULP")
    n = int((dev != comp).sum())
    return trn.verdict(n > 0, f"compiled-program simulation differs from the device on {n}/{dev.size} matmul outputs")


if __name__ == "__main__":
    sys.exit(main())
