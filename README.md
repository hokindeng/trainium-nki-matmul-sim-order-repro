# nc_matmul float32: neither simulator predicts the device's bits

**Area:** simulator vs device · **Status:** reproduces on the latest Neuron releases (2026-12-17) · **Run time:** under a minute

A single `nisa.nc_matmul` (K=10, 128x512 output, float32). The device result differs from both `nki.simulate` and the compiled-program simulation on about two thirds of the outputs, by up to thousands of ULP on outputs that cancel. All other instructions we tested are bit-exact between the compiled-program simulation and the device.

## Expected

The compiled-program simulation should reproduce the PE array's accumulation order, or the documentation should say that matmul is not bit-exact in simulation.

## Why it matters

Bit-exact regression tests of any kernel containing a matmul cannot be run in simulation.

## Run

Needs a trn2 instance; uses one NeuronCore.

```bash
pip install --extra-index-url https://pip.repos.neuron.amazonaws.com \
    nki==0.8.0 neuronx-cc==2.29.16866.0 nrtpy==2.36.8 numpy
python run.py
```

The last line is `VERDICT: REPRODUCED` or `VERDICT: NOT REPRODUCED`. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (the kernel and the check), `trn.py` (small helpers: compile once, run in `nki.simulate`, in the compiled-program simulation and on the device). `trn.py` uses private names of nki 0.8.0 to compile without executing; it is the only file to adapt on another release.

## Output on trn2

```text
nc_matmul float32: device vs nki.simulate vs compiled-program simulation
device vs nki.simulate                :  43859 of 65536 differ, max 7885 ULP
device vs compiled-program simulation :  43860 of 65536 differ, max 7885 ULP
device vs float64 then rounded        :  38909 of 65536 differ, max 12292 ULP

VERDICT: REPRODUCED -- compiled-program simulation differs from the device on 43860/65536 matmul outputs
```

Full log: [`results/2026-12-17_trn2.log`](results/2026-12-17_trn2.log).

## Environment

| | |
|---|---|
| Instance | trn2.48xlarge, one NeuronCore, `NEURON_LOGICAL_NC_CONFIG=1` (also seen on trn2.3xlarge, 2026-12-10) |
| OS / driver | Ubuntu 24.04.5, aws-neuronx-dkms 2.32.6.0 |
| Packages | nki 0.8.0, neuronx-cc 2.29.16866.0, nrtpy 2.36.8, libnrt 2.36.8, numpy 2.5.5, Python 3.12.3 |

These are the newest releases on pip.repos.neuron.amazonaws.com as of 2026-12-17.

## Context

Found while writing numerical NKI kernels for Trainium2. Reported to the AWS Neuron team.

Author: Hokin Deng <hokinxqdeng@gmail.com> · License: Apache-2.0
