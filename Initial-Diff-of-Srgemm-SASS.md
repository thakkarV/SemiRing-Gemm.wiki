I did dump the SASS of both Cutass GEMM and SrGEMM side by side to compare the Pascal codegen against Volta codegen.
Relative perf numbers of kernels:

Volta Gemm    - 13.8 TF@fp32 on V100 (peak)

Pascal Gemm   - 10.8 TF@fp32 on GP102 (peak)

Volta SrGemm  - 6.4 TF@fp32 on V100 (about half of peak)

Pascal SrGemm - 3 TF@fp32 on P100 (1/4 to 1/3 of peak)

## Kernel internals:

### Background:

In Semiring Gemm we replace the traditional multiply accumulate of Gemm

```cpp
output += in1 * in2;
```

with a min after sum:
```cpp
if (output > in1 + in2)
    output = in1 + in2;
```

Gemm is doing what you would expect. for 512 total `FFMA` per register tile. There are 512 of 
`FFMA R55, R75.reuse, R78, R55 ;`

### Pascal:
Instruction count of the core unrolled compute loop increases from 800ish to 1600 ish) for srgemm each each FFMA is replaced with a `FADD`, then predicate set and then register select based on the predicate like so (ignoring the interleaved schedule):

```as
FADD R114, R72, R80 ;
FSETP.GEU.AND P0, PT, R114, R4, PT ;
SEL R114, R114, R4, !P0 ; 
```

### Volta:
The instruction count and types remain the same as the Pascal kernel, but now the instruction sequence looks like (ignoring the interleaved schedule):

```as
FADD R109, R72.reuse, R80 ;
FSETP.GEU.AND P0, PT, R109.reuse, R4.reuse, PT ;
FSEL R109, R109, R4, !P0 ;
```

The two notable differences are:

* Operand reuse is utilized for both the source registers (R72) and the destination registers (R109 above)
SEL is replaced by FSEL
* Operand reuse is the largest difference between Pascal and Volta unrolled inner loops.
* * Pascal gemm has 380 `.reuse` tags on registers.
* * Pascal srgemm only has 8
* * Volta SrGemm has 446

It is hard for me to tell why Pascal kernel for gemm makes liberal use of opreuse caches but does not for srgemm but this could explain a large part of the performance delta.

Looking at Nvidia binary utils, it seems that FSEL was only added with volta, but the document does not highlight what the difference between SEL and FSEL is. My current working theory is that SEL does not permit src/dest registers that are marked with .reuse whereas FSEL does. Perhaps the compiler is to blame, but that seems unlikely as the same compiler generated the code for the Volta kernel.

Additionally, as per https://arxiv.org/pdf/1804.06826.pdf table 4.1, there is also a 50% reduction in latency of `SEL` going from Pascal and Volta (6 -> 4 cycles).