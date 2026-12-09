#include <cstdint>
__global__ void k(uint32_t* o, const uint8_t* i) {
  uint32_t r; uint16_t b = i[threadIdx.x];
#ifdef BF
  asm volatile("{.reg .b8 b0; mov.b16 {b0, _}, %1; cvt.rn.bf16x2.e2m1x2 %0, b0;}" : "=r"(r) : "h"(b));
#else
  asm volatile("{.reg .b8 b0; mov.b16 {b0, _}, %1; cvt.rn.f16x2.e2m1x2 %0, b0;}" : "=r"(r) : "h"(b));
#endif
  o[threadIdx.x] = r;
}
