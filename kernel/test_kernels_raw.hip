// 逐个测试 kernel，定位 VMFault
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include "moe_kernels.hip"

#define CHECK(x) do { hipError_t e=(x); if(e!=hipSuccess){printf("HIP ERR %d at %s:%d\n",e,__FILE__,__LINE__);} } while(0)

int main() {
    int T=4, H=64, I=32, E=4, K=2, R=T*K;
    size_t sz_e = E*sizeof(int), sz_e1=(E+1)*sizeof(int), sz_r=R*sizeof(int);
    size_t sz_x = T*H*sizeof(uint16_t), sz_w12=E*2*I*H*sizeof(uint16_t), sz_wout=E*H*I*sizeof(uint16_t);

    int* hist; int* cursor; int* eoff; int* stok; float* rw;
    uint16_t* X; uint16_t* W12; uint16_t* Wout; uint16_t* Act; float* Rout; uint16_t* Out;
    int* eidx; float* tw;
    CHECK(hipMalloc(&hist,sz_e)); CHECK(hipMalloc(&cursor,sz_e));
    CHECK(hipMalloc(&eoff,sz_e1)); CHECK(hipMalloc(&stok,sz_r));
    CHECK(hipMalloc(&rw,R*sizeof(float)));
    CHECK(hipMalloc(&X,sz_x)); CHECK(hipMalloc(&W12,sz_w12)); CHECK(hipMalloc(&Wout,sz_wout));
    CHECK(hipMalloc(&Act,R*I*sizeof(uint16_t))); CHECK(hipMalloc(&Rout,R*H*sizeof(float)));
    CHECK(hipMalloc(&Out,T*H*sizeof(uint16_t)));
    CHECK(hipMalloc(&eidx,R*sizeof(int))); CHECK(hipMalloc(&tw,R*sizeof(float)));

    // host init
    int h_eidx[8]={0,1,2,3,0,1,2,3}; float h_tw[8]={.5,.5,.5,.5,.5,.5,.5,.5};
    CHECK(hipMemcpy(eidx,h_eidx,R*sizeof(int),hipMemcpyHostToDevice));
    CHECK(hipMemcpy(tw,h_tw,R*sizeof(float),hipMemcpyHostToDevice));
    CHECK(hipMemset(X,0,sz_x)); CHECK(hipMemset(W12,0,sz_w12)); CHECK(hipMemset(Wout,0,sz_wout));
    CHECK(hipMemset(hist,0,sz_e));

    printf("step1 count\n"); fflush(stdout);
    moe_count_kernel<<<(R+255)/256,256>>>(eidx,R,E,hist);
    CHECK(hipDeviceSynchronize());

    printf("step2 plan\n"); fflush(stdout);
    moe_plan_kernel<<<1,1>>>(hist,E,eoff,cursor);
    CHECK(hipDeviceSynchronize());

    printf("step3 scatter\n"); fflush(stdout);
    moe_scatter_kernel<<<(R+255)/256,256>>>(eidx,tw,R,E,cursor,stok,rw);
    CHECK(hipDeviceSynchronize());

    printf("step4 gemm1\n"); fflush(stdout);
    moe_gemm1_swiglu_kernel<<<R,256>>>(X,stok,eoff,E,R,H,I,K,W12,Act);
    CHECK(hipDeviceSynchronize());

    printf("step5 gemm2\n"); fflush(stdout);
    moe_gemm2_kernel<<<R,256>>>(Act,eoff,E,R,H,I,Wout,Rout);
    CHECK(hipDeviceSynchronize());

    printf("step6 combine\n"); fflush(stdout);
    moe_combine_kernel<<<T,256>>>(Rout,stok,rw,R,K,T,H,Out);
    CHECK(hipDeviceSynchronize());

    printf("ALL OK\n");
    return 0;
}
