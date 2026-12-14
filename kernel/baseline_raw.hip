// 纯 HIP baseline：自生成数据、跑 MoE kernel、计算参考、计时
// 不依赖 PyTorch，用于验证 kernel 正确性与性能
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include "moe_kernels.hip"

#define CHK(x) do { hipError_t e=(x); if(e!=hipSuccess){ \
    printf("HIP ERROR %d at line %d\n",(int)e,__LINE__); exit(1);} } while(0)

static uint16_t f2bf_h(float f) {
    uint32_t u; memcpy(&u,&f,4);
    uint32_t r=(u+0x7fffu+((u>>16)&1u))>>16;
    return (uint16_t)r;
}
static float bf2f_h(uint16_t v) {
    uint32_t u=((uint32_t)v)<<16; float f; memcpy(&f,&u,4); return f;
}

int main(int argc, char** argv) {
    int T = argc>1?atoi(argv[1]):256;
    int H = argc>2?atoi(argv[2]):4096;
    int I = argc>3?atoi(argv[3]):1280;
    int E = argc>4?atoi(argv[4]):256;
    int K = argc>5?atoi(argv[5]):4;
    int R = T*K;
    int dev = argc>6?atoi(argv[6]):0;
    hipSetDevice(dev);

    printf("T=%d H=%d I=%d E=%d K=%d R=%d dev=%d\n",T,H,I,E,K,R,dev);

    size_t sz_x=(size_t)T*H*2, sz_w12=(size_t)E*2*I*H*2, sz_wout=(size_t)E*H*I*2;
    size_t sz_r=(size_t)R*4, sz_act=(size_t)R*I*2, sz_rout=(size_t)R*H*4, sz_out=(size_t)T*H*2;

    uint16_t *hX=(uint16_t*)malloc(sz_x), *hW12=(uint16_t*)malloc(sz_w12),
             *hWout=(uint16_t*)malloc(sz_wout), *hOut=(uint16_t*)malloc(sz_out);
    int* hEidx=(int*)malloc(sz_r); float* hTw=(float*)malloc(sz_r);

    srand(42);
    for(size_t i=0;i<sz_x/2;i++) hX[i]=f2bf_h(((rand()/(float)RAND_MAX)-0.5f)*0.2f);
    for(size_t i=0;i<sz_w12/2;i++) hW12[i]=f2bf_h(((rand()/(float)RAND_MAX)-0.5f)*0.04f);
    for(size_t i=0;i<sz_wout/2;i++) hWout[i]=f2bf_h(((rand()/(float)RAND_MAX)-0.5f)*0.04f);
    for(int t=0;t<T;t++) for(int k=0;k<K;k++){ hEidx[t*K+k]=(rand()%E); hTw[t*K+k]=1.0f/K; }

    uint16_t *dX,*dW12,*dWout,*dAct,*dOut; int *dHist,*dCursor,*dEoff,*dStok,*dEidx,*dInv;
    float *dTw,*dRw,*dRout;
    CHK(hipMalloc(&dX,sz_x)); CHK(hipMalloc(&dW12,sz_w12)); CHK(hipMalloc(&dWout,sz_wout));
    CHK(hipMalloc(&dAct,sz_act)); CHK(hipMalloc(&dOut,sz_out));
    CHK(hipMalloc(&dHist,E*4)); CHK(hipMalloc(&dCursor,E*4)); CHK(hipMalloc(&dEoff,(E+1)*4));
    CHK(hipMalloc(&dStok,sz_r)); CHK(hipMalloc(&dInv,sz_r)); CHK(hipMalloc(&dEidx,sz_r));
    CHK(hipMalloc(&dTw,sz_r)); CHK(hipMalloc(&dRw,sz_r)); CHK(hipMalloc(&dRout,sz_rout));

    CHK(hipMemcpy(dX,hX,sz_x,hipMemcpyHostToDevice));
    CHK(hipMemcpy(dW12,hW12,sz_w12,hipMemcpyHostToDevice));
    CHK(hipMemcpy(dWout,hWout,sz_wout,hipMemcpyHostToDevice));
    CHK(hipMemcpy(dEidx,hEidx,sz_r,hipMemcpyHostToDevice));
    CHK(hipMemcpy(dTw,hTw,sz_r,hipMemcpyHostToDevice));

    auto run = [&]() {
        CHK(hipMemsetAsync(dHist,0,E*4,nullptr));
        moe_count_kernel<<<(R+255)/256,256>>>(dEidx,R,E,dHist);
        moe_plan_kernel<<<1,1>>>(dHist,E,dEoff,dCursor);
        moe_scatter_kernel<<<(R+255)/256,256>>>(dEidx,dTw,R,E,dEoff,dCursor,dStok,dRw,dInv);
        moe_gemm1_swiglu_kernel<<<R,256>>>(dX,dStok,dEoff,E,R,H,I,K,dW12,dAct);
        moe_gemm2_kernel<<<dim3(R,(H+255)/256),256>>>(dAct,dEoff,E,R,H,I,dWout,dRout);
        moe_combine_kernel<<<T,256>>>(dRout,dStok,dRw,dInv,R,K,T,H,dOut);
    };

    // warmup
    for(int i=0;i<2;i++) run();
    CHK(hipDeviceSynchronize());

    hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0);
    int iters=10;
    for(int i=0;i<iters;i++) run();
    hipEventRecord(e1); hipEventSynchronize(e1);
    float ms=0; hipEventElapsedTime(&ms,e0,e1); ms/=iters;

    CHK(hipMemcpy(hOut,dOut,sz_out,hipMemcpyDeviceToHost));

    // 参考计算（CPU，简化：只算前 4 个 token 的前 8 维）
    int nerr=0, ntot=0;
    for(int t=0;t<T && t<4;t++) for(int h=0;h<H && h<8;h++) {
        float ref=0;
        for(int k=0;k<K;k++) {
            int e=hEidx[t*K+k];
            float o=0;
            for(int i2=0;i2<I;i2++) {
                float g=0,u=0;
                for(int x=0;x<H;x++) {
                    float xv=bf2f_h(hX[t*H+x]);
                    g+=xv*bf2f_h(hW12[((size_t)e*2*I+i2)*H+x]);
                    u+=xv*bf2f_h(hW12[((size_t)e*2*I+I+i2)*H+x]);
                }
                float a=g/(1+expf(-g))*u;
                o+=a*bf2f_h(hWout[((size_t)e*H+h)*I+i2]);
            }
            ref+=o*hTw[t*K+k];
        }
        float got=bf2f_h(hOut[t*H+h]);
        if(fabsf(got-ref)>1e-3f*fabsf(ref)+5e-3f) nerr++;
        ntot++;
    }
    printf("latency_ms=%.4f tokens_per_s=%.0f fail_ratio=%.4f (%d/%d)\n",
           ms, T/(ms/1000.0f), (float)nerr/ntot, nerr, ntot);

    hipEventDestroy(e0); hipEventDestroy(e1);
    return 0;
}
