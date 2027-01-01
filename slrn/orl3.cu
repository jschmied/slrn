#include <cuda_runtime.h>
#include "orl3_walk.h"

template<bool Shared>
__global__ void execute(const Byte* __restrict__ t,const Byte* __restrict__ input,
                        Byte* out,Byte* path,int n,int k) {
    __shared__ Byte cache[672];
    if constexpr (Shared) {
        int bytes=k==1?24:k==2?96:672;
        for(int i=threadIdx.x;i<bytes;i+=blockDim.x) cache[i]=t[i];
        __syncthreads();
    }
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n) walk(Shared?cache:t,input+66*i,out+3*i,path?path+63*i:nullptr,k);
}

extern "C" int run_gpu(const Byte* t,const Byte* input,Byte* out,Byte* path,
                       int n,int k,int use_shared,int threads,void* stream) {
    cudaStream_t s=reinterpret_cast<cudaStream_t>(stream);
    int blocks=(n+threads-1)/threads;
    if (use_shared)
        execute<true><<<blocks,threads,0,s>>>(t,input,out,path,n,k);
    else
        execute<false><<<blocks,threads,0,s>>>(t,input,out,path,n,k);
    return static_cast<int>(cudaGetLastError());
}
