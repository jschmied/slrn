#include "orl3_walk.h"
#include <algorithm>
#include <array>
#include <utility>
#include <arm_neon.h>
#ifdef _OPENMP
#include <omp.h>
#include <sched.h>
#else
#include <thread>
#endif

extern "C" void build_chunks(Byte* t, int k) {
    if (k==1) return;
    for (int code=0; code<(k==2?9:81); ++code) {
        for (int s=0; s<8; ++s) {
            int x=s;
            for (int scale=(k==2?3:27); scale; scale/=3)
                x=t[x*3+code/scale%3];
            t[24+8*code+s]=x;
        }
    }
}

template<size_t... I>
static inline void lanes(const Byte* t,const Byte* input,Byte* out,Byte* path,int k,
                         std::index_sequence<I...>) {
    constexpr int size=sizeof...(I);
    Lane group[]={Lane(input+66*I,out+3*I,path?path+63*I:nullptr)...};
    int w[size], idx[size];
    while (true) {
        bool any=false;
        for (int i=0;i<size;i++) {
            Lane& a=group[i];
            if (a.j==a.n) { idx[i]=-1; continue; }
            any=true;
            w[i]=a.width(k);
            idx[i]=a.index(w[i]);
        }
        if (!any) break;
        Byte lookup[size];
        if constexpr(size==16) {
            // Each 16-byte stripe is a vector table. Inactive lane indices
            // stay out of range. High bits select a stripe even for 4-mers.
            uint8x16_t values=vdupq_n_u8(0);
            for (int base=0;base<(k==1?24:k==2?96:672);base+=16) {
                Byte ids[16];
                bool used=false;
                for(int i=0;i<16;++i) {
                    unsigned j=unsigned(idx[i]-base);
                    ids[i]=j<16 ? j : 255;
                    used|=j<16;
                }
                if(used)
                    values=vqtbx1q_u8(values,vld1q_u8(t+base),vld1q_u8(ids));
            }
            vst1q_u8(lookup,values);
        } else {
            for(int i=0;i<size;++i) if(idx[i]>=0) lookup[i]=t[idx[i]];
        }
        for(int i=0;i<size;++i) if(idx[i]>=0) group[i].advance(t,w[i],lookup[i]);
    }
}

static void span(const Byte* t,const Byte* input,Byte* out,Byte* path,int n,int k,int mode) {
    int i=0;
    if(mode==16) for(;i+16<=n;i+=16)
        lanes(t,input+66*i,out+3*i,path?path+63*i:nullptr,k,std::make_index_sequence<16>{});
    if(mode==4) for(;i+4<=n;i+=4)
        lanes(t,input+66*i,out+3*i,path?path+63*i:nullptr,k,std::make_index_sequence<4>{});
    for(;i<n;++i) walk(t,input+66*i,out+3*i,path?path+63*i:nullptr,k);
}

extern "C" int run_cpu(const Byte* t,const Byte* input,Byte* out,Byte* path,
                       int n,int k,int mode,int workers) {
    if(workers==1) {span(t,input,out,path,n,k,mode); return 0;}
    auto task=[&](int w) {
        int start=n*w/4;
        span(t,input+66*start,out+3*start,path?path+63*start:nullptr,
             n*(w+1)/4-start,k,mode);
    };
#ifdef _OPENMP
    int actual=0;
    int cpu[4]={-1,-1,-1,-1};
    #pragma omp parallel num_threads(4)
    {
        #pragma omp single
        actual=omp_get_num_threads();
        int row=omp_get_thread_num();
        cpu_set_t set;
        CPU_ZERO(&set);
        if (!sched_getaffinity(0,sizeof(set),&set) && CPU_COUNT(&set)==1)
            cpu[row]=sched_getcpu();
        task(row);
    }
    std::sort(cpu,cpu+4);
    return actual==4 && cpu[0]>=0 && std::adjacent_find(cpu,cpu+4)==cpu+4 ? 0 : 1;
#else
    std::thread a(task,1),b(task,2),c(task,3);
    task(0);
    a.join(); b.join(); c.join();
    return 0;
#endif
}
