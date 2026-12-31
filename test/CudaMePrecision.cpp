// SPDX-License-Identifier: BSD-3-Clause-Clear
// Standalone CUDA integration check. Compare every position and cost against
// an independent scalar implementation, including motion encoded only in LSBs.
#include "svt_gpu_me.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
constexpr int W = 117, H = 103, P = 128, HStride = 131, LStride = 35;
struct Plane {
    int w;
    std::vector<int> data;
    explicit Plane(int width) : w(width), data(width * width) {}
    int &at(int x, int y) { return data[y*w + x]; }
    int at(int x, int y) const { return data[y*w + x]; }
    Plane half() const {
        Plane out(w/2);
        for (int y=0; y<w; y+=2) for (int x=0; x<w; x+=2)
            out.at(x/2,y/2) = (at(x,y)+at(x+1,y)+at(x,y+1)+at(x+1,y+1)+2)/4;
        return out;
    }
};

struct Frame {
    uint8_t hi[HStride*H] = {};
    uint8_t lo[LStride*H] = {};
    Plane full{P};
    void put(int x, int y, int v) {
        full.at(x,y)=v;
        hi[y*HStride+x]=v>>2;
        lo[y*LStride+x/4] |= (v&3) << (6-2*(x%4));
    }
    void pad() {
        for (int y=0; y<P; ++y) for (int x=0; x<P; ++x)
            full.at(x,y) = full.at(std::min(x,W-1),std::min(y,H-1));
    }
    GpuMeRef ref(uint64_t id) const { return {hi,HStride,id,lo,LStride}; }
};

struct Best {
    int x=0, y=0, sad=0, cost=0x7fffffff;
    void search(const Plane& a, const Plane& b, int bx, int by, int size, int sx, int sy, int sub,
                int cx, int cy, int r, int penalty) {
        for (int dy=std::max(-by,cy-r); dy<=std::min(a.w-size-by,cy+r); ++dy)
            for (int dx=std::max(-bx,cx-r); dx<=std::min(a.w-size-bx,cx+r); ++dx) {
                int sum = 0;
                for (int j=by+sy; j<by+sy+sub; ++j) for (int i=bx+sx; i<bx+sx+sub; ++i)
                    sum+=std::abs(a.at(i,j)-b.at(i+dx,j+dy));
                int total=sum+penalty*(std::abs(dx)+std::abs(dy));
                if (total<cost) { cost=total; x=dx; y=dy; sad=sum; }
            }
    }
};

void check(const Plane& a,const Plane& b,const GpuMeB64Result* result,int scale) {
    Plane a1=a.half(),b1=b.half(),a0=a1.half(),b0=b1.half();
    for (int block=0; block<4; ++block) {
        int x=64*(block%2), y=64*(block/2);
        Best l0,l1;
        l0.search(a0,b0,x/4,y/4,16,0,0,16,0,0,24,0);
        l1.search(a1,b1,x/2,y/2,32,0,0,32,l0.x*2,l0.y*2,4,0);
        for (int i=0; i<85; ++i) {
            int side=i==0 ? 64 : i<5 ? 32 : i<21 ? 16 : 8;
            int k=i-(side==64 ? 0 : side==32 ? 1 : side==16 ? 5 : 21);
            int sx=0,sy=0;
            for (int s=side; s<64; s*=2,k/=4) { sx+=s*(k&1); sy+=s*((k>>1)&1); }
            Best mv;
            for (int m : {2,0})
                mv.search(a,b,x,y,64,sx,sy,side,m*l1.x,m*l1.y,12,4*scale*(side/8)*(side/8));
            uint32_t packed = ((uint32_t)(uint16_t)mv.y << 16) | (uint16_t)mv.x;
            uint32_t sad = (mv.sad+scale/2)/scale;
            if (result[block].mv[i]!=packed || result[block].sad[i]!=sad) {
                std::fprintf(stderr,"Mismatch block %d index %d expected %d,%d sad %u got %08x sad %u\n",
                             block,i,mv.x,mv.y,sad,result[block].mv[i],result[block].sad[i]);
                std::exit(1);
            }
        }
    }
}
} // namespace

int main() {
    for (int mode=0; mode<8; ++mode) {
        Frame a,b;
        uint32_t seed=1234567;
        auto next=[&](){ seed=1664525u*seed+1013904223u; return (int)(seed>>22); };
        for (int y=0;y<H;++y) for (int x=0;x<W;++x)
            b.put(x,y,mode==0 ? 512+(next()&3) : mode==2 ? 0 : next());
        for (int y=0;y<H;++y) for (int x=0;x<W;++x) {
            // Exact matches, a low-bit difference at the final padded
            // corner, and overlapping search windows in both directions.
            int v = mode==0 ? b.full.at((x+1)%W,y) : mode==2 ? 1023 : next();
            if (mode==4) v = b.full.at(x,y);
            if (mode==5) v = b.full.at(x,y) ^ (x==W-1 && y==H-1 ? 1 : 0);
            if (mode==6 || mode==7) {
                int shift = mode==6 ? 4 : -4;
                v = b.full.at((x+W+shift)%W,(y+H-shift)%H);
            }
            a.put(x,y,v);
        }
        a.pad(); b.pad();
        GpuMeRef src=a.ref(2*mode), ref=b.ref(2*mode+1);
        const GpuMeB64Result* out=nullptr;
        if (mode==0) {
            GpuMeRef missing=ref;
            missing.low2=nullptr;
            if (svt_gpu_me_acquire10(&src,0,&missing,1,W,H,&out)) return 1;
        }
        void* handle=mode==3 ? svt_gpu_me_acquire(src.y,src.stride,src.pic_num,0,&ref,1,W,H,&out)
                             : svt_gpu_me_acquire10(&src,mode==1 ? 1 : 0,&ref,1,W,H,&out);
        if (!handle) { std::fprintf(stderr,"CUDA result unavailable\n"); return 2; }
        if (mode==0 && (out[0].mv[0]!=1 || out[0].sad[0]!=0)) return 1;
        if (mode==3) {
            for (int& v:a.full.data) v>>=2;
            for (int& v:b.full.data) v>>=2;
        }
        check(a.full,b.full,out,mode==3 ? 1 : 4);
        svt_gpu_me_release(handle);
        std::printf("PASS case %d (340 vectors and SADs)\n",mode);
    }
    return 0;
}
