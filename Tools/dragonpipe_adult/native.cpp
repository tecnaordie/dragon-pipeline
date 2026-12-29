// CPU audit and orthographic z-buffer. All coordinates are in mesh space.
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstring>
#define API extern "C" __declspec(dllexport)
struct V {
    float x,y,z;
    V operator+(V b) const {return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const {return {x-b.x,y-b.y,z-b.z};}
    V operator*(float s) const {return {x*s,y*s,z*s};}
    float dot(V b) const {return x*b.x+y*b.y+z*b.z;}
    float len() const {return sqrtf(dot(*this));}
};
struct Mat {
    float a[3][4];
    V eval(V p,float w=1) const {
        V q; for(int k=0;k<3;k++) (&q.x)[k]=a[k][0]*p.x+a[k][1]*p.y+a[k][2]*p.z+a[k][3]*w;
        return q;
    }
};
struct Edge {int i,j;};
struct IDs {uint16_t id[4];};
struct Weights {float w[4];};
V skin(V p,IDs j,Weights w,const Mat* s,float t=1) {
    V v{};for(int i=0;i<4;i++) if(w.w[i]) v=v+s[j.id[i]].eval(p,t)*w.w[i];return v;
}
API void deform(int n,V* p,IDs* j,Weights* w,Mat* s,V* q,int position){
    for(int i=0;i<n;i++) q[i]=skin(p[i],j[i],w[i],s,float(position));
}
// For each unique edge keep its worst frame. For each vertex measure the
// change in offset from its one-ring centroid, independent of rigid rotations.
API void audit(int n,V* p,IDs* j,Weights* w,int ne,Edge* e,int nb,int nf,Mat* s,float* ratio,float* spike,float* low){
    std::vector<V> q(n),sum(n);
    std::vector<float> inv(ne),degree(n),rest(n);
    for(int k=0;k<ne;k++){
        auto [a,b]=e[k];inv[k]=1/(p[a]-p[b]).len();degree[a]++;degree[b]++;
    }
    for(int f=-1;f<nf;f++){
        if(f<0)std::copy(p,p+n,q.begin());
        else deform(n,p,j,w,s+nb*f,q.data(),1);
        std::fill(sum.begin(),sum.end(),V{});
        for(int k=0;k<ne;k++){
            auto [a,b]=e[k]; V d=q[a]-q[b];
            sum[a]=sum[a]+d;sum[b]=sum[b]-d;
            if(f>=0)ratio[k]=std::max(ratio[k],d.len()*inv[k]);
        }
        float y=1e9f;
        for(int i=0;i<n;i++)if(degree[i]){
            float h=sum[i].len()/degree[i]; y=std::min(y,q[i].y);
            if(f<0)rest[i]=h;else spike[i]=std::max(spike[i],h-rest[i]);
        }
        if(f>=0)low[f]=y;
    }
}
// Project offending edges back toward their common blend. Enforce sparse
// influences after each update and prohibit wing influence on the mane.
void mix(IDs& ja,Weights& wa,IDs jb,Weights wb,float t,bool mask,uint8_t* wing){
    float vals[8]{};uint16_t keys[8];int count=0;
    for(int k=0;k<8;k++){
        int id=k<4?ja.id[k]:jb.id[k-4]; float v=k<4?wa.w[k]*(1-t):wb.w[k-4]*t;
        if(!v || (mask && wing[id]))continue;
        int u=0;while(u<count&&keys[u]!=id)u++;
        if(u==count)keys[count++]=uint16_t(id);
        vals[u]+=v;
    }
    if(!count)return;
    float total=0;ja={};wa={};
    for(int k=0;k<std::min(count,4);k++){
        int u=int(std::max_element(vals,vals+count)-vals);
        ja.id[k]=keys[u];wa.w[k]=vals[u];total+=vals[u];vals[u]=0;
    }
    for(float& v:wa.w)v/=total;
}
API void project(V* p,IDs* j,Weights* w,int ne,Edge* e,int nb,int nf,Mat* s,uint8_t* mask,uint8_t* wing,int passes,float limit){
    std::vector<int> worst(ne);
    for(int iter=0;iter<passes;iter++){
        int edits=0;
        for(int h=0;h<ne;h++){
            int k=iter%2?ne-1-h:h;
            auto [a,b]=e[k];
            float len=(p[a]-p[b]).len(), bound=len*limit;
            float maxr=0;
            for(int u=0;u<(iter%4==0?nf:1);u++){
                int f=iter%4==0?u:worst[k];
                auto m=s+nb*f;
                auto delta=skin(p[a],j[a],w[a],m)-skin(p[b],j[b],w[b],m);
                float r=delta.dot(delta);
                if(r>maxr){maxr=r;worst[k]=f;}
            }
            if(maxr<=bound*bound)continue;
            float t=std::min(.5f,.08f+.5f*(1-bound/sqrtf(maxr)));
            auto ja=j[a];auto wa=w[a];
            mix(j[a],w[a],j[b],w[b],t,mask[a],wing);
            mix(j[b],w[b],ja,wa,t,mask[b],wing);
            edits++;
        }
        if(iter%4==0&&!edits)break;
    }
}
// A fixed patch has an artificial boundary. Follow edited endpoints out
// through the complete graph and re-test only touched edges. A changed pair
// is always visited again, including after top-four quantization.
API void propagate(int n,V* p,IDs* j,Weights* w,int ne,Edge* e,int nb,int nf,Mat* s,uint8_t* mask,uint8_t* wing,int passes){
    std::vector<int> stamp(n,0);
    std::vector<float> length(ne);
    for(int k=0;k<ne;k++)length[k]=(p[e[k].i]-p[e[k].j]).len();
    for(int it=0;it<passes;it++){
        int edits=0;
        float limit=it<passes/2?2.45f:it<passes*3/4?2.69f:3.10f;
        for(int h=0;h<ne;h++){
            int k=it%2?h:ne-1-h;
            auto [a,b]=e[k];
            if(stamp[a]<it && stamp[b]<it)continue;
            auto ratio=[&](){
                float worst=0;
                for(int f=0;f<nf;f++){
                    auto m=s+nb*f;
                    V d=skin(p[a],j[a],w[a],m)-skin(p[b],j[b],w[b],m);
                    worst=std::max(worst,d.dot(d));
                }
                return sqrtf(worst)/length[k];
            };
            float r=ratio();
            if(r<=limit)continue;
            float t=std::min(.5f,.03f+.52f*(r-limit)/(r-1));
            auto ja=j[a],jb=j[b];auto wa=w[a],wb=w[b];
            mix(j[a],w[a],jb,wb,t,mask[a],wing);
            mix(j[b],w[b],ja,wa,t,mask[b],wing);
            if(ratio()>limit && mask[a]==mask[b]){
                // A mismatched fourth influence can cost more strain than
                // the other three combined. Use the common sparse basis.
                j[a]=ja;w[a]=wa;
                mix(j[a],w[a],jb,wb,.5f,mask[a],wing);
                j[b]=j[a];w[b]=w[a];
            }
            stamp[a]=stamp[b]=it+1;edits++;
        }
        if(!edits)break;
    }
}
V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
struct Box{V lo,hi;};
Box box(V a,V b,V c){
    Box bounds;
    for(int i=0;i<3;i++){
        float x=(&a.x)[i],y=(&b.x)[i],z=(&c.x)[i];
        (&bounds.lo.x)[i]=std::min({x,y,z});
        (&bounds.hi.x)[i]=std::max({x,y,z});
    }
    return bounds;
}
bool overlap(Box a,Box b){
    return a.lo.x<=b.hi.x && b.lo.x<=a.hi.x && a.lo.y<=b.hi.y && b.lo.y<=a.hi.y && a.lo.z<=b.hi.z && b.lo.z<=a.hi.z;
}
bool through(V a,V b,V c,V x,V y){
    V d=y-x,u=b-a,v=c-a,t=x-a;
    V h=cross(d,v),q=cross(t,u);
    float det=u.dot(h);
    if(fabsf(det)<1e-13f)return false;
    float s=t.dot(h)/det,r=d.dot(q)/det,k=v.dot(q)/det;
    return s>0 && r>0 && s+r<1 && k>0 && k<1;
}
// Compare two disjoint anatomical regions. Test both sets of triangle edges.
API void intersect(V* p,int na,int* a,int nb,int* b,int* hits){
    std::vector<Box> boxes(nb);
    for(int j=0;j<nb;j++)boxes[j]=box(p[b[3*j]],p[b[3*j+1]],p[b[3*j+2]]);
    if(!nb)return;
    Box overall=boxes[0];
    for(auto bounds:boxes)for(int k=0;k<3;k++){
        (&overall.lo.x)[k]=std::min((&overall.lo.x)[k],(&bounds.lo.x)[k]);
        (&overall.hi.x)[k]=std::max((&overall.hi.x)[k],(&bounds.hi.x)[k]);
    }
    for(int i=0;i<na;i++){
        V x=p[a[3*i]],y=p[a[3*i+1]],z=p[a[3*i+2]];
        Box f=box(x,y,z);
        if(!overlap(f,overall))continue;
        for(int j=0;j<nb;j++)if(overlap(f,boxes[j])){
            V u=p[b[3*j]],v=p[b[3*j+1]],w=p[b[3*j+2]];
            if(through(x,y,z,u,v)||through(x,y,z,v,w)||through(x,y,z,w,u)||
               through(u,v,w,x,y)||through(u,v,w,y,z)||through(u,v,w,z,x)){
                hits[i]=1;break;
            }
        }
    }
}
API void unfilter(int w,int h,int bpp,uint8_t* src,uint8_t* out){
    int bytes=w*bpp;
    for(int y=0;y<h;y++){
        int f=*src++;
        for(int x=0;x<bytes;x++){
            int a=x<bpp?0:out[-bpp],b=y?out[-bytes]:0,c=x>=bpp&&y?out[-bytes-bpp]:0;
            int pa=abs(b-c),pb=abs(a-c),pc=abs(a+b-2*c);
            int pred=f==0?0:f==1?a:f==2?b:f==3?(a+b)/2:pa<=pb&&pa<=pc?a:pb<=pc?b:c;
            *out++=uint8_t((*src++) + pred);
        }
    }
}
struct UV {float u,v;};
struct RGB {uint8_t r,g,b;};
API void raster(int width,int height,RGB* rgb,int nf,int* tri,V* p,V* normal,UV* uv,RGB* tex,int size,V* color){
    std::vector<float> z(width*height,-1e9f);
    for(int f=0;f<nf;f++){
        int i=tri[3*f],j=tri[3*f+1],k=tri[3*f+2];
        V a=p[i],b=p[j],c=p[k],d=b-a,e=c-a;
        float det=d.x*e.y-d.y*e.x;
        if(fabsf(det)<1e-8f)continue;
        int x0=std::max(0,int(ceilf(std::min({a.x,b.x,c.x})))),x1=std::min(width-1,int(floorf(std::max({a.x,b.x,c.x}))));
        int y0=std::max(0,int(ceilf(std::min({a.y,b.y,c.y})))),y1=std::min(height-1,int(floorf(std::max({a.y,b.y,c.y}))));
        for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
            float v=((x-a.x)*e.y-(y-a.y)*e.x)/det,w=(d.x*(y-a.y)-d.y*(x-a.x))/det,u=1-v-w;
            if(std::min({u,v,w})<-.00001f)continue;
            int t=y*width+x;float depth=a.z+v*d.z+w*e.z;
            if(depth<=z[t])continue;
            z[t]=depth;
            V n=normal[i]*u+normal[j]*v+normal[k]*w;
            n=n*(1.f/std::max(.0001f,n.len()));
            float key=n.dot({-.43f,-.66f,.62f});
            float light=.52f+.45f*std::max(0.f,key)+.12f*(1-fabsf(n.z));
            V col;
            if(color)col=color[i]*u+color[j]*v+color[k]*w;
            else{
                int tx=int((uv[i].u*u+uv[j].u*v+uv[k].u*w)*size)&(size-1);
                int ty=int((uv[i].v*u+uv[j].v*v+uv[k].v*w)*size)&(size-1);
                auto cc=tex[ty*size+tx];col={float(cc.r),float(cc.g),float(cc.b)};
            }
            for(int l=0;l<3;l++) (&rgb[t].r)[l]=uint8_t(std::clamp((&col.x)[l]*light,0.f,255.f));
        }
    }
}
