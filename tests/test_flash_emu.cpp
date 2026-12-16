#define Q4_CUDA_EMU 1
#include "src/qwen/4/CUDA/forward_cuda_kernels.cu"
using namespace q4;
static float rnd(){ return (rand()/(float)RAND_MAX)*2-1; }
int run(int Dh,bool q8,int nh,int nkv,int T,int pos0){
  const int kvd=Dh*nkv, qh=Dh*nh, N=pos0+T, seg=Dh+4;
  std::vector<float> q((size_t)T*qh),g((size_t)T*qh),kf((size_t)N*kvd),vf((size_t)N*kvd);
  for(auto&x:q)x=rnd()*2; for(auto&x:g)x=rnd(); for(auto&x:kf)x=rnd(); for(auto&x:vf)x=rnd();
  std::vector<uint8_t> kq((size_t)N*nkv*seg),vq((size_t)N*nkv*seg);
  if(q8) for(int p=0;p<N;++p)for(int h=0;h<nkv;++h)for(int w=0;w<2;++w){
    const float* src=(w?vf:kf).data()+(size_t)p*kvd+h*Dh; uint8_t* d=(w?vq:kq).data()+((size_t)p*nkv+h)*seg;
    float m=0; for(int i=0;i<Dh;++i)m=std::max(m,fabsf(src[i])); float s=m/127.f; if(s==0)s=1;
    memcpy(d,&s,4); for(int i=0;i<Dh;++i)((int8_t*)(d+4))[i]=(int8_t)lrintf(src[i]/s);}
  std::vector<float> o1((size_t)T*qh,0),o2((size_t)T*qh,0);
  const float sc=1.f/sqrtf((float)Dh); const int G=nh/nkv;
  size_t sm1=(size_t)(G*(gk::kAttnChunk+2*Dh)+32)*4;
  if(q8) Q4_LAUNCH(gk::k_attn_pf_q8,dim3(nkv,T),128,sm1,q.data(),kq.data(),vq.data(),g.data(),o1.data(),nh,nkv,Dh,pos0,gk::kAttnChunk,sc,seg);
  else Q4_LAUNCH(gk::k_attn_pf,dim3(nkv,T),128,sm1,q.data(),kf.data(),vf.data(),g.data(),o1.data(),nh,nkv,Dh,kvd,pos0,gk::kAttnChunk,sc);
  const int TQ=gk::kFlBR/G; dim3 grid(nkv,(T+TQ-1)/TQ);
  if(Dh==256){ if(q8) Q4_LAUNCH(gk::k_attn_flash_q8_256,grid,256,gk::kFlSmem,q.data(),kq.data(),vq.data(),nullptr,nullptr,g.data(),o2.data(),nh,nkv,T,kvd,pos0,sc,seg);
    else Q4_LAUNCH(gk::k_attn_flash_f32_256,grid,256,gk::kFlSmem,q.data(),nullptr,nullptr,kf.data(),vf.data(),g.data(),o2.data(),nh,nkv,T,kvd,pos0,sc,seg);}
  else { if(q8) Q4_LAUNCH(gk::k_attn_flash_q8_128,grid,256,gk::kFlSmem,q.data(),kq.data(),vq.data(),nullptr,nullptr,g.data(),o2.data(),nh,nkv,T,kvd,pos0,sc,seg);
    else Q4_LAUNCH(gk::k_attn_flash_f32_128,grid,256,gk::kFlSmem,q.data(),nullptr,nullptr,kf.data(),vf.data(),g.data(),o2.data(),nh,nkv,T,kvd,pos0,sc,seg);}
  double md=0,mx=0; for(size_t i=0;i<o1.size();++i){md=std::max(md,(double)fabsf(o1[i]-o2[i]));mx=std::max(mx,(double)fabsf(o1[i]));}
  printf("Dh=%d q8=%d nh=%d nkv=%d T=%d pos0=%d: maxdiff=%.3e (max|o|=%.3f) %s\n",Dh,q8,nh,nkv,T,pos0,md,mx,md<1e-4?"OK":"FAIL");
  return md<1e-4?0:1;
}
int main(){ int f=0;
 for(int dh: {128,256}) for(int q8: {0,1}){ f+=run(dh,q8,8,2,70,100); f+=run(dh,q8,4,1,37,0); f+=run(dh,q8,8,4,64,63);} 
 return f; }
