// The 8x8 AVX2 transpose sequence is adapted from Danmoreng/qwen35-cpu
// commit 940cb16c11ac15ccf7eda855ae82a24d7cdacf67 (MIT License).
// License text: THIRD_PARTY_LICENSES/qwen35-cpu-MIT.txt.
#include "inference/cpu/cpu_thread_pool.hpp"
#include "inference/cpu/qwen35_attention.hpp"
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

#ifndef INFERENCE_ENABLE_PARALLEL_ATTENTION_HEAD_GROUPS
#define INFERENCE_ENABLE_PARALLEL_ATTENTION_HEAD_GROUPS 0
#endif

#ifndef INFERENCE_ENABLE_PARALLEL_PREFILL_ATTENTION_PIPELINE
#define INFERENCE_ENABLE_PARALLEL_PREFILL_ATTENTION_PIPELINE 0
#endif

namespace inference {
namespace {
constexpr std::size_t D=256, QH=8, KVH=2, GROUP=4, B=64, QT=8;
constexpr float SCALE=1.0F/16.0F;
inline __m256 exp8(__m256 x) noexcept {
 x=_mm256_min_ps(x,_mm256_set1_ps(88.3762626647949F));
 x=_mm256_max_ps(x,_mm256_set1_ps(-88.3762626647949F));
 __m256 e=_mm256_fmadd_ps(x,_mm256_set1_ps(1.44269504088896341F),_mm256_set1_ps(0.5F));
 e=_mm256_floor_ps(e);
 x=_mm256_fnmadd_ps(e,_mm256_set1_ps(0.693359375F),x);
 x=_mm256_fnmadd_ps(e,_mm256_set1_ps(-2.12194440e-4F),x);
 const __m256 x2=_mm256_mul_ps(x,x);
 __m256 p=_mm256_set1_ps(1.9875691500e-4F);
 p=_mm256_fmadd_ps(p,x,_mm256_set1_ps(1.3981999507e-3F));
 p=_mm256_fmadd_ps(p,x,_mm256_set1_ps(8.3334519073e-3F));
 p=_mm256_fmadd_ps(p,x,_mm256_set1_ps(4.1665795894e-2F));
 p=_mm256_fmadd_ps(p,x,_mm256_set1_ps(1.6666665459e-1F));
 p=_mm256_fmadd_ps(p,x,_mm256_set1_ps(5.0000001201e-1F));
 p=_mm256_add_ps(_mm256_fmadd_ps(p,x2,x),_mm256_set1_ps(1.0F));
 __m256i ie=_mm256_cvttps_epi32(e);
 ie=_mm256_slli_epi32(_mm256_add_epi32(ie,_mm256_set1_epi32(127)),23);
 return _mm256_mul_ps(p,_mm256_castsi256_ps(ie));
}
inline float sum8(__m256 v) noexcept {
 __m128 h=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
 h=_mm_add_ps(h,_mm_movehl_ps(h,h));
 return _mm_cvtss_f32(_mm_add_ss(h,_mm_shuffle_ps(h,h,1)));
}
inline void transpose8(const float* in,std::size_t is,float* out,std::size_t os) noexcept {
 const __m256 r0=_mm256_loadu_ps(in+0*is),r1=_mm256_loadu_ps(in+1*is);
 const __m256 r2=_mm256_loadu_ps(in+2*is),r3=_mm256_loadu_ps(in+3*is);
 const __m256 r4=_mm256_loadu_ps(in+4*is),r5=_mm256_loadu_ps(in+5*is);
 const __m256 r6=_mm256_loadu_ps(in+6*is),r7=_mm256_loadu_ps(in+7*is);
 const __m256 t0=_mm256_unpacklo_ps(r0,r1),t1=_mm256_unpackhi_ps(r0,r1);
 const __m256 t2=_mm256_unpacklo_ps(r2,r3),t3=_mm256_unpackhi_ps(r2,r3);
 const __m256 t4=_mm256_unpacklo_ps(r4,r5),t5=_mm256_unpackhi_ps(r4,r5);
 const __m256 t6=_mm256_unpacklo_ps(r6,r7),t7=_mm256_unpackhi_ps(r6,r7);
 const __m256 s0=_mm256_shuffle_ps(t0,t2,0x44),s1=_mm256_shuffle_ps(t0,t2,0xee);
 const __m256 s2=_mm256_shuffle_ps(t1,t3,0x44),s3=_mm256_shuffle_ps(t1,t3,0xee);
 const __m256 s4=_mm256_shuffle_ps(t4,t6,0x44),s5=_mm256_shuffle_ps(t4,t6,0xee);
 const __m256 s6=_mm256_shuffle_ps(t5,t7,0x44),s7=_mm256_shuffle_ps(t5,t7,0xee);
 _mm256_storeu_ps(out+0*os,_mm256_permute2f128_ps(s0,s4,0x20));
 _mm256_storeu_ps(out+1*os,_mm256_permute2f128_ps(s1,s5,0x20));
 _mm256_storeu_ps(out+2*os,_mm256_permute2f128_ps(s2,s6,0x20));
 _mm256_storeu_ps(out+3*os,_mm256_permute2f128_ps(s3,s7,0x20));
 _mm256_storeu_ps(out+4*os,_mm256_permute2f128_ps(s0,s4,0x31));
 _mm256_storeu_ps(out+5*os,_mm256_permute2f128_ps(s1,s5,0x31));
 _mm256_storeu_ps(out+6*os,_mm256_permute2f128_ps(s2,s6,0x31));
 _mm256_storeu_ps(out+7*os,_mm256_permute2f128_ps(s3,s7,0x31));
}
inline void pack_kv(std::span<const float> k,std::span<const float> v,std::size_t base,
 std::size_t count,std::size_t kvh,float* kp,float* vp) noexcept {
 constexpr std::size_t stride=KVH*D;
 std::fill_n(kp,D*B,0.0F); std::fill_n(vp,B*D,0.0F);
 for(std::size_t t=0;t<count;t+=8) {
  const auto valid=std::min<std::size_t>(8,count-t);
  if(valid==8) {
   const float* row=k.data()+(base+t)*stride+kvh*D;
   for(std::size_t d=0;d<D;d+=8) transpose8(row+d,stride,kp+d*B+t,B);
  } else for(std::size_t j=0;j<valid;++j) {
   const float* row=k.data()+(base+t+j)*stride+kvh*D;
   for(std::size_t d=0;d<D;++d) kp[d*B+t+j]=row[d];
  }
 }
 for(std::size_t t=0;t<count;++t)
  std::copy_n(v.data()+(base+t)*stride+kvh*D,D,vp+t*D);
}
inline void pack_key_panel(std::span<const float> k,std::size_t base,
 std::size_t count,std::size_t kvh,float* kp) noexcept {
 constexpr std::size_t stride=KVH*D;
 std::fill_n(kp,D*B,0.0F);
 for(std::size_t t=0;t<count;t+=8) {
  const auto valid=std::min<std::size_t>(8,count-t);
  if(valid==8) {
   const float* row=k.data()+(base+t)*stride+kvh*D;
   for(std::size_t d=0;d<D;d+=8) transpose8(row+d,stride,kp+d*B+t,B);
  } else {
   for(std::size_t j=0;j<valid;++j) {
    const float* row=k.data()+(base+t+j)*stride+kvh*D;
    for(std::size_t d=0;d<D;++d) kp[d*B+t+j]=row[d];
   }
  }
 }
}
inline void dot4(const float* q,const float* kp,float scores[4][64]) noexcept {
 __m256 a[4][8]; for(auto& row:a) for(auto& x:row) x=_mm256_setzero_ps();
 for(std::size_t d=0;d<D;++d) {
  const __m256 k[8]={
   _mm256_loadu_ps(kp+d*B+0),_mm256_loadu_ps(kp+d*B+8),
   _mm256_loadu_ps(kp+d*B+16),_mm256_loadu_ps(kp+d*B+24),
   _mm256_loadu_ps(kp+d*B+32),_mm256_loadu_ps(kp+d*B+40),
   _mm256_loadu_ps(kp+d*B+48),_mm256_loadu_ps(kp+d*B+56)};
  for(std::size_t h=0;h<4;++h) {
   const __m256 qv=_mm256_set1_ps(q[h*D+d]);
   for(std::size_t p=0;p<8;++p) a[h][p]=_mm256_fmadd_ps(qv,k[p],a[h][p]);
  }
 }
 const __m256 scale=_mm256_set1_ps(SCALE);
 for(std::size_t h=0;h<4;++h) for(std::size_t p=0;p<8;++p)
  _mm256_storeu_ps(scores[h]+p*8,_mm256_mul_ps(a[h][p],scale));
}
// Update all four GQA query heads together. One V vector load feeds
// four independent online-softmax accumulators instead of re-reading V four times.
inline void update_online_four(
 const float scores[GROUP][B],std::size_t valid,
 float maxima[GROUP],float sums[GROUP],
 float* outputs[GROUP],const float* vp,std::size_t value_stride,
 float probabilities[GROUP][B]) noexcept {
 float old_scales[GROUP];
 for(std::size_t h=0;h<GROUP;++h) {
  float block_max=-std::numeric_limits<float>::infinity();
  for(std::size_t i=0;i<valid;++i) block_max=std::max(block_max,scores[h][i]);
  const float next=std::max(maxima[h],block_max);
  old_scales[h]=std::isfinite(maxima[h])?std::exp(maxima[h]-next):0.0F;
  __m256 expsum=_mm256_setzero_ps();
  alignas(32) float lanes[8];
  for(std::size_t i=0;i<B;i+=8) {
   for(std::size_t j=0;j<8;++j) lanes[j]=(i+j<valid)?scores[h][i+j]-next:-88.0F;
   const __m256 e=exp8(_mm256_load_ps(lanes));
   _mm256_storeu_ps(probabilities[h]+i,e);
   expsum=_mm256_add_ps(expsum,e);
  }
  sums[h]=sums[h]*old_scales[h]+sum8(expsum);
  std::fill(probabilities[h]+valid,probabilities[h]+B,0.0F);
  maxima[h]=next;
 }
 for(std::size_t d=0;d<D;d+=8) {
  __m256 accum[GROUP];
  for(std::size_t h=0;h<GROUP;++h) {
   accum[h]=_mm256_mul_ps(
       _mm256_loadu_ps(outputs[h]+d),_mm256_set1_ps(old_scales[h]));
  }
  for(std::size_t p=0;p<valid;++p) {
   const __m256 value=_mm256_loadu_ps(vp+p*value_stride+d);
   for(std::size_t h=0;h<GROUP;++h) {
    accum[h]=_mm256_fmadd_ps(
        _mm256_set1_ps(probabilities[h][p]),value,accum[h]);
   }
  }
  for(std::size_t h=0;h<GROUP;++h) _mm256_storeu_ps(outputs[h]+d,accum[h]);
 }
}
inline void dot8(const float* q0,const float* q1,const float* kp,
 std::size_t key_stride,float scores[2][GROUP][B]) noexcept {
 // One key vector feeds both adjacent query positions and all four GQA heads.
 for(std::size_t p=0;p<8U;++p) {
  __m256 accum[2][GROUP];
  for(std::size_t t=0;t<2U;++t)
   for(std::size_t h=0;h<GROUP;++h)
    accum[t][h]=_mm256_setzero_ps();
  for(std::size_t d=0;d<D;++d) {
   const __m256 key=_mm256_loadu_ps(kp+d*key_stride+p*8U);
   for(std::size_t h=0;h<GROUP;++h) {
    accum[0][h]=_mm256_fmadd_ps(
        _mm256_set1_ps(q0[h*D+d]),key,accum[0][h]);
    accum[1][h]=_mm256_fmadd_ps(
        _mm256_set1_ps(q1[h*D+d]),key,accum[1][h]);
   }
  }
  const __m256 scale=_mm256_set1_ps(SCALE);
  for(std::size_t h=0;h<GROUP;++h) {
   _mm256_storeu_ps(scores[0][h]+p*8U,_mm256_mul_ps(accum[0][h],scale));
   _mm256_storeu_ps(scores[1][h]+p*8U,_mm256_mul_ps(accum[1][h],scale));
  }
 }
}
inline void update_online_eight(
 const float scores[2][GROUP][B],const std::size_t valid[2],
 float maxima[2][GROUP],float sums[2][GROUP],
 float* outputs[2][GROUP],const float* vp,std::size_t value_stride,
 float probabilities[2][GROUP][B]) noexcept {
 float old_scales[2][GROUP];
 for(std::size_t t=0;t<2U;++t) {
  for(std::size_t h=0;h<GROUP;++h) {
   float block_max=-std::numeric_limits<float>::infinity();
   for(std::size_t i=0;i<valid[t];++i)
    block_max=std::max(block_max,scores[t][h][i]);
   const float next=std::max(maxima[t][h],block_max);
   old_scales[t][h]=std::isfinite(maxima[t][h])
       ?std::exp(maxima[t][h]-next):0.0F;
   __m256 expsum=_mm256_setzero_ps();
   alignas(32) float lanes[8];
   for(std::size_t i=0;i<B;i+=8U) {
    for(std::size_t j=0;j<8U;++j)
     lanes[j]=(i+j<valid[t])?scores[t][h][i+j]-next:-88.0F;
    const __m256 e=exp8(_mm256_load_ps(lanes));
    _mm256_storeu_ps(probabilities[t][h]+i,e);
    expsum=_mm256_add_ps(expsum,e);
   }
   sums[t][h]=sums[t][h]*old_scales[t][h]+sum8(expsum);
   std::fill(probabilities[t][h]+valid[t],probabilities[t][h]+B,0.0F);
   maxima[t][h]=next;
  }
 }
 const std::size_t max_valid=std::max(valid[0],valid[1]);
 for(std::size_t d=0;d<D;d+=8U) {
  __m256 accum[2][GROUP];
  for(std::size_t t=0;t<2U;++t)
   for(std::size_t h=0;h<GROUP;++h)
    accum[t][h]=_mm256_mul_ps(
        _mm256_loadu_ps(outputs[t][h]+d),
        _mm256_set1_ps(old_scales[t][h]));
  for(std::size_t p=0;p<max_valid;++p) {
   const __m256 value=_mm256_loadu_ps(vp+p*value_stride+d);
   for(std::size_t t=0;t<2U;++t)
    for(std::size_t h=0;h<GROUP;++h)
     accum[t][h]=_mm256_fmadd_ps(
         _mm256_set1_ps(probabilities[t][h][p]),value,accum[t][h]);
  }
  for(std::size_t t=0;t<2U;++t)
   for(std::size_t h=0;h<GROUP;++h)
    _mm256_storeu_ps(outputs[t][h]+d,accum[t][h]);
 }
}
inline void dot2(const float* q,const float* kp,float scores[2][64]) noexcept {
 __m256 a[2][8];
 for(auto& row:a) for(auto& x:row) x=_mm256_setzero_ps();
 for(std::size_t d=0;d<D;++d) {
  const __m256 q0=_mm256_set1_ps(q[0U*D+d]);
  const __m256 q1=_mm256_set1_ps(q[1U*D+d]);
  for(std::size_t p=0;p<8;++p) {
   const __m256 key=_mm256_loadu_ps(kp+d*B+p*8U);
   a[0][p]=_mm256_fmadd_ps(q0,key,a[0][p]);
   a[1][p]=_mm256_fmadd_ps(q1,key,a[1][p]);
  }
 }
 const __m256 scale=_mm256_set1_ps(SCALE);
 for(std::size_t h=0;h<2;++h) for(std::size_t p=0;p<8;++p)
  _mm256_storeu_ps(scores[h]+p*8U,_mm256_mul_ps(a[h][p],scale));
}
inline void update_online_two(
 const float scores[2][B],std::size_t valid,
 float maxima[2],float sums[2],
 float* outputs[2],const float* vp,std::size_t value_stride,
 float probabilities[2][B]) noexcept {
 float old_scales[2];
 for(std::size_t h=0;h<2;++h) {
  float block_max=-std::numeric_limits<float>::infinity();
  for(std::size_t i=0;i<valid;++i) block_max=std::max(block_max,scores[h][i]);
  const float next=std::max(maxima[h],block_max);
  old_scales[h]=std::isfinite(maxima[h])?std::exp(maxima[h]-next):0.0F;
  __m256 expsum=_mm256_setzero_ps();
  alignas(32) float lanes[8];
  for(std::size_t i=0;i<B;i+=8) {
   for(std::size_t j=0;j<8;++j) lanes[j]=(i+j<valid)?scores[h][i+j]-next:-88.0F;
   const __m256 e=exp8(_mm256_load_ps(lanes));
   _mm256_storeu_ps(probabilities[h]+i,e);
   expsum=_mm256_add_ps(expsum,e);
  }
  sums[h]=sums[h]*old_scales[h]+sum8(expsum);
  std::fill(probabilities[h]+valid,probabilities[h]+B,0.0F);
  maxima[h]=next;
 }
 for(std::size_t d=0;d<D;d+=8) {
  __m256 accum[2];
  for(std::size_t h=0;h<2;++h) {
   accum[h]=_mm256_mul_ps(
       _mm256_loadu_ps(outputs[h]+d),_mm256_set1_ps(old_scales[h]));
  }
  for(std::size_t p=0;p<valid;++p) {
   const __m256 value=_mm256_loadu_ps(vp+p*value_stride+d);
   for(std::size_t h=0;h<2;++h) {
    accum[h]=_mm256_fmadd_ps(
        _mm256_set1_ps(probabilities[h][p]),value,accum[h]);
   }
  }
  for(std::size_t h=0;h<2;++h) _mm256_storeu_ps(outputs[h]+d,accum[h]);
 }
}
}
bool qwen35_attention_prefill_grouped_tiled_avx2_unchecked(
 std::span<const float> q,std::span<const float> k,std::span<const float> v,
 std::size_t initial,std::size_t batch,std::span<float> out) {
 const std::size_t tiles=(batch+QT-1)/QT,tasks=KVH*tiles;
 const std::size_t end_position=initial+batch;
 const std::size_t blocks=(end_position+B-1U)/B;
 constexpr std::size_t packed_per_head=D*B;
 if(blocks==0 || blocks>std::numeric_limits<std::size_t>::max()/(KVH*packed_per_head))
  return false;

 // Pack each KV block once. All query tiles then share these K/V panels,
 // avoiding redundant prefix copies as the number of query tiles grows.
 const std::size_t packed_size=KVH*blocks*packed_per_head;
 std::vector<float> packed_keys(packed_size);
 std::vector<float> packed_values(packed_size);
 CpuThreadPool::instance().parallel_for(KVH*blocks,1,[&](std::size_t first,std::size_t last) {
  for(std::size_t task=first;task<last;++task) {
   const std::size_t kvh=task/blocks,block=task%blocks,base=block*B;
   const std::size_t count=std::min(B,end_position-base);
   const std::size_t offset=task*packed_per_head;
   pack_kv(k,v,base,count,kvh,packed_keys.data()+offset,packed_values.data()+offset);
  }
 });

 auto run=[&](std::size_t first,std::size_t last) {
  alignas(32) float scores[GROUP][B],probs[GROUP][B];
  float accum[QT][GROUP][D],maxima[QT][GROUP],sums[QT][GROUP];
  for(std::size_t task=first;task<last;++task) {
   const std::size_t kvh=task/tiles,first_token=(task%tiles)*QT;
   const std::size_t token_count=std::min(QT,batch-first_token);
   for(std::size_t t=0;t<QT;++t) for(std::size_t h=0;h<GROUP;++h) {
    maxima[t][h]=-std::numeric_limits<float>::infinity(); sums[t][h]=0;
    std::fill_n(accum[t][h],D,0.0F);
   }
   const std::size_t end=initial+first_token+token_count;
   const std::size_t last_block=(end+B-1U)/B;
#if INFERENCE_ENABLE_PARALLEL_PREFILL_ATTENTION_PIPELINE
   for(std::size_t local=0;local<token_count;local+=2U) {
    if(local+1U<token_count) {
     alignas(32) float scores_pair[2][GROUP][B];
     alignas(32) float probs_pair[2][GROUP][B];
     float* outputs_pair[2][GROUP];
     for(std::size_t t=0;t<2U;++t)
      for(std::size_t h=0;h<GROUP;++h)
       outputs_pair[t][h]=accum[local+t][h];
     const float* query0=q.data()+
         (first_token+local)*QH*D+kvh*GROUP*D;
     const float* query1=q.data()+
         (first_token+local+1U)*QH*D+kvh*GROUP*D;
     for(std::size_t block=0;block<last_block;++block) {
      const std::size_t base=block*B;
      const std::size_t count=std::min(B,end_position-base);
      const std::size_t pos0=initial+first_token+local;
      const std::size_t pos1=pos0+1U;
      const std::size_t valid[2]={
       pos0>=base?std::min(count,pos0-base+1U):0U,
       pos1>=base?std::min(count,pos1-base+1U):0U};
      if(std::max(valid[0],valid[1])==0U) continue;
      const std::size_t packed_task=kvh*blocks+block;
      const std::size_t offset=packed_task*packed_per_head;
      const float* kp=packed_keys.data()+offset;
      const float* vp=packed_values.data()+offset;
      dot8(query0,query1,kp,B,scores_pair);
      update_online_eight(scores_pair,valid,maxima+local,sums+local,
          outputs_pair,vp,D,probs_pair);
     }
    } else {
     const std::size_t token=first_token+local;
     const std::size_t position=initial+token;
     for(std::size_t block=0;block<last_block;++block) {
      const std::size_t base=block*B;
      const std::size_t count=std::min(B,end_position-base);
      const std::size_t valid=position>=base?std::min(count,position-base+1U):0U;
      if(!valid) continue;
      const std::size_t packed_task=kvh*blocks+block;
      const std::size_t offset=packed_task*packed_per_head;
      const float* kp=packed_keys.data()+offset;
      const float* vp=packed_values.data()+offset;
      const float* query=q.data()+token*QH*D+kvh*GROUP*D;
      dot4(query,kp,scores);
      float* outputs[GROUP];
      for(std::size_t h=0;h<GROUP;++h) outputs[h]=accum[local][h];
      update_online_four(scores,valid,maxima[local],sums[local],outputs,vp,D,probs);
     }
    }
   }
   static std::atomic_flag reported_prefill_query_pair=ATOMIC_FLAG_INIT;
   if(!reported_prefill_query_pair.test_and_set(std::memory_order_relaxed))
    std::fputs("NEW1_PREFILL_QUERY_PAIR_KERNEL=active\n",stderr);
#else
   for(std::size_t block=0;block<last_block;++block) {
    const std::size_t base=block*B;
    const std::size_t count=std::min(B,end_position-base);
    const std::size_t packed_task=kvh*blocks+block;
    const std::size_t offset=packed_task*packed_per_head;
    const float* kp=packed_keys.data()+offset;
    const float* vp=packed_values.data()+offset;
    for(std::size_t local=0;local<token_count;++local) {
     const std::size_t token=first_token+local,pos=initial+token;
     const std::size_t valid=pos>=base?std::min(count,pos-base+1):0;
     if(!valid) continue;
     const float* query=q.data()+token*QH*D+kvh*GROUP*D;
     dot4(query,kp,scores);
     float* outputs[GROUP];
     for(std::size_t h=0;h<GROUP;++h) outputs[h]=accum[local][h];
     update_online_four(scores,valid,maxima[local],sums[local],outputs,vp,D,probs);
    }
   }
#endif
   for(std::size_t local=0;local<token_count;++local) {
    const std::size_t token=first_token+local;
    for(std::size_t h=0;h<GROUP;++h) {
     float* dst=out.data()+(token*QH+kvh*GROUP+h)*D;
     const __m256 inv=_mm256_set1_ps(1.0F/sums[local][h]);
     for(std::size_t d=0;d<D;d+=8)
      _mm256_storeu_ps(dst+d,_mm256_mul_ps(_mm256_loadu_ps(accum[local][h]+d),inv));
    }
   }
  }
 };
 CpuThreadPool::instance().parallel_for(tasks,1,run);
 return true;
}

bool qwen35_attention_decode_grouped_cached_tiled_avx2_unchecked(
 std::span<const float> q,std::span<const float> k,std::span<const float> v,
 std::size_t max_context,std::size_t position,
 Qwen35AttentionKeyPanelCache& cache,std::span<float> out) {
 constexpr std::size_t stride=KVH*D;
 if(max_context==0 || position>=max_context
    || max_context>std::numeric_limits<std::size_t>::max()/stride
    || q.size()!=QH*D || k.size()!=max_context*stride
    || v.size()!=max_context*stride || out.size()!=QH*D) return false;

 const std::size_t end_position=position+1U;
 const std::size_t blocks=(end_position+B-1U)/B;
 constexpr std::size_t packed_per_head=D*B;
 const std::size_t packed_size=blocks*KVH*packed_per_head;
 const bool can_append=cache.valid
    && cache.max_context==max_context
    && cache.end_position==position
    && cache.blocks==(position+B-1U)/B
    && cache.packed_keys.size()==cache.blocks*KVH*packed_per_head;

 if(can_append) {
  if(blocks>cache.blocks) {
   cache.packed_keys.resize(packed_size,0.0F);
  }
  const std::size_t block=position/B;
  const std::size_t local=position%B;
  for(std::size_t kvh=0;kvh<KVH;++kvh) {
   const float* source=k.data()+position*stride+kvh*D;
   float* destination=cache.packed_keys.data()
       +(block*KVH+kvh)*packed_per_head;
   for(std::size_t d=0;d<D;++d)
    destination[d*B+local]=source[d];
  }
 } else {
  cache.packed_keys.resize(packed_size);
  std::fill(cache.packed_keys.begin(),cache.packed_keys.end(),0.0F);
  for(std::size_t block=0;block<blocks;++block) {
   const std::size_t base=block*B;
   const std::size_t count=std::min(B,end_position-base);
   for(std::size_t kvh=0;kvh<KVH;++kvh) {
    float* destination=cache.packed_keys.data()
        +(block*KVH+kvh)*packed_per_head;
    pack_key_panel(k,base,count,kvh,destination);
   }
  }
 }
 cache.max_context=max_context;
 cache.end_position=end_position;
 cache.blocks=blocks;
 cache.valid=true;

 // Decode one token while reusing the persisted transposed K panels. V is
 // already contiguous within each token/head in the sequence KV cache, so
 // load it directly with a KVH*D token stride instead of copying the prefix.
#if INFERENCE_ENABLE_PARALLEL_ATTENTION_HEAD_GROUPS
 // Each KV head owns four query heads. The original schedule assigned one
 // task per KV head, leaving two of the four CPU execution slots unused.
 // Split each four-head group into two fixed two-head tasks. K/V panels are
 // shared in memory and read by both tasks; the per-task working set is halved.
 CpuThreadPool::instance().parallel_for(KVH*2U,1,[&](std::size_t first,std::size_t last) {
  alignas(32) float scores2[2][B],probabilities2[2][B];
  float accum2[2][D],maxima2[2],sums2[2];
  for(std::size_t task=first;task<last;++task) {
   const std::size_t kvh=task/2U;
   const std::size_t query_group=task%2U;
   for(std::size_t h=0;h<2U;++h) {
    maxima2[h]=-std::numeric_limits<float>::infinity();
    sums2[h]=0.0F;
    std::fill_n(accum2[h],D,0.0F);
   }
   const float* query=q.data()+(kvh*GROUP+query_group*2U)*D;
   for(std::size_t block=0;block<blocks;++block) {
    const std::size_t base=block*B;
    const std::size_t valid=std::min(B,end_position-base);
    const float* kp=cache.packed_keys.data()
        +(block*KVH+kvh)*packed_per_head;
    const float* vp=v.data()+base*stride+kvh*D;
    dot2(query,kp,scores2);
    float* outputs2[2]={accum2[0],accum2[1]};
    update_online_two(scores2,valid,maxima2,sums2,outputs2,vp,stride,probabilities2);
   }
   for(std::size_t h=0;h<2U;++h) {
    float* destination=out.data()+(kvh*GROUP+query_group*2U+h)*D;
    const __m256 inverse=_mm256_set1_ps(1.0F/sums2[h]);
    for(std::size_t d=0;d<D;d+=8) {
     _mm256_storeu_ps(destination+d,
       _mm256_mul_ps(_mm256_loadu_ps(accum2[h]+d),inverse));
    }
   }
  }
 });
 static std::atomic_flag reported_parallel_attention_groups=ATOMIC_FLAG_INIT;
 if(!reported_parallel_attention_groups.test_and_set(std::memory_order_relaxed)) {
  std::fputs("NEW1_PARALLEL_ATTENTION_HEAD_GROUPS=active\n",stderr);
 }
#else
 CpuThreadPool::instance().parallel_for(KVH,1,[&](std::size_t first,std::size_t last) {
  alignas(32) float scores[GROUP][B],probabilities[GROUP][B];
  float accum[GROUP][D],maxima[GROUP],sums[GROUP];
  for(std::size_t kvh=first;kvh<last;++kvh) {
   for(std::size_t h=0;h<GROUP;++h) {
    maxima[h]=-std::numeric_limits<float>::infinity();
    sums[h]=0.0F;
    std::fill_n(accum[h],D,0.0F);
   }
   const float* query=q.data()+kvh*GROUP*D;
   for(std::size_t block=0;block<blocks;++block) {
    const std::size_t base=block*B;
    const std::size_t valid=std::min(B,end_position-base);
    const float* kp=cache.packed_keys.data()
        +(block*KVH+kvh)*packed_per_head;
    const float* vp=v.data()+base*stride+kvh*D;
    dot4(query,kp,scores);
    float* outputs[GROUP];
    for(std::size_t h=0;h<GROUP;++h) outputs[h]=accum[h];
    update_online_four(scores,valid,maxima,sums,outputs,vp,stride,probabilities);
   }
   for(std::size_t h=0;h<GROUP;++h) {
    float* destination=out.data()+(kvh*GROUP+h)*D;
    const __m256 inverse=_mm256_set1_ps(1.0F/sums[h]);
    for(std::size_t d=0;d<D;d+=8) {
     _mm256_storeu_ps(destination+d,
       _mm256_mul_ps(_mm256_loadu_ps(accum[h]+d),inverse));
    }
   }
  }
 });
#endif
 return true;
}
} // namespace inference
