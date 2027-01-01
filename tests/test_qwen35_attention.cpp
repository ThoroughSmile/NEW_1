#include "inference/cpu/qwen35_attention.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
void require(bool condition,const std::string& message){if(!condition)throw std::runtime_error(message);}
void put_f16(std::vector<std::byte>& storage,std::size_t offset,std::uint16_t bits){
 storage[offset]=static_cast<std::byte>(bits&0xffU);storage[offset+1]=static_cast<std::byte>((bits>>8U)&0xffU);
}
void add_f16(inference::GGUFLoadedModel&m,const std::string&name,std::vector<std::uint64_t>dims,bool ones=false){
 std::uint64_t count=1;for(auto d:dims)count*=d;const auto offset=m.tensor_storage.size();m.tensor_storage.resize(offset+static_cast<std::size_t>(count*2U),std::byte{0});
 if(ones)for(std::size_t i=0;i<count;++i)put_f16(m.tensor_storage,offset+i*2U,0x3c00U);
 inference::GGUFTensorInfo t;t.name=name;t.dimensions=std::move(dims);t.ggml_type=1;t.element_count=count;t.offset=offset;t.absolute_file_offset=offset;t.byte_size=count*2U;m.file.tensors.push_back(std::move(t));
}
inference::GGUFLoadedModel make_weights(){
 inference::GGUFLoadedModel m;m.file.tensor_ranges_validated=true;
 add_f16(m,"blk.3.attn_norm.weight",{1024},true);
 add_f16(m,"blk.3.attn_qkv.weight",{1024,5120});
 add_f16(m,"blk.3.attn_q_norm.weight",{256},true);
 add_f16(m,"blk.3.attn_k_norm.weight",{256},true);
 add_f16(m,"blk.3.attn_output.weight",{2048,1024});
 add_f16(m,"blk.3.post_attention_norm.weight",{1024},true);
 add_f16(m,"blk.3.ffn_gate.weight",{1024,3584});
 add_f16(m,"blk.3.ffn_up.weight",{1024,3584});
 add_f16(m,"blk.3.ffn_down.weight",{3584,1024});
 return m;
}
inference::Qwen35Config config(){inference::Qwen35Config c;c.embedding_length=1024;c.block_count=24;c.feed_forward_length=3584;c.attention_head_count=8;c.attention_head_count_kv=2;c.attention_key_length=256;c.attention_value_length=256;c.rope_dimension_count=64;c.rope_frequency_base=1.0e7;c.recurrent_layers.assign(24,true);c.recurrent_layers[3]=false;return c;}

void test_tiled_attention_matches_scalar_causal_reference(){
 constexpr std::size_t batch=73,initial=7,context=initial+batch,qh=8,kvh=2,d=256;
 std::vector<float> q(batch*qh*d),k(context*kvh*d),v(context*kvh*d),actual(q.size()),expected(q.size());
 for(std::size_t i=0;i<q.size();++i)q[i]=static_cast<float>(static_cast<int>((i*17U+3U)%67U)-33)*0.0017F;
 for(std::size_t i=0;i<k.size();++i){k[i]=static_cast<float>(static_cast<int>((i*11U+5U)%71U)-35)*0.0013F;v[i]=static_cast<float>(static_cast<int>((i*23U+7U)%83U)-41)*0.0011F;}
 require(inference::qwen35_attention_prefill_grouped_avx2(q,k,v,context,initial,batch,actual),"AVX2 tiled attention test path must execute on the x64 test runner");
 std::vector<float> scores(context);
 for(std::size_t t=0;t<batch;++t)for(std::size_t h=0;h<qh;++h){
  const std::size_t kv=h/4,valid=initial+t+1;const float* query=q.data()+(t*qh+h)*d;
  float maximum=-std::numeric_limits<float>::infinity();
  for(std::size_t p=0;p<valid;++p){const float* key=k.data()+(p*kvh+kv)*d;float score=0;for(std::size_t x=0;x<d;++x)score+=query[x]*key[x];scores[p]=score/16.0F;maximum=std::max(maximum,scores[p]);}
  double denom=0;for(std::size_t p=0;p<valid;++p){scores[p]=std::exp(scores[p]-maximum);denom+=scores[p];}
  float* dst=expected.data()+(t*qh+h)*d;
  for(std::size_t x=0;x<d;++x){double sum=0;for(std::size_t p=0;p<valid;++p)sum+=static_cast<double>(scores[p])*v[(p*kvh+kv)*d+x];dst[x]=static_cast<float>(sum/denom);}
 }
 for(std::size_t i=0;i<actual.size();++i)require(std::abs(actual[i]-expected[i])<2.0e-5F,"tiled grouped attention matches scalar causal reference");
}
void test_tiled_attention_single_token_decode_matches_scalar_reference() {
    constexpr std::size_t batch = 1U;
    constexpr std::size_t initial = 1035U;
    constexpr std::size_t context = initial + batch;
    constexpr std::size_t query_heads = 8U;
    constexpr std::size_t kv_heads = 2U;
    constexpr std::size_t dimension = 256U;
    std::vector<float> queries(batch * query_heads * dimension);
    std::vector<float> keys(context * kv_heads * dimension);
    std::vector<float> values(context * kv_heads * dimension);
    std::vector<float> actual(queries.size()), expected(queries.size());
    for (std::size_t i = 0; i < queries.size(); ++i) {
        queries[i] = static_cast<float>(
            static_cast<int>((i * 17U + 3U) % 67U) - 33) * 0.0017F;
    }
    for (std::size_t i = 0; i < keys.size(); ++i) {
        keys[i] = static_cast<float>(
            static_cast<int>((i * 11U + 5U) % 71U) - 35) * 0.0013F;
        values[i] = static_cast<float>(
            static_cast<int>((i * 23U + 7U) % 83U) - 41) * 0.0011F;
    }
    require(inference::qwen35_attention_prefill_grouped_avx2(
                queries, keys, values, context, initial, batch, actual),
            "AVX2 GQA attention must execute for one-token decode");

    constexpr float scale = 1.0F / 16.0F;
    for (std::size_t head = 0; head < query_heads; ++head) {
        const std::size_t kv_head = head / 4U;
        const float* query = queries.data() + head * dimension;
        std::vector<float> scores(context);
        float maximum = -std::numeric_limits<float>::infinity();
        for (std::size_t position = 0; position < context; ++position) {
            const float* key = keys.data() + (position * kv_heads + kv_head) * dimension;
            float score = 0.0F;
            for (std::size_t d = 0; d < dimension; ++d) {
                score += query[d] * key[d];
            }
            scores[position] = score * scale;
            maximum = std::max(maximum, scores[position]);
        }
        double denominator = 0.0;
        for (float& score : scores) {
            score = std::exp(score - maximum);
            denominator += score;
        }
        float* output = expected.data() + head * dimension;
        for (std::size_t d = 0; d < dimension; ++d) {
            double sum = 0.0;
            for (std::size_t position = 0; position < context; ++position) {
                const float* value = values.data()
                    + (position * kv_heads + kv_head) * dimension;
                sum += static_cast<double>(scores[position]) * value[d];
            }
            output[d] = static_cast<float>(sum / denominator);
        }
    }
    for (std::size_t i = 0; i < actual.size(); ++i) {
        require(std::abs(actual[i] - expected[i]) < 2.0e-5F,
                "single-token tiled GQA attention matches scalar long-context reference");
    }
}

void test_attention_simd_primitives_accuracy_and_tails() {
    constexpr std::size_t count = 259;
    std::vector<float> query(count), key(count), value(count), output(count), expected(count);
    for (std::size_t i = 0; i < count; ++i) {
        query[i] = static_cast<float>(static_cast<int>((i * 17U) % 101U) - 50) / 71.0F;
        key[i] = static_cast<float>(static_cast<int>((i * 29U) % 97U) - 48) / 83.0F;
        value[i] = static_cast<float>(static_cast<int>((i * 11U) % 73U) - 36) / 59.0F;
        output[i] = static_cast<float>(static_cast<int>((i * 7U) % 31U) - 15) / 17.0F;
    }

    double expected_dot = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        expected_dot += static_cast<double>(query[i]) * key[i];
    }
    const float actual_dot = inference::qwen35_attention_dot_f32(query, key);
    require(std::abs(actual_dot - static_cast<float>(expected_dot)) < 2.0e-5F,
            "attention SIMD dot product agrees with the double-precision reference");

    expected = output;
    constexpr float probability = 0.173F;
    for (std::size_t i = 0; i < count; ++i) {
        expected[i] += probability * value[i];
    }
    inference::qwen35_attention_weighted_accumulate_f32(output, value, probability);
    for (std::size_t i = 0; i < count; ++i) {
        require(std::abs(output[i] - expected[i]) < 2.0e-6F,
                "attention SIMD weighted accumulation agrees with the scalar reference");
    }

    bool rejected = false;
    try {
        inference::qwen35_attention_dot_f32(
            std::span<const float>(query).first(10),
            std::span<const float>(key).first(9));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "attention dot product rejects mismatched spans");
}

void test_attention_grouped_simd_primitives_accuracy_and_tails() {
    constexpr std::size_t count = 259;
    std::array<std::vector<float>, 4> queries;
    std::array<std::vector<float>, 4> outputs;
    std::array<std::vector<float>, 4> expected_outputs;
    std::vector<float> key(count), value(count);
    for (std::size_t head = 0; head < 4U; ++head) {
        queries[head].resize(count);
        outputs[head].resize(count);
        for (std::size_t i = 0; i < count; ++i) {
            queries[head][i] = static_cast<float>(
                static_cast<int>((i * (13U + head * 4U)) % 107U) - 53) / 79.0F;
            outputs[head][i] = static_cast<float>(
                static_cast<int>((i * (7U + head * 3U)) % 37U) - 18) / 23.0F;
        }
        expected_outputs[head] = outputs[head];
    }
    for (std::size_t i = 0; i < count; ++i) {
        key[i] = static_cast<float>(static_cast<int>((i * 29U) % 97U) - 48) / 83.0F;
        value[i] = static_cast<float>(static_cast<int>((i * 11U) % 73U) - 36) / 59.0F;
    }

    std::array<std::span<const float>, 4> query_spans;
    std::array<std::span<float>, 4> output_spans;
    for (std::size_t head = 0; head < 4U; ++head) {
        query_spans[head] = std::span<const float>(queries[head]);
        output_spans[head] = std::span<float>(outputs[head]);
    }

    std::array<float, 4> actual_scores{};
    inference::qwen35_attention_dot4_f32(query_spans, key, actual_scores);
    for (std::size_t head = 0; head < 4U; ++head) {
        double expected_score = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            expected_score += static_cast<double>(queries[head][i]) * key[i];
        }
        require(std::abs(actual_scores[head] - static_cast<float>(expected_score)) < 3.0e-5F,
                "grouped attention dot products match independent double-precision references");
    }

    const std::array<float, 4> probabilities{0.13F, 0.27F, 0.41F, 0.19F};
    inference::qwen35_attention_weighted_accumulate4_f32(
        output_spans, value, probabilities);
    for (std::size_t head = 0; head < 4U; ++head) {
        for (std::size_t i = 0; i < count; ++i) {
            expected_outputs[head][i] += probabilities[head] * value[i];
            require(std::abs(outputs[head][i] - expected_outputs[head][i]) < 3.0e-6F,
                    "grouped attention weighted accumulation matches independent references");
        }
    }
}

void test_persistent_kv_key_panels_match_repacked_reference() {
    constexpr std::size_t context = 192U;
    constexpr std::size_t kv_heads = 2U;
    constexpr std::size_t query_heads = 8U;
    constexpr std::size_t dimension = 256U;
    constexpr std::size_t stride = kv_heads * dimension;
    std::vector<float> queries(query_heads * dimension);
    std::vector<float> keys(context * stride, 0.0F);
    std::vector<float> values(context * stride, 0.0F);
    std::vector<float> cached_output(queries.size()), reference_output(queries.size());
    inference::Qwen35AttentionKeyPanelCache cache;

    const auto fill_position = [&](std::size_t position, std::size_t sequence) {
        for (std::size_t kvh = 0; kvh < kv_heads; ++kvh) {
            for (std::size_t d = 0; d < dimension; ++d) {
                const std::size_t offset = position * stride + kvh * dimension + d;
                keys[offset] = static_cast<float>(
                    static_cast<int>((position * 13U + kvh * 7U + d * 3U + sequence * 11U) % 127U)
                    - 63) * 0.0011F;
                values[offset] = static_cast<float>(
                    static_cast<int>((position * 5U + kvh * 17U + d * 11U + sequence * 19U) % 131U)
                    - 65) * 0.0013F;
            }
        }
    };
    const auto fill_query = [&](std::size_t position, std::size_t sequence) {
        for (std::size_t i = 0; i < queries.size(); ++i) {
            queries[i] = static_cast<float>(
                static_cast<int>((i * 17U + position * 7U + sequence * 5U) % 101U) - 50)
                * 0.0017F;
        }
    };
    const auto compare_position = [&](std::size_t position) {
        require(inference::qwen35_attention_decode_grouped_cached_avx2(
                    queries, keys, values, context, position, cache, cached_output),
                "persistent grouped attention cache must execute on the AVX2 test runner");
        require(inference::qwen35_attention_prefill_grouped_avx2(
                    queries, keys, values, context, position, 1U, reference_output),
                "full-prefix repack reference must execute on the AVX2 test runner");
        require(cache.valid && cache.max_context == context
                    && cache.end_position == position + 1U
                    && cache.blocks == (position + 64U) / 64U,
                "persistent K cache tracks the appended position and 64-token panel count");
        for (std::size_t i = 0; i < cached_output.size(); ++i) {
            require(std::abs(cached_output[i] - reference_output[i]) < 2.0e-5F,
                    "persistent K panels and direct V reads match full-prefix repacking");
        }
    };

    // Exercise every position through two 64-token panel boundaries, including
    // the exact boundary entries where a new packed panel must be allocated.
    for (std::size_t position = 0; position <= 130U; ++position) {
        fill_position(position, 0U);
        fill_query(position, 0U);
        compare_position(position);
    }

    // A new sequence must invalidate the old cache even when the context
    // length and token positions overlap with the previous sequence.
    cache.invalidate();
    for (std::size_t position = 0; position <= 65U; ++position) {
        fill_position(position, 1U);
    }
    fill_query(65U, 1U);
    compare_position(65U);
}

void test_persistent_kv_cache_long_prefix_and_incremental_append() {
    constexpr std::size_t context = 1038U;
    constexpr std::size_t kv_heads = 2U;
    constexpr std::size_t query_heads = 8U;
    constexpr std::size_t dimension = 256U;
    constexpr std::size_t stride = kv_heads * dimension;
    constexpr std::size_t prefix_position = 1035U;
    std::vector<float> queries(query_heads * dimension);
    std::vector<float> keys(context * stride), values(context * stride);
    std::vector<float> cached_output(queries.size()), reference_output(queries.size());
    inference::Qwen35AttentionKeyPanelCache cache;

    for (std::size_t i = 0; i < keys.size(); ++i) {
        keys[i] = static_cast<float>(
            static_cast<int>((i * 11U + 5U) % 71U) - 35) * 0.0013F;
        values[i] = static_cast<float>(
            static_cast<int>((i * 23U + 7U) % 83U) - 41) * 0.0011F;
    }
    for (std::size_t i = 0; i < queries.size(); ++i) {
        queries[i] = static_cast<float>(
            static_cast<int>((i * 17U + 3U) % 67U) - 33) * 0.0017F;
    }

    for (const std::size_t position : {prefix_position, prefix_position + 1U}) {
        require(inference::qwen35_attention_decode_grouped_cached_avx2(
                    queries, keys, values, context, position, cache, cached_output),
                "persistent grouped attention handles a 1,036-token prefix and next token");
        require(inference::qwen35_attention_prefill_grouped_avx2(
                    queries, keys, values, context, position, 1U, reference_output),
                "repacked reference handles the long-context decode position");
        for (std::size_t i = 0; i < cached_output.size(); ++i) {
            require(std::abs(cached_output[i] - reference_output[i]) < 2.0e-5F,
                    "long-context persistent KV output matches the reference");
        }
        require(cache.end_position == position + 1U,
                "long-context K cache advances exactly one token");
    }
}

void test_query_gate_projection_is_split_per_head(){
 std::vector<float> interleaved{
  1.0F,2.0F, 10.0F,20.0F,
  3.0F,4.0F, 30.0F,40.0F
 };
 std::vector<float> q(4),g(4);
 inference::qwen35_split_query_gate_f32(interleaved,2,2,q,g);
 require(q==std::vector<float>({1.0F,2.0F,3.0F,4.0F}),
         "Qwen3.5 queries are deinterleaved head by head");
 require(g==std::vector<float>({10.0F,20.0F,30.0F,40.0F}),
         "Qwen3.5 gates are deinterleaved head by head");
 bool rejected=false;
 try{inference::qwen35_split_query_gate_f32(interleaved,2,2,q,std::span<float>(g).first(3));}
 catch(const std::invalid_argument&){rejected=true;}
 require(rejected,"mismatched Q/G output dimensions are rejected");
}
void test_zero_weights_preserve_residual_and_cache_position(){
 auto model=make_weights();inference::Qwen35WeightStore weights(model);inference::Qwen35FullAttentionLayerState state(4);
 std::vector<float>x(1024),y(1024);for(std::size_t i=0;i<x.size();++i)x[i]=static_cast<float>(i%13)*.05F-.2F;
 inference::qwen35_full_attention_block_step_f32(weights,config(),3,x,state,y);
 for(std::size_t i=0;i<x.size();++i)require(std::abs(x[i]-y[i])<1e-5F,"zero attention/FFN weights preserve residual");
 require(state.position==1,"full-attention cache advances by one token");
 require(state.packed_key_cache.valid,"first decode token initializes persistent K panels");
 require(weights.cached_tensor_count()==9,"only the current attention block tensors are materialized");
 inference::qwen35_full_attention_block_step_f32(weights,config(),3,x,state,y);
 require(state.position==2,"second token extends the same sequence cache");
 const auto stale_tail = state.keys.size() - 1U;
 state.keys[stale_tail] = 123.0F;
 state.values[stale_tail] = -456.0F;
 state.reset();
 require(state.position==0&&!state.packed_key_cache.valid,"sequence reset invalidates persistent K panels");
 require(state.keys[stale_tail]==123.0F&&state.values[stale_tail]==-456.0F,
         "sequence reset retains unused KV capacity rather than zero-filling the full cache");
 inference::qwen35_full_attention_block_step_f32(weights,config(),3,x,state,y);
 require(state.position==1&&state.packed_key_cache.valid&&state.packed_key_cache.end_position==1U,
         "the new sequence rebuilds the packed K prefix from its first token");
 require(state.keys[stale_tail]==123.0F&&state.values[stale_tail]==-456.0F,
         "stale KV entries beyond the live prefix remain untouched");
 for(std::size_t i=0;i<x.size();++i)require(std::abs(x[i]-y[i])<1e-5F,
         "a reused context does not read stale KV entries from the previous sequence");
}
void test_cache_limit_and_layer_validation(){
 auto model=make_weights();inference::Qwen35WeightStore weights(model);inference::Qwen35FullAttentionLayerState state(1);
 std::vector<float>x(1024),y(1024);
 inference::qwen35_full_attention_block_step_f32(weights,config(),3,x,state,y);
 bool rejected=false;try{inference::qwen35_full_attention_block_step_f32(weights,config(),3,x,state,y);}catch(const std::length_error&){rejected=true;}
 require(rejected&&state.position==1,"cache limit rejects extra token without advancing position");
 auto c=config();c.recurrent_layers[3]=true;rejected=false;
 try{inference::qwen35_full_attention_block_step_f32(weights,c,3,x,state,y);}catch(const std::invalid_argument&){rejected=true;}
 require(rejected,"recurrent layer cannot enter full attention");
}
}
int main(){try{test_tiled_attention_single_token_decode_matches_scalar_reference();test_tiled_attention_matches_scalar_causal_reference();test_persistent_kv_key_panels_match_repacked_reference();test_persistent_kv_cache_long_prefix_and_incremental_append();test_attention_simd_primitives_accuracy_and_tails();test_attention_grouped_simd_primitives_accuracy_and_tails();test_query_gate_projection_is_split_per_head();test_zero_weights_preserve_residual_and_cache_position();test_cache_limit_and_layer_validation();std::cout<<"Qwen3.5 full attention block tests passed\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
