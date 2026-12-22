#include "inference/cpu/qwen35_attention.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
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

    std::vector<float> key2(count);
    double expected_dot2 = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        key2[i] = static_cast<float>(static_cast<int>((i * 31U) % 89U) - 44) / 79.0F;
        expected_dot2 += static_cast<double>(query[i]) * key2[i];
    }
    float paired_dot0 = 0.0F;
    float paired_dot1 = 0.0F;
    inference::qwen35_attention_dot_pair_f32(
        query, key, key2, paired_dot0, paired_dot1);
    require(std::abs(paired_dot0 - actual_dot) < 1.0e-6F
                && std::abs(paired_dot1 - static_cast<float>(expected_dot2)) < 2.0e-5F,
            "paired attention dot reuses query data and matches both independent references");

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

    rejected = false;
    try {
        inference::qwen35_attention_dot_pair_f32(
            query, std::span<const float>(key).first(10), key2,
            paired_dot0, paired_dot1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "paired attention dot rejects mismatched spans");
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
 require(weights.cached_tensor_count()==9,"only the current attention block tensors are materialized");
 inference::qwen35_full_attention_block_step_f32(weights,config(),3,x,state,y);
 require(state.position==2,"second token extends the same sequence cache");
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
int main(){try{test_attention_simd_primitives_accuracy_and_tails();test_query_gate_projection_is_split_per_head();test_zero_weights_preserve_residual_and_cache_position();test_cache_limit_and_layer_validation();std::cout<<"Qwen3.5 full attention block tests passed\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
