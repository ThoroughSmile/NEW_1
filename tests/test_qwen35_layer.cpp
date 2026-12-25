#include "inference/cpu/qwen35_layer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool condition,const std::string& message){if(!condition)throw std::runtime_error(message);}
void put_f16(std::vector<std::byte>& storage,std::size_t offset,std::uint16_t bits){
    storage[offset]=static_cast<std::byte>(bits&0xffU);
    storage[offset+1]=static_cast<std::byte>((bits>>8U)&0xffU);
}
void add_f16_tensor(inference::GGUFLoadedModel& model,const std::string& name,
                    std::vector<std::uint64_t> dims,std::uint16_t fill_bits=0){
    std::uint64_t count=1;for(auto d:dims)count*=d;
    const auto offset=model.tensor_storage.size();
    const auto bytes=static_cast<std::size_t>(count*2U);
    model.tensor_storage.resize(offset+bytes,std::byte{0});
    if(fill_bits!=0)for(std::size_t i=0;i<count;++i)put_f16(model.tensor_storage,offset+i*2U,fill_bits);
    inference::GGUFTensorInfo t;t.name=name;t.dimensions=std::move(dims);t.ggml_type=1;
    t.element_count=count;t.offset=offset;t.absolute_file_offset=offset;t.byte_size=bytes;
    model.file.tensors.push_back(std::move(t));
}
inference::GGUFLoadedModel make_zero_block_weights(bool split_shared_projections = false,
                                                   std::uint16_t projection_fill = 0,
                                                   std::uint16_t convolution_fill = 0){
    inference::GGUFLoadedModel m;m.file.tensor_ranges_validated=true;
    add_f16_tensor(m,"blk.0.attn_norm.weight",{1024},0x3c00U);
    if (split_shared_projections) {
        add_f16_tensor(m,"blk.0.attn_qkv.weight",{1024,6144},projection_fill);
        add_f16_tensor(m,"blk.0.attn_gate.weight",{1024,2048},projection_fill);
    } else {
        add_f16_tensor(m,"blk.0.attn_qkv_gate.weight",{1024,8192},projection_fill);
    }
    add_f16_tensor(m,"blk.0.ssm_conv1d.weight",{4,6144},convolution_fill);
    add_f16_tensor(m,"blk.0.ssm_dt.bias",{16});
    add_f16_tensor(m,"blk.0.ssm_a",{16},0xbc00U);
    if (split_shared_projections) {
        add_f16_tensor(m,"blk.0.ssm_beta.weight",{1024,16},projection_fill);
        add_f16_tensor(m,"blk.0.ssm_alpha.weight",{1024,16},projection_fill);
    } else {
        add_f16_tensor(m,"blk.0.ssm_beta_alpha.weight",{1024,32},projection_fill);
    }
    add_f16_tensor(m,"blk.0.ssm_norm.weight",{128},0x3c00U);
    add_f16_tensor(m,"blk.0.ssm_out.weight",{2048,1024},projection_fill);
    add_f16_tensor(m,"blk.0.post_attention_norm.weight",{1024},0x3c00U);
    add_f16_tensor(m,"blk.0.ffn_gate.weight",{1024,3584},projection_fill);
    add_f16_tensor(m,"blk.0.ffn_up.weight",{1024,3584},projection_fill);
    add_f16_tensor(m,"blk.0.ffn_down.weight",{3584,1024},projection_fill);
    return m;
}
inference::Qwen35Config config(){
    inference::Qwen35Config c;c.embedding_length=1024;c.block_count=24;c.feed_forward_length=3584;
    c.ssm_convolution_kernel=4;c.ssm_inner_size=2048;c.ssm_state_size=128;
    c.ssm_time_step_rank=16;c.ssm_group_count=16;c.recurrent_layers.assign(24,true);
    return c;
}
void test_batched_recurrent_prefill_matches_token_steps_nonzero() {
    constexpr std::size_t batch = 4U;
    auto model = make_zero_block_weights(false, 0x1400U, 0x1c00U);
    inference::Qwen35WeightStore weights(model);
    const auto c = config();
    inference::Qwen35RecurrentLayerState batched_state;
    inference::Qwen35RecurrentLayerState sequential_state;
    std::vector<float> hidden(1024U * batch), actual(1024U * batch), expected(1024U * batch);
    for (std::size_t feature = 0; feature < 1024U; ++feature) {
        for (std::size_t token = 0; token < batch; ++token) {
            hidden[feature * batch + token] =
                static_cast<float>(static_cast<int>((feature * 13U + token * 7U) % 71U) - 35) * 0.003F;
        }
    }
    inference::qwen35_recurrent_block_prefill_f32(
        weights, c, 0, hidden, batch, batched_state, actual);
    std::vector<float> token_hidden(1024U), token_output(1024U);
    for (std::size_t token = 0; token < batch; ++token) {
        for (std::size_t feature = 0; feature < 1024U; ++feature)
            token_hidden[feature] = hidden[feature * batch + token];
        inference::qwen35_recurrent_block_step_f32(
            weights, c, 0, token_hidden, sequential_state, token_output);
        for (std::size_t feature = 0; feature < 1024U; ++feature)
            expected[feature * batch + token] = token_output[feature];
    }
    for (std::size_t i = 0; i < actual.size(); ++i)
        require(std::abs(actual[i] - expected[i]) < 3.0e-3F,
                "optimized batched recurrent output matches sequential token steps");
    for (std::size_t i = 0; i < batched_state.delta.values.size(); ++i)
        require(std::abs(batched_state.delta.values[i] - sequential_state.delta.values[i]) < 3.0e-4F,
                "optimized batched recurrent state matches sequential token steps");
    for (std::size_t i = 0; i < batched_state.convolution.values.size(); ++i)
        require(std::abs(batched_state.convolution.values[i] - sequential_state.convolution.values[i]) < 2.0e-5F,
                "optimized batched convolution history matches sequential token steps");
}

void test_zero_weights_preserve_residual_and_advance_state(){
    auto model=make_zero_block_weights();inference::Qwen35WeightStore weights(model);
    inference::Qwen35RecurrentLayerState state;std::vector<float> input(1024),output(1024);
    for(std::size_t i=0;i<input.size();++i)input[i]=static_cast<float>(i%11)*0.1F-0.4F;
    inference::qwen35_recurrent_block_step_f32(weights,config(),0,input,state,output);
    for(std::size_t i=0;i<input.size();++i)require(std::abs(output[i]-input[i])<1e-5F,"zero recurrent/FFN weights preserve the residual");
    require(weights.cached_tensor_count()==12,"recurrent block materializes only its twelve required tensors");
    require(weights.decoded_bytes()>0,"lazy weight cache tracks decoded data");
    require(std::all_of(state.delta.values.begin(),state.delta.values.end(),[](float v){return v==0.0F;}),"zero recurrent inputs keep the delta state zero");
}
void test_split_shared_projections_use_joined_linear_path(){
    auto model=make_zero_block_weights(true);
    inference::Qwen35WeightStore weights(model);
    inference::Qwen35RecurrentLayerState state;
    std::vector<float> input(1024),output(1024);
    for(std::size_t i=0;i<input.size();++i)input[i]=static_cast<float>(i%13)*0.07F-0.3F;

    inference::qwen35_recurrent_block_step_f32(weights,config(),0,input,state,output);

    for(std::size_t i=0;i<input.size();++i)
        require(std::abs(output[i]-input[i])<1e-5F,
                "split QKV/gate and beta/alpha projections preserve zero-weight residual output");
    require(weights.cached_tensor_count()==14,
            "split recurrent projections load both members of each shared-input pair");
    require(std::all_of(state.delta.values.begin(),state.delta.values.end(),
                        [](float v){return v==0.0F;}),
            "split zero recurrent inputs keep the delta state zero");
}
void test_gguf_ssm_a_is_not_exponentiated_twice(){
    const float gate=inference::qwen35_ssm_decay_gate_f32(0.0F,0.0F,-0.25F);
    const float expected=-0.25F*std::log(2.0F);
    require(std::abs(gate-expected)<1e-6F,
            "GGUF ssm_a is already -exp(A_log) and must multiply softplus directly");
    const float double_transformed=-std::exp(-0.25F)*std::log(2.0F);
    require(std::abs(gate-double_transformed)>0.1F,
            "the GGUF decay factor must not be exponentiated a second time");

    bool rejected=false;
    try{(void)inference::qwen35_ssm_decay_gate_f32(0.0F,0.0F,0.25F);}
    catch(const std::invalid_argument&){rejected=true;}
    require(rejected,"non-negative GGUF ssm_a values are rejected");
}
void test_rejects_non_recurrent_layer_and_bad_hidden_shape(){
    auto model=make_zero_block_weights();inference::Qwen35WeightStore weights(model);
    auto c=config();c.recurrent_layers[0]=false;inference::Qwen35RecurrentLayerState state;
    std::vector<float> x(1024),y(1024);bool rejected=false;
    try{inference::qwen35_recurrent_block_step_f32(weights,c,0,x,state,y);}catch(const std::invalid_argument&){rejected=true;}
    require(rejected,"full attention layer cannot enter recurrent block");
    c=config();rejected=false;std::vector<float> short_x(8);
    try{inference::qwen35_recurrent_block_step_f32(weights,c,0,short_x,state,y);}catch(const std::invalid_argument&){rejected=true;}
    require(rejected,"wrong hidden size rejected");
}
}
int main(){try{test_batched_recurrent_prefill_matches_token_steps_nonzero();test_zero_weights_preserve_residual_and_advance_state();test_split_shared_projections_use_joined_linear_path();test_gguf_ssm_a_is_not_exponentiated_twice();test_rejects_non_recurrent_layer_and_bad_hidden_shape();std::cout<<"Qwen3.5 recurrent block tests passed\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
