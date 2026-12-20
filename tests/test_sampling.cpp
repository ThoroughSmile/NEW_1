#include "inference/cpu/sampling.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace {
void require(bool condition,const std::string&message){if(!condition)throw std::runtime_error(message);}
void test_greedy_and_tie_breaking(){
 std::mt19937_64 rng(1);const std::array<float,4> logits{1,5,5,-2};
 require(inference::sample_logits_f32(logits,{0,1,0},rng)==1,"greedy chooses highest logit and lowest token ID on ties");
}
void test_temperature_top_k_top_p(){
 std::mt19937_64 rng(42);const std::array<float,4> logits{10,9,0,-1};
 for(int i=0;i<100;++i)require(inference::sample_logits_f32(logits,{1,1,2},rng)<2,"top-k excludes lower ranked candidates");
 std::mt19937_64 rng2(42);
 for(int i=0;i<100;++i)require(inference::sample_logits_f32(logits,{1,.01F,0},rng2)==0,"top-p retains the leading candidate");
}
void test_invalid_values_are_rejected(){
 std::mt19937_64 rng(1);bool rejected=false;
 try{const std::array<float,2>x{1,std::numeric_limits<float>::quiet_NaN()};(void)inference::sample_logits_f32(x,{1,1,0},rng);}catch(const std::invalid_argument&){rejected=true;}
 require(rejected,"NaN rejected");
 rejected=false;try{const std::array<float,2>x{-INFINITY,-INFINITY};(void)inference::sample_logits_f32(x,{1,1,0},rng);}catch(const std::invalid_argument&){rejected=true;}
 require(rejected,"all masked logits rejected");
}
}
int main(){try{test_greedy_and_tie_breaking();test_temperature_top_k_top_p();test_invalid_values_are_rejected();std::cout<<"Sampling tests passed\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
