#include "inference/cpu/sampling.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
void require(bool condition,const std::string&message){if(!condition)throw std::runtime_error(message);}
void test_greedy_and_tie_breaking(){
 std::mt19937_64 rng(1);const std::array<float,4> logits{1,5,5,-2};
 require(inference::sample_logits_f32(logits,{0,1,0},rng)==1,"greedy chooses highest logit and lowest token ID on ties");
}
void test_temperature_top_k_top_p(){
 std::mt19937_64 rng(42);const std::array<float,4> logits{10,9,0,-1};
 for(int i=0;i<100;++i)require(inference::sample_logits_f32(logits,{1,1,2},rng)<2,"top-k excludes lower ranked candidates");
 const std::array<float,4> tied_logits{5,5,5,4};
 std::mt19937_64 tie_rng(2026);
 for(int i=0;i<100;++i)require(inference::sample_logits_f32(tied_logits,{1,1,2},tie_rng)<2,"top-k ties retain lower token IDs consistently");
 std::mt19937_64 rng2(42);
 for(int i=0;i<100;++i)require(inference::sample_logits_f32(logits,{1,.01F,0},rng2)==0,"top-p retains the leading candidate");
}
void test_large_vocabulary_top_k_matches_reference(){
 constexpr std::size_t vocabulary=250000;
 constexpr std::size_t top_k=40;
 std::vector<float> logits(vocabulary);
 std::vector<std::pair<float,std::uint32_t>> ranked;
 ranked.reserve(vocabulary);
 for(std::size_t i=0;i<vocabulary;++i){
  logits[i]=static_cast<float>((i*104729U)%65537U)/65537.0F-0.5F;
  ranked.emplace_back(logits[i],static_cast<std::uint32_t>(i));
 }
 const auto descending=[](const auto&left,const auto&right){
  if(left.first!=right.first)return left.first>right.first;
  return left.second<right.second;
 };
 std::sort(ranked.begin(),ranked.end(),descending);
 ranked.resize(top_k);
 std::mt19937_64 rng(20261220);
 for(int sample=0;sample<20;++sample){
  const auto token=inference::sample_logits_f32(logits,{0.7F,1.0F,top_k},rng);
  const auto found=std::find_if(ranked.begin(),ranked.end(),[token](const auto&item){return item.second==token;});
  require(found!=ranked.end(),"large-vocabulary top-k never samples outside the exact highest-ranked prefix");
 }
}
void test_invalid_values_are_rejected(){
 std::mt19937_64 rng(1);bool rejected=false;
 try{const std::array<float,2>x{1,std::numeric_limits<float>::quiet_NaN()};(void)inference::sample_logits_f32(x,{1,1,0},rng);}catch(const std::invalid_argument&){rejected=true;}
 require(rejected,"NaN rejected");
 rejected=false;try{const std::array<float,2>x{-INFINITY,-INFINITY};(void)inference::sample_logits_f32(x,{1,1,0},rng);}catch(const std::invalid_argument&){rejected=true;}
 require(rejected,"all masked logits rejected");
}
}
int main(){try{test_greedy_and_tie_breaking();test_temperature_top_k_top_p();test_large_vocabulary_top_k_matches_reference();test_invalid_values_are_rejected();std::cout<<"Sampling tests passed\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
