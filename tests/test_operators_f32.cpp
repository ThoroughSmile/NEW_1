#include "inference/cpu/operators_f32.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
namespace {
void require(bool c,const std::string&m){if(!c)throw std::runtime_error(m);}
void near(float a,float e,float t,const std::string&m){if(std::abs(a-e)>t)throw std::runtime_error(m);}
void test_norm(){std::array<float,2>x{3,4},w{2,.5F},y{};inference::rms_norm_f32(x,w,.5F,y);const float s=1/std::sqrt(13.F);near(y[0],6*s,1e-6F,"RMSNorm first");near(y[1],2*s,1e-6F,"RMSNorm second");std::array<float,2>g{0,2};inference::rms_norm_gated_f32(x,w,g,.5F,y);near(y[0],0,1e-7F,"gated zero");near(y[1],2*s*(2/(1+std::exp(-2.F))),1e-6F,"gated RMSNorm");}
void test_l2(){std::array<float,3>x{3,4,0},y{};inference::l2_normalize_f32(x,1e-12F,y);near(y[0],.6F,1e-6F,"L2 first");near(y[1],.8F,1e-6F,"L2 second");}
void test_activations(){std::array<float,3>x{-2,0,2},y{};inference::silu_f32(x,y);near(y[0],-2/(1+std::exp(2.F)),1e-6F,"SiLU");inference::sigmoid_f32(x,y);near(y[2],1/(1+std::exp(-2.F)),1e-6F,"sigmoid");inference::softplus_f32(x,y);near(y[2],2+std::log1p(std::exp(-2.F)),1e-6F,"softplus");std::array<float,3>u{1,2,3};inference::swiglu_f32(x,u,y);near(y[2],2/(1+std::exp(-2.F))*3,1e-6F,"SwiGLU");}
void test_softmax(){std::array<float,3>x{1000,1001,999},y{};inference::softmax_f32(x,y);float d=1+std::exp(-1.F)+std::exp(-2.F);near(y[0],std::exp(-1.F)/d,1e-6F,"softmax 0");near(y[1],1/d,1e-6F,"softmax 1");std::array<float,3>masked{-INFINITY,-INFINITY,-INFINITY};inference::softmax_f32(masked,y);require(y==std::array<float,3>{0,0,0},"all masked row");}
void test_invalid(){bool fail=false;try{std::array<float,2>x{1,2};std::array<float,1>w{1};std::array<float,2>y{};inference::rms_norm_f32(x,w,1e-6F,y);}catch(const std::invalid_argument&){fail=true;}require(fail,"shape mismatch");}
}
int main(){try{test_norm();test_l2();test_activations();test_softmax();test_invalid();std::cout<<"CPU operators passed\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
