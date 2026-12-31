#include "llama.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
namespace {
using Clock=std::chrono::steady_clock;
bool number(std::string_view s,std::size_t& n){std::uint64_t v=0;auto[p,e]=std::from_chars(s.data(),s.data()+s.size(),v);if(e!=std::errc{}||p!=s.data()+s.size()||!v||v>std::numeric_limits<std::size_t>::max())return false;n=v;return true;}
std::vector<llama_token> ids_from_file(const char* path){std::ifstream f(path);if(!f)throw std::runtime_error("Cannot open token-ID file.");std::ostringstream b;b<<f.rdbuf();auto s=b.str();for(char&c:s)if(c==','||c==';')c=' ';std::istringstream in(s);std::vector<llama_token> v;std::string x;while(in>>x){std::int64_t n=0;auto[p,e]=std::from_chars(x.data(),x.data()+x.size(),n);if(e!=std::errc{}||p!=x.data()+x.size()||n<0||n>std::numeric_limits<llama_token>::max())throw std::runtime_error("Invalid token ID.");v.push_back(static_cast<llama_token>(n));}if(v.empty())throw std::runtime_error("Token-ID file is empty.");return v;}
double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
void clear(llama_context*c){llama_memory_clear(llama_get_memory(c),true);}
void eval_prompt(llama_context*c,llama_batch_ext*b,const std::vector<llama_token>&v){llama_batch_ext_clear(b);for(std::size_t i=0;i<v.size();++i){auto k=llama_batch_ext_add_token(b,0,v[i]);if(k<0)throw std::runtime_error("Prompt token rejected.");llama_pos p=static_cast<llama_pos>(i);if(!llama_batch_ext_set_pos(b,k,&p)||!llama_batch_ext_set_output_logits(b,k,i+1==v.size()))throw std::runtime_error("Prompt batch setup failed.");}if(llama_process(c,LLAMA_PROCESS_TYPE_DECODE,b)!=0)throw std::runtime_error("Prompt evaluation failed.");llama_synchronize(c);}
double prefill(llama_context*c,llama_batch_ext*b,const std::vector<llama_token>&v){clear(c);auto t=Clock::now();eval_prompt(c,b,v);return ms(t,Clock::now());}
double decode(llama_context*c,llama_batch_ext*b,const std::vector<llama_token>&v,std::size_t n){clear(c);eval_prompt(c,b,v);auto t=Clock::now();for(std::size_t i=0;i<n;++i){llama_batch_ext_clear(b);auto k=llama_batch_ext_add_token(b,0,v[i%v.size()]);if(k<0)throw std::runtime_error("Decode token rejected.");llama_pos p=static_cast<llama_pos>(v.size()+i);if(!llama_batch_ext_set_pos(b,k,&p)||!llama_batch_ext_set_output_logits(b,k,true))throw std::runtime_error("Decode batch setup failed.");if(llama_process(c,LLAMA_PROCESS_TYPE_DECODE,b)!=0)throw std::runtime_error("Decode evaluation failed.");llama_synchronize(c);}return ms(t,Clock::now());}
}
int main(int argc,char**argv){if(argc!=6){std::cerr<<"Usage: inference-matched-bench model.gguf ids.txt threads steps reps\n";return 2;}std::size_t nt=0,steps=0,reps=0;if(!number(argv[3],nt)||nt>64||!number(argv[4],steps)||steps>4096||!number(argv[5],reps)||reps<3||reps>20){std::cerr<<"Bad benchmark parameters.\n";return 2;}
llama_model*m=nullptr;llama_context*c=nullptr;llama_batch_ext*b=nullptr;bool init=false;
try{auto v=ids_from_file(argv[2]);if(v.size()+steps>4096)throw std::runtime_error("Prompt plus decode exceeds context.");llama_backend_init();init=true;auto mp=llama_model_default_params();mp.n_gpu_layers=0;m=llama_model_load_from_file(argv[1],mp);if(!m)throw std::runtime_error("Model load failed.");auto vocab=llama_model_get_vocab(m);for(auto x:v)if(x>=llama_vocab_n_tokens(vocab))throw std::runtime_error("Token ID outside vocabulary.");auto cp=llama_context_default_params();cp.n_ctx=4096;cp.n_batch=2048;cp.n_ubatch=512;cp.n_threads=static_cast<int32_t>(nt);cp.n_threads_batch=static_cast<int32_t>(nt);c=llama_init_from_model(m,cp);if(!c)throw std::runtime_error("Context creation failed.");b=llama_batch_ext_init(c);if(!b)throw std::runtime_error("Batch allocation failed.");(void)prefill(c,b,v);(void)decode(c,b,v,steps);std::vector<double>ps,ds;for(std::size_t i=0;i<reps;++i){ps.push_back(prefill(c,b,v));ds.push_back(decode(c,b,v,steps));}auto pb=std::minmax_element(ps.begin(),ps.end()),db=std::minmax_element(ds.begin(),ds.end());double pm=median(ps),dm=median(ds);std::cout<<std::fixed<<std::setprecision(3)<<"LLAMA_CPP_MATCHED_PROMPT_TOKENS="<<v.size()<<'\n'<<"LLAMA_CPP_MATCHED_FORWARD_STEPS="<<steps<<'\n'<<"LLAMA_CPP_MATCHED_REPETITIONS="<<reps<<'\n'<<"LLAMA_CPP_MATCHED_PREFILL_MS="<<pm<<'\n'<<"LLAMA_CPP_MATCHED_PREFILL_MIN_MS="<<*pb.first<<'\n'<<"LLAMA_CPP_MATCHED_PREFILL_MAX_MS="<<*pb.second<<'\n'<<"LLAMA_CPP_MATCHED_PREFILL_TOKENS_PER_SECOND="<<v.size()*1000.0/pm<<'\n'<<"LLAMA_CPP_MATCHED_DECODE_MS="<<dm<<'\n'<<"LLAMA_CPP_MATCHED_DECODE_MIN_MS="<<*db.first<<'\n'<<"LLAMA_CPP_MATCHED_DECODE_MAX_MS="<<*db.second<<'\n'<<"LLAMA_CPP_MATCHED_DECODE_TOKENS_PER_SECOND="<<steps*1000.0/dm<<'\n'<<"LLAMA_CPP_CPU_THREADS="<<nt<<'\n';
auto print_samples=[](const char*key,const std::vector<double>&values){std::cout<<key<<'=';for(std::size_t i=0;i<values.size();++i){if(i)std::cout<<',';std::cout<<values[i];}std::cout<<'\n';};
print_samples("LLAMA_CPP_MATCHED_PREFILL_MS_SAMPLES",ps);
print_samples("LLAMA_CPP_MATCHED_DECODE_MS_SAMPLES",ds);
}catch(const std::exception&e){std::cerr<<"Matched benchmark failed: "<<e.what()<<'\n';if(b)llama_batch_ext_free(b);if(c)llama_free(c);if(m)llama_model_free(m);if(init)llama_backend_free();return 1;}llama_batch_ext_free(b);llama_free(c);llama_model_free(m);llama_backend_free();return 0;}
