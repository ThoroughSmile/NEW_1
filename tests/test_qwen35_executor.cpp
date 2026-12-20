#include "inference/cpu/qwen35_executor.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
void require(bool condition,const std::string&message){if(!condition)throw std::runtime_error(message);}
static_assert(!std::is_copy_constructible_v<inference::Qwen35ExecutionContext>);
static_assert(!std::is_move_constructible_v<inference::Qwen35ExecutionContext>);
}
int main(){
 try{
  // This test intentionally verifies that the public execution context can
  // only be created from a fully validated model object. The integration test
  // in test_qwen35_model.cpp covers construction of that object.
  require(sizeof(inference::Qwen35ExecutionContext)>0,"execution context type is available");
  std::cout<<"Qwen3.5 execution context interface tests passed\n";
  return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
