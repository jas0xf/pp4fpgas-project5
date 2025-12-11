#ifndef __BNN_HEADER_
#define __BNN_HEADER_
#include <iostream>

using namespace std;

#include "ap_int.h"
#define DEBUG 1 


//Yoy can change SIZE and function prototype if needed.
typedef  const unsigned int DTYPE; // used as an input type
typedef  ap_int<11> ITYPE;                // used as an output type

const int SIZE = 25;
//void bnn(DTYPE IN[SIZE], ITYPE ys[10]);
void bnn(DTYPE IN[SIZE], ITYPE l1_out[128], ITYPE l2_out[64], ITYPE l3_out[10]);



#endif
