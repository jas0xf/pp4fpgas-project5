#include "bnn.h"
#include "golden.h"

int popcount(unsigned int n) {
	//#pragma HLS INLINE
    int c = 0;
    for (int i = 0; i < 32; i++) {
		#pragma HLS UNROLL
        if ((n >> i) & 1) c++;
    }
    return c;
}

void bnn(DTYPE IN[SIZE], ITYPE l1_out[128], ITYPE l2_out[64], ITYPE l3_out[10])
{
    #pragma HLS INTERFACE s_axilite port=return bundle=control
    #pragma HLS INTERFACE s_axilite port=IN bundle=control
    #pragma HLS INTERFACE s_axilite port=l1_out bundle=control
    #pragma HLS INTERFACE s_axilite port=l2_out bundle=control
    #pragma HLS INTERFACE s_axilite port=l3_out bundle=control
    // -------------------------------------------------------------------------
    // Layer 1
    // Input: 784 bits packed into 25 ints (SIZE=25).
    // Weights: 128 neurons.
    // -------------------------------------------------------------------------
    #pragma HLS ARRAY_PARTITION variable=w2 cyclic factor=4 dim=1
    #pragma HLS ARRAY_PARTITION variable=w3 cyclic factor=2 dim=1

    unsigned int l1_packed[4] = {0, 0, 0, 0}; // Output of L1 packed for L2 input (128 bits -> 4 ints)
    #pragma HLS ARRAY_PARTITION variable=l1_packed complete dim=1

    for (int i = 0; i < 128; i++) {
        int pop = 0;
        for (int j = 0; j < 25; j++) {
			//#pragma HLS PIPELINE II=1
            unsigned int input_val = IN[j];
            unsigned int weight_val = w1[i * 25 + j];
            unsigned int xnor_val = ~(input_val ^ weight_val);
            
            // Mask padding in the last chunk (index 24)
            // mask out the lower 16 bits (padding).
            if (j == 24) {
                xnor_val &= 0xFFFF0000;
            }
            
            pop += popcount(xnor_val);
        }
        
        // Activation Function: 2*pop - threshold
        // Threshold is number of valid input bits (784)
        int activation = (pop * 2) - 784;
        l1_out[i] = activation;
        
        // Pack output for next layer
        // Sign: >0 -> 0 (hw), <=0 -> 1 (hw)
        unsigned int bit = (activation > 0) ? 0 : 1;
        
        // Shift into the packed array (MSB first filling)
        int word_idx = i / 32;
        l1_packed[word_idx] = (l1_packed[word_idx] << 1) | bit;
    }
    
    // -------------------------------------------------------------------------
    // Layer 2
    // Input: 128 bits packed into 4 ints.
    // Weights: 64 neurons.
    // -------------------------------------------------------------------------
    
    unsigned int l2_packed[2] = {0, 0}; // Output of L2 packed for L3 input (64 bits -> 2 ints)
    #pragma HLS ARRAY_PARTITION variable=l2_packed complete dim=1

    for (int i = 0; i < 64; i++) {
		//#pragma HLS PIPELINE II=1
        int pop = 0;
        for (int j = 0; j < 4; j++) {
			#pragma HLS UNROLL
            unsigned int input_val = l1_packed[j];
            unsigned int weight_val = w2[i * 4 + j];
            unsigned int xnor_val = ~(input_val ^ weight_val);
            pop += popcount(xnor_val);
        }
        
        int activation = (pop * 2) - 128;
        l2_out[i] = activation;
        
        unsigned int bit = (activation > 0) ? 0 : 1;
        int word_idx = i / 32;
        l2_packed[word_idx] = (l2_packed[word_idx] << 1) | bit;
    }
    
    // -------------------------------------------------------------------------
    // Layer 3
    // Input: 64 bits packed into 2 ints.
    // Weights: 10 neurons.
    // -------------------------------------------------------------------------
    
    for (int i = 0; i < 10; i++) {
		//#pragma HLS PIPELINE II=1
        int pop = 0;
        for (int j = 0; j < 2; j++) {
			#pragma HLS UNROLL 
            unsigned int input_val = l2_packed[j];
            unsigned int weight_val = w3[i * 2 + j];
            unsigned int xnor_val = ~(input_val ^ weight_val);
            pop += popcount(xnor_val);
        }
        
        int activation = (pop * 2) - 64;
        l3_out[i] = activation;
    }
}