#include "bnn.h"
#include "golden.h"
#include <stdio.h>
#include <iostream>

using namespace std;

// Modified verify_output to handle different sizes and return status
template <typename T, typename U>
int verify_output(string name, const T* golden, U* predicted, int size){
    // cout<<"-----------------------------------------------------------"<<endl;
    // cout<<"Verifying the sample: "<<name<<endl;
    int PASS = 1;
    for(int i=0;i<size;i++) {
        if (golden[i]!=predicted[i]) {
            PASS=0;
            cout<<"Wrong output: Expected: "<<golden[i]<<" Obtained: "<<predicted[i]<<endl;
            return 0; // Fail fast to avoid spam
        }
    }

    if(PASS==0) {
        cout<<"Sample: "<<name<<" FAILED"<<endl;
        return 0;
    } else {
        // cout<<"Sample: "<<name<<" PASSED"<<endl;
        return 1;
    }
}

int main ()
{
    int total_pass = 1;
    
    // Buffers for hardware outputs
    ITYPE l1_out[128];
    ITYPE l2_out[64];
    ITYPE l3_out[10];

    cout << "Starting BNN Testbench with " << NUM_SAMPLES << " samples..." << endl;

    for(int i=0; i<NUM_SAMPLES; i++) {
        // Run the hardware function
        bnn(inputs[i], l1_out, l2_out, l3_out);

        // Verify Layer 1
        if (!verify_output("Layer 1", layer1_golden[i], l1_out, 128)) {
            cout << "Sample " << i << " Failed at Layer 1" << endl;
            total_pass = 0;
        }
        // Verify Layer 2
        else if (!verify_output("Layer 2", layer2_golden[i], l2_out, 64)) {
            cout << "Sample " << i << " Failed at Layer 2" << endl;
            total_pass = 0;
        }
        // Verify Layer 3 (Final Output)
        else if (!verify_output("Layer 3", layer3_golden[i], l3_out, 10)) {
            cout << "Sample " << i << " Failed at Layer 3" << endl;
            total_pass = 0;
        } 
        else {
            cout << "Sample " << i << " PASSED" << endl;
        }
    }

    if(total_pass) {
        cout<<"-----------------------------------------------------------"<<endl;
        cout<<"ALL SAMPLES PASSED"<<endl;
        cout<<"-----------------------------------------------------------"<<endl;
    } else {
        cout<<"-----------------------------------------------------------"<<endl;
        cout<<"TEST FAILED"<<endl;
        cout<<"-----------------------------------------------------------"<<endl;
    }

    return 0;
}