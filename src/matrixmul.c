#include <stddef.h>
#include <stdio.h>
typedef struct{
    size_t row,col;
    float *data;
} Mat;
void mat_print(Mat m){
    for(int i=0;i<m.row;i++){
        for(int j=0;j<m.col;j++){
            printf("%.2f ",m.data[i*m.col+j]);
        }
        printf("\n");
    }
}

Mat matmul(Mat a,Mat b){

}
int main(){
    Mat a = {.row = 2, .col = 2, .data = (float[]){1,2,3,4}};
    Mat b = {.row = 2, .col = 2, .data = (float[]){0}};
    mat_print(a);
    mat_print(b);
    return 0;
}