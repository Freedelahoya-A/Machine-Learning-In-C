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

Mat mat_zeros(size_t row, size_t col) {
    return (Mat){
        .row = row,
        .col = col,
        .data = calloc(row * col, sizeof(float))
    };
}

void matmul(Mat a,Mat b, Mat c){

}
int main(){
    Mat a = {.row = 2, .col = 2, .data = (float[.row * .col]){1,2,3,4}};
    Mat b = mat_zeros(2, 2);
    mat_print(a);
    mat_print(b);
    return 0;
}