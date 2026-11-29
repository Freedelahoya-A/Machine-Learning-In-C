#ifndef MAT_H
#define MAT_H

#include <stddef.h>

typedef struct {
    size_t row;
    size_t col;
    float *data;
} Mat;

typedef struct {
    size_t cols;
    float *mean;
    float *std;
} Scaler;

#define MAT_AT(m, r, c) ((m).data[(r) * (m).col + (c)])

Mat    mat_alloc(size_t row, size_t col);
void   mat_free(Mat *m);
void   mat_fill(Mat m, float val);
void   mat_mul(Mat dst, Mat a, Mat b);
void   mat_transpose(Mat dst, Mat a);
void   mat_print(Mat m, const char *name);

// Standardize each feature column in-place: x = (x - mean) / std
Scaler scaler_fit_transform(Mat X);
void   scaler_free(Scaler *s);

#endif