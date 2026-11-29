#include "mat.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

Mat mat_alloc(size_t row, size_t col) {
    Mat m = {
        .row = row,
        .col = col,
        .data = calloc(row * col, sizeof(float))
    };
    assert(m.data != NULL);
    return m;
}

void mat_free(Mat *m) {
    free(m->data);
    m->data = NULL;
    m->row = 0;
    m->col = 0;
}

void mat_fill(Mat m, float val) {
    for (size_t i = 0; i < m.row * m.col; i++) {
        m.data[i] = val;
    }
}

void mat_mul(Mat dst, Mat a, Mat b) {
    assert(a.col == b.row && dst.row == a.row && dst.col == b.col);
    mat_fill(dst, 0.0f);
    for (size_t i = 0; i < a.row; i++) {
        for (size_t k = 0; k < a.col; k++) {
            float a_ik = MAT_AT(a, i, k);
            for (size_t j = 0; j < b.col; j++) {
                MAT_AT(dst, i, j) += a_ik * MAT_AT(b, k, j);
            }
        }
    }
}

void mat_transpose(Mat dst, Mat a) {
    assert(dst.row == a.col && dst.col == a.row);
    for (size_t i = 0; i < a.row; i++) {
        for (size_t j = 0; j < a.col; j++) {
            MAT_AT(dst, j, i) = MAT_AT(a, i, j);
        }
    }
}

void mat_print(Mat m, const char *name) {
    printf("%s (%zux%zu):\n", name, m.row, m.col);
    for (size_t i = 0; i < m.row; i++) {
        for (size_t j = 0; j < m.col; j++) {
            printf("%10.3f ", MAT_AT(m, i, j));
        }
        printf("\n");
    }
}

Scaler scaler_fit_transform(Mat X) {
    Scaler s = {
        .cols = X.col,
        .mean = calloc(X.col, sizeof(float)),
        .std  = calloc(X.col, sizeof(float))
    };
    assert(s.mean && s.std);

    for (size_t j = 0; j < X.col; j++) {
        double sum = 0.0;
        for (size_t i = 0; i < X.row; i++) {
            sum += MAT_AT(X, i, j);
        }
        float mean = (float)(sum / (double)X.row);
        s.mean[j] = mean;

        double var = 0.0;
        for (size_t i = 0; i < X.row; i++) {
            double diff = MAT_AT(X, i, j) - mean;
            var += diff * diff;
        }
        float std = sqrtf((float)(var / (double)X.row));
        if (std < 1e-8f) std = 1.0f; // Avoid divide-by-zero on constant columns
        s.std[j] = std;

        for (size_t i = 0; i < X.row; i++) {
            MAT_AT(X, i, j) = (MAT_AT(X, i, j) - mean) / std;
        }
    }
    return s;
}

void scaler_free(Scaler *s) {
    free(s->mean);
    free(s->std);
    s->mean = NULL;
    s->std = NULL;
    s->cols = 0;
}