#include <assert.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    size_t row, col;
    float *data;
} Mat;

#define MAT_AT(m, r, c) ((m).data[(r) * (m).col + (c)])

static Mat mat_alloc(size_t row, size_t col) {
    Mat m = {.row = row, .col = col, .data = calloc(row * col, sizeof(float))};
    assert(m.data != NULL);
    return m;
}

static void mat_fill(Mat m, float val) {
    for (size_t i = 0; i < m.row * m.col; i++) m.data[i] = val;
}

static void mat_mul(Mat dst, Mat a, Mat b) {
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

static void mat_transpose(Mat dst, Mat a) {
    assert(dst.row == a.col && dst.col == a.row);
    for (size_t i = 0; i < a.row; i++)
        for (size_t j = 0; j < a.col; j++)
            MAT_AT(dst, j, i) = MAT_AT(a, i, j);
}

static void mat_print(Mat m, const char *name) {
    printf("%s (%zux%zu):\n", name, m.row, m.col);
    for (size_t i = 0; i < m.row; i++) {
        for (size_t j = 0; j < m.col; j++) printf("%8.3f ", MAT_AT(m, i, j));
        printf("\n");
    }
}

typedef struct {
    Mat weights;
    float bias;
} LinearRegression;

static void linreg_fit(LinearRegression *m, Mat X, Mat y, float lr, size_t epochs) {
    size_t n = X.row, f = X.col;
    float scale = 2.0f / (float)n;

    Mat X_T    = mat_alloc(f, n);
    Mat y_pred = mat_alloc(n, 1);
    Mat err    = mat_alloc(n, 1);
    Mat grad_w = mat_alloc(f, 1);

    mat_transpose(X_T, X);

    for (size_t epoch = 0; epoch < epochs; epoch++) {
        mat_mul(y_pred, X, m->weights);

        float sum_err = 0.0f, mse = 0.0f;
        for (size_t i = 0; i < n; i++) {
            float e = (y_pred.data[i] + m->bias) - y.data[i];
            err.data[i] = e;
            sum_err += e;
            mse += e * e;
        }

        mat_mul(grad_w, X_T, err);
        for (size_t j = 0; j < f; j++) {
            m->weights.data[j] -= lr * (scale * grad_w.data[j]);
        }
        m->bias -= lr * (scale * sum_err);

        if (epoch % 1000 == 0 || epoch == epochs - 1) {
            printf("Epoch %4zu | MSE: %.6f\n", epoch, mse / (float)n);
        }
    }

    free(X_T.data);
    free(y_pred.data);
    free(err.data);
    free(grad_w.data);
}

static void linreg_predict(LinearRegression *m, Mat X, Mat out) {
    mat_mul(out, X, m->weights);
    for (size_t i = 0; i < out.row; i++) out.data[i] += m->bias;
}

int main(void) {
    printf("=== Simple Linear Regression (y = 2x + 5) ===\n");
    Mat X1 = {.row = 5, .col = 1, .data = (float[]){1, 2, 3, 4, 5}};
    Mat y1 = {.row = 5, .col = 1, .data = (float[]){7, 9, 11, 13, 15}};

    LinearRegression m1 = {.weights = mat_alloc(1, 1), .bias = 0.0f};
    linreg_fit(&m1, X1, y1, 0.01f, 3000);
    mat_print(m1.weights, "Weight (true: 2.0)");
    printf("Bias (true: 5.0): %.3f\n", m1.bias);

    Mat test1 = {.row = 1, .col = 1, .data = (float[]){10.0f}};
    Mat pred1 = mat_alloc(1, 1);
    linreg_predict(&m1, test1, pred1);
    printf("Predict x=10 -> %.3f (expected: 25.000)\n\n", pred1.data[0]);

    printf("=== Multiple Linear Regression (y = 3x1 - 2x2 + 1.5x3 + 4) ===\n");
    Mat X2 = {
        .row = 6, .col = 3,
        .data = (float[]){
            1, 0, 2,
            2, 1, 0,
            0, 3, 1,
            3, 2, 2,
            1, 4, 3,
            4, 1, 1
        }
    };
    Mat y2 = {.row = 6, .col = 1, .data = (float[]){10.0f, 8.0f, -0.5f, 12.0f, 3.5f, 15.5f}};

    LinearRegression m2 = {.weights = mat_alloc(3, 1), .bias = 0.0f};
    linreg_fit(&m2, X2, y2, 0.01f, 4000);
    mat_print(m2.weights, "Weights (true: [3.0, -2.0, 1.5])");
    printf("Bias (true: 4.0): %.3f\n", m2.bias);

    Mat test2 = {.row = 1, .col = 3, .data = (float[]){2.0f, 2.0f, 2.0f}};
    Mat pred2 = mat_alloc(1, 1);
    linreg_predict(&m2, test2, pred2);
    printf("Predict [2, 2, 2] -> %.3f (expected: 9.000)\n", pred2.data[0]);

    free(m1.weights.data);
    free(pred1.data);
    free(m2.weights.data);
    free(pred2.data);
    return 0;
}