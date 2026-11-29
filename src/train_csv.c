#define _POSIX_C_SOURCE 200809L
#include "csv.h"
#include "mat.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    Mat weights;
    float bias;
} LinearRegression;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void linreg_fit(LinearRegression *m, Mat X, Mat y, float lr, size_t epochs) {
    size_t n = X.row, f = X.col;
    double scale = 2.0 / (double)n;

    double y_mean = 0.0;
    for (size_t i = 0; i < n; i++) y_mean += y.data[i];
    y_mean /= (double)n;

    double ss_tot = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = y.data[i] - y_mean;
        ss_tot += d * d;
    }

    double *grad_w = calloc(f, sizeof(double));

    for (size_t epoch = 0; epoch < epochs; epoch++) {
        memset(grad_w, 0, f * sizeof(double));
        double sum_err = 0.0;
        double ss_res  = 0.0;

        #pragma omp parallel
        {
            double *local_gw = calloc(f, sizeof(double));
            double local_err = 0.0;
            double local_ss  = 0.0;

            #pragma omp for schedule(static)
            for (size_t i = 0; i < n; i++) {
                const float *row = &X.data[i * f];
                double pred = m->bias;
                for (size_t j = 0; j < f; j++) {
                    pred += (double)row[j] * (double)m->weights.data[j];
                }
                double e = pred - (double)y.data[i];
                local_err += e;
                local_ss  += e * e;
                for (size_t j = 0; j < f; j++) {
                    local_gw[j] += (double)row[j] * e;
                }
            }

            #pragma omp critical
            {
                sum_err += local_err;
                ss_res  += local_ss;
                for (size_t j = 0; j < f; j++) {
                    grad_w[j] += local_gw[j];
                }
            }
            free(local_gw);
        }

        for (size_t j = 0; j < f; j++) {
            m->weights.data[j] -= (float)((double)lr * scale * grad_w[j]);
        }
        m->bias -= (float)((double)lr * scale * sum_err);

        if (epoch % 500 == 0 || epoch == epochs - 1) {
            double mse  = ss_res / (double)n;
            double rmse = sqrt(mse);
            double r2   = (ss_tot > 1e-12) ? (1.0 - ss_res / ss_tot) : 1.0;
            printf("Epoch %5zu | RMSE: %12.2f | R2: %.6f\n", epoch, rmse, r2);
        }
    }

    free(grad_w);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <file.csv> [target_col=0] [lr=0.05] [epochs=3000]\n", argv[0]);
        return 1;
    }

    const char *path = argv[1];
    int target_col = (argc >= 3) ? atoi(argv[2]) : 0;
    float lr       = (argc >= 4) ? strtof(argv[3], NULL) : 0.05f;
    size_t epochs  = (argc >= 5) ? strtoul(argv[4], NULL, 10) : 3000;

    double t0 = now_ms();
    Dataset ds = csv_load(path, true, target_col);
    double t_load = now_ms() - t0;
    if (!ds.ok) return 1;

    printf("Loaded '%s': %zu rows x %zu encoded features (target col %d)\n\n",
           path, ds.rows, ds.features, target_col);

    double t1 = now_ms();
    Scaler scaler = scaler_fit_transform(ds.X);
    double t_scale = now_ms() - t1;

    LinearRegression model = {
        .weights = mat_alloc(ds.features, 1),
        .bias = 0.0f
    };

    double t2 = now_ms();
    linreg_fit(&model, ds.X, ds.y, lr, epochs);
    double t_train = now_ms() - t2;

    double orig_bias = model.bias;
    printf("\n=== Learned Weights (Original Scale) ===\n");
    for (size_t j = 0; j < ds.features; j++) {
        double w_orig = (double)model.weights.data[j] / (double)scaler.std[j];
        orig_bias -= w_orig * (double)scaler.mean[j];
        printf("  %-30s : %12.2f\n", ds.feature_names[j], w_orig);
    }
    printf("  %-30s : %12.2f\n", "bias (intercept)", orig_bias);

    printf("\n=== C Benchmark ===\n");
    printf("CSV Load : %8.2f ms\n", t_load);
    printf("Scaling  : %8.2f ms\n", t_scale);
    printf("Training : %8.2f ms (%.4f ms/epoch)\n", t_train, t_train / (double)epochs);
    printf("Total    : %8.2f ms\n", t_load + t_scale + t_train);

    mat_free(&model.weights);
    scaler_free(&scaler);
    dataset_free(&ds);
    return 0;
}