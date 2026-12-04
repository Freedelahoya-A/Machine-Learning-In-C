#define _POSIX_C_SOURCE 200809L
#include "csv.h"
#include "forest.h"
#include "mat.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static uint64_t split_rng(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static void eval_metrics(const Mat *y_true, const Mat *y_pred, double *rmse, double *r2) {
    double mean = 0.0;
    for (size_t i = 0; i < y_true->row; i++) mean += (double)y_true->data[i];
    mean /= (double)y_true->row;

    double ss_res = 0.0, ss_tot = 0.0;
    for (size_t i = 0; i < y_true->row; i++) {
        double err = (double)y_pred->data[i] - (double)y_true->data[i];
        double dev = (double)y_true->data[i] - mean;
        ss_res += err * err;
        ss_tot += dev * dev;
    }
    *rmse = sqrt(ss_res / (double)y_true->row);
    *r2   = (ss_tot > 1e-12) ? (1.0 - ss_res / ss_tot) : 1.0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <file.csv> [target_col=0] [n_trees=100] [max_depth=12]\n", argv[0]);
        return 1;
    }

    const char *path = argv[1];
    int    target_col = (argc >= 3) ? atoi(argv[2]) : 0;
    size_t n_trees    = (argc >= 4) ? strtoul(argv[3], NULL, 10) : 100;
    size_t max_depth  = (argc >= 5) ? strtoul(argv[4], NULL, 10) : 12;

    double t0 = now_ms();
    Dataset ds = csv_load(path, true, target_col);
    double t_load = now_ms() - t0;
    if (!ds.ok) return 1;

    // Shuffled 80/20 Train/Test split
    size_t *perm = malloc(ds.rows * sizeof(size_t));
    for (size_t i = 0; i < ds.rows; i++) perm[i] = i;
    uint64_t seed = 42;
    for (size_t i = ds.rows - 1; i > 0; i--) {
        size_t j = (size_t)(split_rng(&seed) % (i + 1));
        size_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }

    size_t n_train = (size_t)(ds.rows * 0.8);
    size_t n_test  = ds.rows - n_train;

    Mat X_train = mat_alloc(n_train, ds.features);
    Mat y_train = mat_alloc(n_train, 1);
    Mat X_test  = mat_alloc(n_test, ds.features);
    Mat y_test  = mat_alloc(n_test, 1);

    for (size_t i = 0; i < n_train; i++) {
        memcpy(&X_train.data[i * ds.features], &ds.X.data[perm[i] * ds.features], ds.features * sizeof(float));
        y_train.data[i] = ds.y.data[perm[i]];
    }
    for (size_t i = 0; i < n_test; i++) {
        size_t r = perm[n_train + i];
        memcpy(&X_test.data[i * ds.features], &ds.X.data[r * ds.features], ds.features * sizeof(float));
        y_test.data[i] = ds.y.data[r];
    }
    free(perm);

    printf("Loaded '%s': %zu rows x %zu features (train=%zu, test=%zu)\n",
           path, ds.rows, ds.features, n_train, n_test);

    RFConfig cfg = {
        .n_trees           = n_trees,
        .max_depth         = max_depth,
        .min_samples_split = 4,
        .min_samples_leaf  = 2,
        .max_features      = 0,  // Auto: max(1, features / 3)
        .seed              = 42
    };

    double t1 = now_ms();
    RandomForest rf = rf_fit(&X_train, &y_train, cfg);
    double t_train = now_ms() - t1;

    Mat pred_train = mat_alloc(n_train, 1);
    Mat pred_test  = mat_alloc(n_test, 1);

    rf_predict(&rf, &X_train, &pred_train);
    double t2 = now_ms();
    rf_predict(&rf, &X_test, &pred_test);
    double t_pred = now_ms() - t2;

    double train_rmse, train_r2, test_rmse, test_r2;
    eval_metrics(&y_train, &pred_train, &train_rmse, &train_r2);
    eval_metrics(&y_test, &pred_test, &test_rmse, &test_r2);

    size_t total_nodes = 0;
    for (size_t t = 0; t < rf.n_trees; t++) total_nodes += rf.trees[t].count;

    printf("\n=== C Random Forest (%zu trees, max_depth=%zu, %zu total nodes) ===\n",
           rf.n_trees, cfg.max_depth, total_nodes);
    printf("Train RMSE : %12.2f | R2: %.4f\n", train_rmse, train_r2);
    printf("OOB   RMSE : %12.2f | R2: %.4f\n", rf.oob_rmse, rf.oob_r2);
    printf("Test  RMSE : %12.2f | R2: %.4f\n", test_rmse, test_r2);

    printf("\n=== Timing ===\n");
    printf("CSV Load   : %8.2f ms\n", t_load);
    printf("RF Fit     : %8.2f ms\n", t_train);
    printf("Test Pred  : %8.3f ms (%.2f us/sample)\n", t_pred, (t_pred * 1000.0) / (double)n_test);

    rf_free(&rf);
    mat_free(&pred_train);
    mat_free(&pred_test);
    mat_free(&X_train);
    mat_free(&y_train);
    mat_free(&X_test);
    mat_free(&y_test);
    dataset_free(&ds);
    return 0;
}