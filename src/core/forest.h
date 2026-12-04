#ifndef FOREST_H
#define FOREST_H

#include "mat.h"
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int32_t feature;    // Feature column index (-1 if leaf)
    float   threshold;  // Go left if x[feature] <= threshold
    float   value;      // Leaf prediction (mean y)
    int32_t left;       // Left child index in node pool
    int32_t right;      // Right child index in node pool
} TreeNode;

typedef struct {
    TreeNode *nodes;
    size_t    count;
    size_t    capacity;
} DecisionTree;

typedef struct {
    size_t   n_trees;           // Number of trees in the forest (e.g., 100)
    size_t   max_depth;         // Max tree depth (e.g., 12)
    size_t   min_samples_split; // Minimum rows required to split a node (e.g., 4)
    size_t   min_samples_leaf;  // Minimum rows required in each child leaf (e.g., 2)
    size_t   max_features;      // Features sampled per split (0 = auto: max(1, F/3))
    uint64_t seed;              // Base RNG seed for reproducibility
} RFConfig;

typedef struct {
    DecisionTree *trees;
    size_t        n_trees;
    size_t        n_features;
    double        oob_r2;       // Out-of-Bag R2 computed automatically during fit
    double        oob_rmse;     // Out-of-Bag RMSE
} RandomForest;

RandomForest rf_fit(const Mat *X, const Mat *y, RFConfig cfg);
float        rf_predict_one(const RandomForest *rf, const float *row);
void         rf_predict(const RandomForest *rf, const Mat *X, Mat *out);
void         rf_free(RandomForest *rf);

#endif