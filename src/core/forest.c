#include "forest.h"
#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    float x;
    float y;
} SamplePair;

static inline uint64_t rng_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static int cmp_pair(const void *a, const void *b) {
    float xa = ((const SamplePair *)a)->x;
    float xb = ((const SamplePair *)b)->x;
    return (xa > xb) - (xa < xb);
}

static int32_t tree_add_node(DecisionTree *t) {
    if (t->count == t->capacity) {
        t->capacity = (t->capacity == 0) ? 64 : t->capacity * 2;
        TreeNode *tmp = realloc(t->nodes, t->capacity * sizeof(TreeNode));
        assert(tmp != NULL);
        t->nodes = tmp;
    }
    int32_t id = (int32_t)t->count++;
    t->nodes[id] = (TreeNode){
        .feature   = -1,
        .threshold = 0.0f,
        .value     = 0.0f,
        .left      = -1,
        .right     = -1
    };
    return id;
}

static int32_t build_node(
    DecisionTree *tree,
    const Mat *X,
    const Mat *y,
    size_t *idx,
    size_t start,
    size_t end,
    size_t depth,
    const RFConfig *cfg,
    SamplePair *pairs,
    size_t *feat_buf,
    uint64_t *rng
) {
    size_t n = end - start;
    double sum_y = 0.0;
    for (size_t i = start; i < end; i++) {
        sum_y += (double)y->data[idx[i]];
    }
    double mean_y = sum_y / (double)n;

    int32_t node_id = tree_add_node(tree);
    tree->nodes[node_id].value = (float)mean_y;

    if (depth >= cfg->max_depth ||
        n < cfg->min_samples_split ||
        n < 2 * cfg->min_samples_leaf) {
        return node_id;
    }

    // Early exit if target variance in this node is already ~0
    double sse = 0.0;
    for (size_t i = start; i < end; i++) {
        double d = (double)y->data[idx[i]] - mean_y;
        sse += d * d;
    }
    if (sse <= 1e-9) {
        return node_id;
    }

    // Partial Fisher-Yates shuffle to pick m_try distinct random features
    size_t f = X->col;
    size_t m_try = cfg->max_features;
    if (m_try == 0 || m_try > f) m_try = f;

    for (size_t m = 0; m < m_try; m++) {
        size_t swap_idx = m + (size_t)(rng_next(rng) % (f - m));
        size_t tmp = feat_buf[m];
        feat_buf[m] = feat_buf[swap_idx];
        feat_buf[swap_idx] = tmp;
    }

    double  best_gain   = 0.0;
    int32_t best_feat   = -1;
    float   best_thresh = 0.0f;

    for (size_t m = 0; m < m_try; m++) {
        size_t feat = feat_buf[m];
        for (size_t i = 0; i < n; i++) {
            size_t row = idx[start + i];
            pairs[i].x = MAT_AT(*X, row, feat);
            pairs[i].y = y->data[row];
        }
        qsort(pairs, n, sizeof(SamplePair), cmp_pair);

        double left_diff = 0.0;
        for (size_t i = 0; i + 1 < n; i++) {
            left_diff += (double)pairs[i].y - mean_y;
            size_t n_left  = i + 1;
            size_t n_right = n - n_left;

            if (n_left < cfg->min_samples_leaf || n_right < cfg->min_samples_leaf) {
                continue;
            }
            if (pairs[i + 1].x <= pairs[i].x + 1e-7f) {
                continue;
            }

            double gain = (left_diff * left_diff) / (double)n_left +
                          (left_diff * left_diff) / (double)n_right;
            if (gain > best_gain) {
                best_gain   = gain;
                best_feat   = (int32_t)feat;
                best_thresh = 0.5f * (pairs[i].x + pairs[i + 1].x);
            }
        }
    }

    if (best_feat < 0 || best_gain <= 1e-9) {
        return node_id;
    }

    // Partition idx[start..end) in-place around best_thresh
    size_t mid = start;
    for (size_t i = start; i < end; i++) {
        if (MAT_AT(*X, idx[i], (size_t)best_feat) <= best_thresh) {
            size_t tmp = idx[mid];
            idx[mid] = idx[i];
            idx[i] = tmp;
            mid++;
        }
    }
    if (mid == start || mid == end) {
        return node_id;
    }

    // Store child IDs first because recursive calls may realloc tree->nodes
    int32_t left_id  = build_node(tree, X, y, idx, start, mid, depth + 1, cfg, pairs, feat_buf, rng);
    int32_t right_id = build_node(tree, X, y, idx, mid, end, depth + 1, cfg, pairs, feat_buf, rng);

    tree->nodes[node_id].feature   = best_feat;
    tree->nodes[node_id].threshold = best_thresh;
    tree->nodes[node_id].left      = left_id;
    tree->nodes[node_id].right     = right_id;
    return node_id;
}

static inline float tree_predict_row(const DecisionTree *t, const float *row) {
    int32_t cur = 0;
    while (t->nodes[cur].feature >= 0) {
        const TreeNode *node = &t->nodes[cur];
        cur = (row[node->feature] <= node->threshold) ? node->left : node->right;
    }
    return t->nodes[cur].value;
}

RandomForest rf_fit(const Mat *X, const Mat *y, RFConfig cfg) {
    assert(X->row == y->row && y->col == 1 && X->row > 0 && X->col > 0);

    if (cfg.n_trees == 0)           cfg.n_trees = 100;
    if (cfg.max_depth == 0)         cfg.max_depth = 12;
    if (cfg.min_samples_split < 2)  cfg.min_samples_split = 2;
    if (cfg.min_samples_leaf < 1)   cfg.min_samples_leaf = 1;
    if (cfg.max_features == 0) {
        cfg.max_features = X->col / 3;
        if (cfg.max_features < 1) cfg.max_features = 1;
    }
    if (cfg.seed == 0) cfg.seed = 42;

    size_t n = X->row;
    size_t f = X->col;

    RandomForest rf = {
        .trees      = calloc(cfg.n_trees, sizeof(DecisionTree)),
        .n_trees    = cfg.n_trees,
        .n_features = f,
        .oob_r2     = 0.0,
        .oob_rmse   = 0.0
    };
    assert(rf.trees != NULL);

    double *oob_sum = calloc(n, sizeof(double));
    size_t *oob_cnt = calloc(n, sizeof(size_t));
    assert(oob_sum && oob_cnt);

    #pragma omp parallel
    {
        size_t     *idx           = malloc(n * sizeof(size_t));
        uint8_t    *in_bag        = malloc(n * sizeof(uint8_t));
        SamplePair *pairs         = malloc(n * sizeof(SamplePair));
        size_t     *feat_buf      = malloc(f * sizeof(size_t));
        double     *local_oob_sum = calloc(n, sizeof(double));
        size_t     *local_oob_cnt = calloc(n, sizeof(size_t));
        assert(idx && in_bag && pairs && feat_buf && local_oob_sum && local_oob_cnt);

        for (size_t j = 0; j < f; j++) feat_buf[j] = j;

        #pragma omp for schedule(dynamic, 1)
        for (size_t t = 0; t < cfg.n_trees; t++) {
            uint64_t rng = cfg.seed ^ (0x9E3779B97F4A7C15ULL * (uint64_t)(t + 1));
            if (rng == 0) rng = 1;

            // Bootstrap sample N rows with replacement
            memset(in_bag, 0, n * sizeof(uint8_t));
            for (size_t i = 0; i < n; i++) {
                size_t r = (size_t)(rng_next(&rng) % n);
                idx[i] = r;
                in_bag[r] = 1;
            }

            build_node(&rf.trees[t], X, y, idx, 0, n, 0, &cfg, pairs, feat_buf, &rng);

            // Accumulate Out-of-Bag predictions for rows left out of this tree
            for (size_t i = 0; i < n; i++) {
                if (!in_bag[i]) {
                    local_oob_sum[i] += (double)tree_predict_row(&rf.trees[t], &X->data[i * f]);
                    local_oob_cnt[i]++;
                }
            }
        }

        #pragma omp critical
        {
            for (size_t i = 0; i < n; i++) {
                oob_sum[i] += local_oob_sum[i];
                oob_cnt[i] += local_oob_cnt[i];
            }
        }

        free(idx);
        free(in_bag);
        free(pairs);
        free(feat_buf);
        free(local_oob_sum);
        free(local_oob_cnt);
    }

    // Compute OOB RMSE and R2
    double y_mean = 0.0;
    size_t valid = 0;
    for (size_t i = 0; i < n; i++) {
        if (oob_cnt[i] > 0) {
            y_mean += (double)y->data[i];
            valid++;
        }
    }
    if (valid > 0) {
        y_mean /= (double)valid;
        double ss_res = 0.0, ss_tot = 0.0;
        for (size_t i = 0; i < n; i++) {
            if (oob_cnt[i] > 0) {
                double pred = oob_sum[i] / (double)oob_cnt[i];
                double err  = pred - (double)y->data[i];
                double dev  = (double)y->data[i] - y_mean;
                ss_res += err * err;
                ss_tot += dev * dev;
            }
        }
        rf.oob_rmse = sqrt(ss_res / (double)valid);
        rf.oob_r2   = (ss_tot > 1e-12) ? (1.0 - ss_res / ss_tot) : 1.0;
    }

    free(oob_sum);
    free(oob_cnt);
    return rf;
}

float rf_predict_one(const RandomForest *rf, const float *row) {
    double sum = 0.0;
    for (size_t t = 0; t < rf->n_trees; t++) {
        sum += (double)tree_predict_row(&rf->trees[t], row);
    }
    return (float)(sum / (double)rf->n_trees);
}

void rf_predict(const RandomForest *rf, const Mat *X, Mat *out) {
    assert(X->col == rf->n_features && out->row == X->row && out->col == 1);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < X->row; i++) {
        out->data[i] = rf_predict_one(rf, &X->data[i * X->col]);
    }
}

void rf_free(RandomForest *rf) {
    for (size_t t = 0; t < rf->n_trees; t++) {
        free(rf->trees[t].nodes);
    }
    free(rf->trees);
    rf->trees = NULL;
    rf->n_trees = 0;
    rf->n_features = 0;
}