#ifndef CSV_H
#define CSV_H

#include "mat.h"
#include <stdbool.h>
#include <stddef.h>

typedef struct {
    Mat X;                 // (rows x features)
    Mat y;                 // (rows x 1)
    size_t rows;
    size_t features;
    char **feature_names;  // Names for each column in X
    bool ok;
} Dataset;

// Pass target_col = 0 for 'price', or -1 for the last column
Dataset csv_load(const char *path, bool has_header, int target_col);
void    dataset_free(Dataset *ds);

#endif